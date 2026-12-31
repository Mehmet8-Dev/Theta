//! Direct two-rank tensor sum. A projection readback doubles as immutable
//! GPU storage until every lane using that batch has submitted its sum.
use super::{
    Vulkan,
    pool::Lease,
    ring::{Ring, Slot},
};
use anyhow::{Result, ensure};
use infer_backend::{DecoderInput, DecoderOutput, ReductionRow};
use std::sync::Arc;

pub(super) struct Reduction {
    pub width: usize,
    pub owner: Arc<()>,
    rings: [Ring; 2],
    tx: Ring,
    local: super::pool::Pool,
    outputs: [wgpu::ComputePipeline; 4],
    pipeline: wgpu::ComputePipeline,
}

pub(super) struct Row {
    owner: Arc<()>,
    lease: Arc<Lease>,
    offset: u64,
    bytes: u64,
}

impl Row {
    pub(super) fn binding(&self) -> wgpu::BindingResource<'_> {
        wgpu::BindingResource::Buffer(wgpu::BufferBinding {
            buffer: &self.lease.buffer,
            offset: self.offset,
            size: wgpu::BufferSize::new(self.bytes),
        })
    }
}

pub(super) fn rows(
    owner: Arc<()>,
    lease: Lease,
    width: usize,
    count: usize,
) -> Result<Vec<ReductionRow>> {
    ensure!(
        count % width == 0 && (1..=4).contains(&(count / width)),
        "invalid reduction batch"
    );
    let lease = Arc::new(lease);
    let bytes = (width * 4) as u64;
    Ok((0..count / width)
        .map(|i| {
            Box::new(Row {
                owner: owner.clone(),
                lease: lease.clone(),
                offset: i as u64 * bytes,
                bytes,
            }) as ReductionRow
        })
        .collect())
}

impl Reduction {
    pub fn new(gpu: &Vulkan, width: usize) -> Result<Option<Self>> {
        let d = &gpu.device;
        if !(1..=16384).contains(&width)
            || !d
                .features()
                .contains(wgpu::Features::MAPPABLE_PRIMARY_BUFFERS)
            || width * 4 % d.limits().min_storage_buffer_offset_alignment as usize != 0
        {
            return Ok(None);
        }
        d.push_error_scope(wgpu::ErrorFilter::OutOfMemory);
        d.push_error_scope(wgpu::ErrorFilter::Validation);
        let pipeline = d.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
            label: Some("Theta tensor reduction"),
            layout: None,
            module: &d.create_shader_module(wgpu::include_wgsl!("reduction.wgsl")),
            entry_point: Some("reduce"),
            compilation_options: Default::default(),
            cache: None,
        });
        // Up to four lanes can hold a prior residual while receiving the next.
        let rings = std::array::from_fn(|_| Ring::new(d, (width * 4) as u64, true));
        let tx = Ring::new(d, (width * 4 * 4) as u64, true);
        let module = d.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("Theta packed contribution"),
            source: wgpu::ShaderSource::Wgsl(
                concat!(
                    include_str!("packed.wgsl"),
                    "\nfn activation_at(i:u32) -> f32 { return x[i]; }\n",
                    r#"
                @group(0) @binding(4) var<storage,read_write> wire: array<f32>;
                fn publish(i:u32,v:f32) { y[i]=v; wire[i]=v; }
            "#
                )
                .into(),
            ),
        });
        let outputs = ["packed_rows", "packed_pairs", "packed_q4", "packed_q6"].map(|entry| {
            d.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
                label: Some(entry),
                layout: None,
                module: &module,
                entry_point: Some(entry),
                compilation_options: Default::default(),
                cache: None,
            })
        });
        let validation = pollster::block_on(d.pop_error_scope());
        let memory = pollster::block_on(d.pop_error_scope());
        if let Some(error) = validation.or(memory) {
            return Err(error.into());
        }
        Ok(Some(Self {
            owner: Arc::new(()),
            width,
            rings,
            tx,
            outputs,
            local: super::pool::Pool::new((width * 4 * 4 * 4) as u64),
            pipeline,
        }))
    }

    pub fn sequence_rows(&self, rows: Vec<ReductionRow>) -> Result<Vec<Row>> {
        rows.into_iter()
            .map(|row| {
                let row = row
                    .downcast::<Row>()
                    .map_err(|_| anyhow::anyhow!("foreign sequence projection"))?;
                ensure!(
                    Arc::ptr_eq(&self.owner, &row.owner) && row.bytes == (self.width * 4) as u64,
                    "invalid sequence projection"
                );
                Ok(*row)
            })
            .collect()
    }

    pub fn owns(&self, slot: &Slot) -> bool {
        self.rings.iter().any(|r| r.owns(slot))
    }

    pub fn input(&self, gpu: &Vulkan) -> Result<Box<dyn DecoderInput>> {
        let mut slot = self.rings[0]
            .reserve((self.width * 4) as u64)
            .or_else(|_| self.rings[1].reserve((self.width * 4) as u64))?;
        slot.map_write(gpu)?;
        Ok(Box::new(slot))
    }

    pub fn submit(
        &self,
        gpu: &Vulkan,
        local: ReductionRow,
        remote: Box<dyn DecoderInput>,
        residual: infer_backend::Residual<'_>,
        mirror: Option<&[f32]>,
    ) -> Result<DecoderOutput> {
        let local = local
            .downcast::<Row>()
            .map_err(|_| anyhow::anyhow!("foreign GPU contribution"))?;
        let remote: Box<dyn std::any::Any + Send> = remote;
        let mut slot = remote
            .downcast::<Slot>()
            .map_err(|_| anyhow::anyhow!("foreign RX slot"))?;
        ensure!(
            Arc::ptr_eq(&self.owner, &local.owner) && self.owns(&slot) && slot.bytes == local.bytes,
            "invalid reduction inputs"
        );
        let previous = match residual {
            infer_backend::Residual::Host(row) => {
                ensure!(
                    row.len() == self.width && row.iter().all(|v| v.is_finite()),
                    "invalid residual"
                );
                gpu.upload(&gpu.x, 0, bytemuck::cast_slice(row));
                None
            }
            infer_backend::Residual::Mapped(row) => {
                let row: Box<dyn std::any::Any + Send> = row;
                let mut prev = row
                    .downcast::<Slot>()
                    .map_err(|_| anyhow::anyhow!("foreign residual"))?;
                ensure!(
                    self.owns(&prev) && prev.bytes == local.bytes,
                    "stale residual"
                );
                prev.unmap();
                Some(prev)
            }
        };
        // A lossy wire exchange must use the exact same rounded contribution
        // on both ranks. Only replace this lane, never a sibling row.
        if let Some(values) = mirror {
            ensure!(
                values.len() == self.width && values.iter().all(|v| v.is_finite()),
                "invalid reduction mirror"
            );
            gpu.upload(
                &local.lease.buffer,
                local.offset,
                bytemuck::cast_slice(values),
            );
        }
        infer_backend::profile::count(|v| {
            v.mapped_in += slot.bytes;
            v.external = slot.external()
        });
        slot.unmap();
        let group = gpu.device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("Theta verified tensor contributions"),
            layout: &self.pipeline.get_bind_group_layout(0),
            entries: &[
                wgpu::BindGroupEntry {
                    binding: 0,
                    resource: local.binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 1,
                    resource: slot.buffer.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 2,
                    resource: previous
                        .as_ref()
                        .map_or(&gpu.x, |s| &s.buffer)
                        .as_entire_binding(),
                },
            ],
        });
        let mut encoder = gpu.device.create_command_encoder(&Default::default());
        {
            let mut pass = encoder.begin_compute_pass(&Default::default());
            pass.set_pipeline(&self.pipeline);
            pass.set_bind_group(0, &group, &[]);
            gpu.mark(&mut pass, Some(("reduce", self.width)));
            pass.dispatch_workgroups(self.width.div_ceil(128) as u32, 1, 1);
            gpu.mark(&mut pass, None);
        }
        let ready = gpu
            .completion()?
            .map_owned(gpu, encoder, *slot, (previous, local))?;
        Ok(Box::pin(async move {
            Ok(infer_backend::DecoderResult::Mapped(ready.await?.0))
        }))
    }
}

/// One dispatch writes the immutable local contribution and the independently
/// mapped wire allocation. Neither the GPU nor TCP waits for the other reader.
pub(super) struct Projection<'a> {
    pub pipe: &'a wgpu::ComputePipeline,
    pub group: wgpu::BindGroup,
    local: Option<(Lease, &'a Reduction)>,
    tx: Slot,
}

impl Vulkan {
    pub(super) fn direct_projection(
        &self,
        index: usize,
        count: usize,
        attention: bool,
    ) -> Result<Option<Projection<'_>>> {
        let Some(Some(shape)) = self.output_shapes.get(index) else {
            return Ok(None);
        };
        let (_, width, kind, _, _) = self.weights[index];
        ensure!((1..=4).contains(&count), "wrong contribution dimensions");
        let size = (width * count * 4) as u64;
        let Some(r) = &self.reduction else {
            if !self
                .device
                .features()
                .contains(wgpu::Features::MAPPABLE_PRIMARY_BUFFERS)
            {
                return Ok(None);
            }
            let tx = self.completion()?.output_slot(self, size)?;
            let pipe = if attention {
                self.projection_rows(kind, count).0
            } else {
                &self.packed
            };
            let buffers = [&self.y, &self.resident[index], &tx.buffer, shape];
            let entries: [_; 4] = std::array::from_fn(|i| wgpu::BindGroupEntry {
                binding: i as u32,
                resource: buffers[i].as_entire_binding(),
            });
            let group = self.device.create_bind_group(&wgpu::BindGroupDescriptor {
                label: Some("Theta mapped projection"),
                layout: &pipe.get_bind_group_layout(0),
                entries: &entries,
            });
            return Ok(Some(Projection {
                pipe,
                group,
                local: None,
                tx,
            }));
        };
        ensure!(width == r.width, "wrong contribution dimensions");
        // Delayed ACKs may hold every dedicated slot. Use a bounded primary
        // allocation from the existing readback budget before staging.
        let tx = match r.tx.reserve(size) {
            Ok(slot) => slot,
            Err(_) => match self.completion()?.output_slot(self, size) {
                Ok(slot) => slot,
                Err(_) => return Ok(None),
            },
        };
        let local = r.local.acquire(
            &self.device,
            size,
            wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST,
        )?;
        let variant = match (attention, count, kind) {
            (true, 1, 12) => 2,
            (true, 1, 14) => 3,
            (true, 2 | 4, 12 | 14) => 1,
            _ => 0,
        };
        let pipe = &r.outputs[variant];
        let buffers = [
            &self.y,
            &self.resident[index],
            &local.buffer,
            shape,
            &tx.buffer,
        ];
        let entries: [_; 5] = std::array::from_fn(|i| wgpu::BindGroupEntry {
            binding: i as u32,
            resource: buffers[i].as_entire_binding(),
        });
        let group = self.device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("Theta direct projection"),
            layout: &pipe.get_bind_group_layout(0),
            entries: &entries,
        });
        Ok(Some(Projection {
            pipe,
            group,
            local: Some((local, r)),
            tx,
        }))
    }
}

impl Projection<'_> {
    pub fn submit(
        self,
        gpu: &Vulkan,
        encoder: wgpu::CommandEncoder,
        kv: Vec<Arc<super::pages::Table>>,
    ) -> Result<infer_backend::Pending> {
        let Some((local, r)) = self.local else {
            let ready = gpu.completion()?.map_owned(gpu, encoder, self.tx, kv)?;
            return Ok(infer_backend::Pending::Mapped(Box::pin(async move {
                let (slot, _) = ready.await?;
                ensure!(
                    slot.read().as_ref().as_ref().iter().all(|v| v.is_finite()),
                    "nonfinite mapped output"
                );
                Ok(slot)
            })));
        };
        let rows = rows(r.owner.clone(), local, r.width, self.tx.bytes as usize / 4)?;
        let ready = gpu
            .completion()?
            .map_owned(gpu, encoder, self.tx, (kv, rows))?;
        Ok(infer_backend::Pending::Tensor(Box::pin(async move {
            let (slot, (_, rows)) = ready.await?;
            ensure!(
                slot.read().as_ref().as_ref().iter().all(|v| v.is_finite()),
                "nonfinite GPU contribution"
            );
            Ok((infer_backend::ProjectionValues::Mapped(slot), rows))
        })))
    }
}
