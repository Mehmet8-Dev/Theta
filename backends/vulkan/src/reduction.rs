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
    pub(super) ring: Ring,
    pipeline: wgpu::ComputePipeline,
}

struct Row {
    owner: Arc<()>,
    lease: Arc<Lease>,
    offset: u64,
    bytes: u64,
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
        let ring = Ring::new(d, (width * 4) as u64, true);
        let validation = pollster::block_on(d.pop_error_scope());
        let memory = pollster::block_on(d.pop_error_scope());
        if let Some(error) = validation.or(memory) {
            return Err(error.into());
        }
        Ok(Some(Self {
            owner: Arc::new(()),
            width,
            ring,
            pipeline,
        }))
    }

    pub fn input(&self, gpu: &Vulkan) -> Result<Box<dyn DecoderInput>> {
        let mut slot = self.ring.reserve((self.width * 4) as u64)?;
        slot.map_write(gpu)?;
        Ok(Box::new(slot))
    }

    pub fn submit(
        &self,
        gpu: &Vulkan,
        local: ReductionRow,
        remote: Box<dyn DecoderInput>,
        residual: &[f32],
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
            Arc::ptr_eq(&self.owner, &local.owner)
                && self.ring.owns(&slot)
                && slot.bytes == local.bytes
                && residual.len() == self.width
                && residual.iter().all(|v| v.is_finite()),
            "invalid reduction inputs"
        );
        // A lossy wire exchange must use the exact same rounded contribution
        // on both ranks. Only replace this lane, never a sibling row.
        if let Some(values) = mirror {
            ensure!(
                values.len() == self.width && values.iter().all(|v| v.is_finite()),
                "invalid reduction mirror"
            );
            gpu.queue.write_buffer(
                &local.lease.buffer,
                local.offset,
                bytemuck::cast_slice(values),
            );
        }
        slot.unmap();
        let group = gpu.device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("Theta verified tensor contributions"),
            layout: &self.pipeline.get_bind_group_layout(0),
            entries: &[
                wgpu::BindGroupEntry {
                    binding: 0,
                    resource: wgpu::BindingResource::Buffer(wgpu::BufferBinding {
                        buffer: &local.lease.buffer,
                        offset: local.offset,
                        size: wgpu::BufferSize::new(local.bytes),
                    }),
                },
                wgpu::BindGroupEntry {
                    binding: 1,
                    resource: slot.buffer.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 2,
                    resource: gpu.x.as_entire_binding(),
                },
            ],
        });
        // The submit queue orders scratch writes and dispatches. No network
        // wait occurs between this write and the associated submission.
        gpu.queue
            .write_buffer(&gpu.x, 0, bytemuck::cast_slice(residual));
        let mut encoder = gpu.device.create_command_encoder(&Default::default());
        {
            let mut pass = encoder.begin_compute_pass(&Default::default());
            pass.set_pipeline(&self.pipeline);
            pass.set_bind_group(0, &group, &[]);
            pass.dispatch_workgroups(self.width.div_ceil(128) as u32, 1, 1);
        }
        gpu.completion()?
            .map_activation(gpu, encoder, *slot, vec![])
    }
}
