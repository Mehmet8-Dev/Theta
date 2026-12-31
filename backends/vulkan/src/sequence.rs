//! INT8 sequence exchange over the tensor transport's mapped packet slots.
use super::{
    Usage, Vulkan,
    reduction::Row,
    ring::{Ring, Slot},
};
use anyhow::{Context, Result, ensure};
use infer_backend::{
    DecoderInput, DecoderRead, MappedProjection, ReductionRow, SequenceMerge, SequencePack,
    SequenceResidual, SequenceState,
};
use std::ops::Range;
use wgpu::{BindGroup, Buffer, ComputePipeline, util::DeviceExt};

pub(super) const STORAGE_BINDINGS: u32 = 6;

pub(super) struct Codec {
    width: usize,
    pack: ComputePipeline,
    merge: ComputePipeline,
    normalize: ComputePipeline,
    ffn_input: [ComputePipeline; 2],
    gather: Ring,
    dma_tx: Option<Ring>,
    slots: Ring,
}

pub(super) struct Gathered {
    slots: [Slot; 2],
    pub width: usize,
}

impl Gathered {
    pub fn rows(&self) -> usize {
        self.slots
            .iter()
            .map(|slot| slot.bytes as usize / 4 / self.width)
            .sum()
    }

    pub fn row(&self, row: usize) -> Result<wgpu::BufferBinding<'_>> {
        let stride = (self.width * 4) as u64;
        let first_rows = self.slots[0].bytes / stride;
        ensure!(row < self.rows(), "invalid gathered projection row");
        let (slot, index) = if (row as u64) < first_rows {
            (&self.slots[0], row as u64)
        } else {
            (&self.slots[1], row as u64 - first_rows)
        };
        Ok(wgpu::BufferBinding {
            buffer: &slot.buffer,
            offset: index * stride,
            size: wgpu::BufferSize::new(stride),
        })
    }
}

struct State {
    local: Vec<Row>,
    owned: Range<usize>,
    residual: Slot,
    host_result: bool,
}

impl Codec {
    pub fn new(gpu: &Vulkan, width: usize) -> Result<Option<Self>> {
        if !cfg!(target_endian = "little")
            || !(4..=2048).contains(&width)
            || width % 4 != 0
            || gpu.device.limits().max_storage_buffers_per_shader_stage < STORAGE_BINDINGS
            || gpu.reduction.as_ref().is_none_or(|r| r.width != width)
        {
            return Ok(None);
        }
        let device = &gpu.device;
        device.push_error_scope(wgpu::ErrorFilter::OutOfMemory);
        device.push_error_scope(wgpu::ErrorFilter::Validation);
        let module = device.create_shader_module(wgpu::include_wgsl!("sequence.wgsl"));
        let pipeline = |entry| {
            device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
                label: Some(entry),
                layout: None,
                module: &module,
                entry_point: Some(entry),
                compilation_options: Default::default(),
                cache: None,
            })
        };
        let pack = pipeline("pack");
        let merge = pipeline("merge");
        let normalize = pipeline("normalize");
        let ffn = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("Theta gathered FFN input"),
            source: wgpu::ShaderSource::Wgsl(
                concat!(
                    include_str!("packed.wgsl"),
                    r#"
                @group(0) @binding(4) var<storage,read> second: array<f32>;
                fn activation_at(i:u32) -> f32 {
                    let split = arrayLength(&x);
                    if i < split { return x[i]; }
                    return second[i - split];
                }
                fn publish(i:u32,v:f32) { y[i]=v; }
                "#
                )
                .into(),
            ),
        });
        let ffn_input = ["packed_rows", "packed_pairs"].map(|entry| {
            device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
                label: Some(entry),
                layout: None,
                module: &ffn,
                entry_point: Some(entry),
                compilation_options: Default::default(),
                cache: None,
            })
        });
        let rings = (|| {
            let capacity = (width * 8) as u64;
            if gpu.shared_rdma {
                Ok::<_, anyhow::Error>((
                    Ring::metal_shared(device, capacity)?,
                    Ring::metal_shared(device, capacity)?,
                    Some(Ring::metal_shared(device, capacity + 4)?),
                ))
            } else {
                Ok((
                    Ring::new(device, capacity, true),
                    Ring::new(device, capacity, true),
                    None,
                ))
            }
        })();
        let validation = pollster::block_on(device.pop_error_scope());
        let memory = pollster::block_on(device.pop_error_scope());
        if let Some(error) = validation.or(memory) {
            return Err(error.into());
        }
        let (gather, slots, dma_tx) = rings?;
        Ok(Some(Self {
            width,
            pack,
            merge,
            normalize,
            ffn_input,
            gather,
            slots,
            dma_tx,
        }))
    }

    pub(super) fn ffn_input<'a>(
        &'a self,
        gpu: &Vulkan,
        input: &Gathered,
        gate: usize,
        args: [u32; 4],
    ) -> (&'a ComputePipeline, BindGroup, usize) {
        let rows = input.rows();
        let paired = matches!(rows, 2 | 4) && matches!(args[3], 12 | 14);
        let kernel = &self.ffn_input[usize::from(paired)];
        let config = gpu
            .device
            .create_buffer_init(&wgpu::util::BufferInitDescriptor {
                label: Some("sequence gate parameters"),
                contents: bytemuck::cast_slice(&args),
                usage: Usage::UNIFORM,
            });
        let entries = [
            wgpu::BindingResource::Buffer(slot_binding(&input.slots[0])),
            gpu.resident[gate].as_entire_binding(),
            gpu.y.as_entire_binding(),
            config.as_entire_binding(),
            wgpu::BindingResource::Buffer(slot_binding(&input.slots[1])),
        ];
        let entries = std::array::from_fn::<_, 5, _>(|binding| wgpu::BindGroupEntry {
            binding: binding as u32,
            resource: entries[binding].clone(),
        });
        let group = gpu.device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("gathered FFN inputs"),
            layout: &kernel.get_bind_group_layout(0),
            entries: &entries,
        });
        (kernel, group, if paired { rows / 2 } else { rows })
    }

    pub fn normalize(
        &self,
        gpu: &Vulkan,
        host: &[f32],
        previous: &mut Option<SequenceState>,
        scale: &[f32],
        eps: f32,
        incoming: usize,
    ) -> Result<(Box<dyn DecoderInput>, MappedProjection)> {
        ensure!(
            scale.len() == self.width
                && eps.is_finite()
                && eps > 0.
                && (incoming == self.width || incoming == 2 * self.width)
                && (host.len() == self.width || host.len() == 2 * self.width),
            "invalid sequence normalization"
        );
        let mut remote = self.gather.reserve((incoming * 4) as u64)?;
        remote.map_write(gpu)?;
        let output = self.gather.reserve((host.len() * 4) as u64)?;
        let mut residual = match previous.take() {
            Some(slot) => self.residual_slot(slot, host.len())?,
            None => {
                ensure!(
                    host.iter().all(|v| v.is_finite()),
                    "invalid initial sequence residual"
                );
                let slot = self.slots.reserve((host.len() * 4) as u64)?;
                gpu.upload(&slot.buffer, 0, bytemuck::cast_slice(host));
                slot
            }
        };
        residual.unmap();
        let weights = gpu
            .device
            .create_buffer_init(&wgpu::util::BufferInitDescriptor {
                label: Some("sequence RMSNorm weights"),
                contents: bytemuck::cast_slice(scale),
                usage: Usage::STORAGE,
            });
        let config = config(gpu, &(0..host.len()), self.width, eps.to_bits());
        let binding = bind(
            gpu,
            &self.normalize,
            &[],
            &[
                (1, &output.buffer),
                (2, &config),
                (4, &residual.buffer),
                (8, &weights),
            ],
        );
        let mut encoder = gpu.device.create_command_encoder(&Default::default());
        super::activation::timed_dispatch(
            gpu,
            "sequence_rmsnorm",
            &mut encoder,
            &self.normalize,
            &binding,
            host.len() / self.width,
            1,
        );
        let ready = gpu.completion()?.map_owned(gpu, encoder, output, ())?;
        // The raw residual stays leased to the stage across the collective.
        *previous = Some(Box::new(residual));
        Ok((
            Box::new(remote),
            Box::pin(async move { Ok(ready.await?.0) }),
        ))
    }

    fn residual_slot(&self, slot: SequenceState, count: usize) -> Result<Slot> {
        let slot = slot
            .downcast::<Slot>()
            .map_err(|_| anyhow::anyhow!("foreign sequence residual"))?;
        ensure!(
            self.slots.owns(&slot) && slot.bytes == (count * 4) as u64,
            "invalid sequence residual slot"
        );
        Ok(*slot)
    }

    pub fn receive_slot(&self, gpu: &Vulkan, incoming: usize) -> Result<Box<dyn DecoderInput>> {
        ensure!(
            incoming == self.width || incoming == 2 * self.width,
            "invalid sequence gather extent"
        );
        let mut slot = self.gather.reserve((incoming * 4) as u64)?;
        slot.map_write(gpu)?;
        Ok(Box::new(slot))
    }

    pub fn gathered(
        &self,
        local: Box<dyn DecoderRead>,
        remote: Box<dyn DecoderInput>,
        local_first: bool,
    ) -> Result<Gathered> {
        let local: Box<dyn std::any::Any + Send> = local;
        let remote: Box<dyn std::any::Any + Send> = remote;
        let mut local = local
            .downcast::<Slot>()
            .map_err(|_| anyhow::anyhow!("foreign sequence gather TX"))?;
        let mut remote = remote
            .downcast::<Slot>()
            .map_err(|_| anyhow::anyhow!("foreign sequence gather RX"))?;
        ensure!(
            self.gather.owns(&local) && self.gather.owns(&remote),
            "foreign sequence gather slots"
        );
        local.unmap();
        remote.unmap();
        let slots = if local_first {
            [*local, *remote]
        } else {
            [*remote, *local]
        };
        Ok(Gathered {
            slots,
            width: self.width,
        })
    }

    pub fn pack(
        &self,
        gpu: &Vulkan,
        rows: Vec<ReductionRow>,
        owned: Range<usize>,
        residual: SequenceResidual<'_>,
    ) -> Result<(Box<dyn DecoderInput>, SequencePack)> {
        let count = rows.len() * self.width;
        ensure!(
            (2..=4).contains(&rows.len())
                && (owned.start == 0 || owned.end == count)
                && owned.end <= count
                && (self.width..=2 * self.width).contains(&owned.len())
                && (self.width..=2 * self.width).contains(&(count - owned.len())),
            "invalid sequence codec extent"
        );
        let mut remote = self.slots.reserve((owned.len() * 4) as u64)?;
        remote.map_write(gpu)?;
        let host_result = matches!(residual, SequenceResidual::Initial(_));
        let mut residual_slot = match residual {
            SequenceResidual::Initial(values) => {
                ensure!(
                    values.len() == owned.len() && values.iter().all(|v| v.is_finite()),
                    "invalid host sequence residual"
                );
                let slot = self.slots.reserve((owned.len() * 4) as u64)?;
                gpu.upload(&slot.buffer, 0, bytemuck::cast_slice(values));
                slot
            }
            SequenceResidual::Resident(slot) => self.residual_slot(slot, owned.len())?,
        };
        residual_slot.unmap();

        let outgoing = if owned.start == 0 {
            owned.end..count
        } else {
            0..owned.start
        };
        let wire_bytes = ((1 + outgoing.len()) * 4) as u64;
        let tx = if let Some(ring) = &self.dma_tx {
            ring.reserve(wire_bytes)?
        } else {
            gpu.completion()?.output_slot(gpu, wire_bytes)?
        };
        let local = gpu
            .reduction
            .as_ref()
            .context("missing resident projection")?
            .sequence_rows(rows)?;
        let mut encoder = gpu.device.create_command_encoder(&Default::default());
        let config = config(gpu, &outgoing, self.width, 0);
        let binding = bind(gpu, &self.pack, &local, &[(1, &tx.buffer), (2, &config)]);
        super::activation::timed_dispatch(
            gpu,
            "sequence_pack",
            &mut encoder,
            &self.pack,
            &binding,
            1,
            1,
        );
        let state = State {
            local,
            owned,
            residual: residual_slot,
            host_result,
        };
        let ready = gpu.completion()?.map_owned(gpu, encoder, tx, state)?;
        Ok((
            Box::new(remote),
            Box::pin(async move {
                let (wire, state) = ready.await?;
                Ok((wire, Box::new(state) as SequenceState))
            }),
        ))
    }

    pub fn merge(
        &self,
        gpu: &Vulkan,
        state: SequenceState,
        remote: Box<dyn DecoderInput>,
        tag: u8,
    ) -> Result<SequenceMerge> {
        let state = state
            .downcast::<State>()
            .map_err(|_| anyhow::anyhow!("foreign sequence state"))?;
        let remote: Box<dyn std::any::Any + Send> = remote;
        let mut remote = remote
            .downcast::<Slot>()
            .map_err(|_| anyhow::anyhow!("foreign sequence RX"))?;
        ensure!(
            matches!(tag, 2 | 7)
                && self.slots.owns(&remote)
                && self.slots.owns(&state.residual)
                && remote.bytes == (state.owned.len() * 4) as u64,
            "invalid encoded sequence contribution"
        );
        remote.unmap();
        let config = config(gpu, &state.owned, self.width, u32::from(tag));
        let binding = bind(
            gpu,
            &self.merge,
            &state.local,
            &[
                (2, &config),
                (3, &remote.buffer),
                (4, &state.residual.buffer),
            ],
        );
        let mut encoder = gpu.device.create_command_encoder(&Default::default());
        remote.host_barrier(&mut encoder);
        super::activation::timed_dispatch(
            gpu,
            "sequence_merge",
            &mut encoder,
            &self.merge,
            &binding,
            state.owned.len().div_ceil(128),
            1,
        );
        let ready = gpu.completion()?.complete_slot(
            gpu,
            encoder,
            state.residual,
            (remote, state.local),
            state.host_result,
        )?;
        Ok(Box::pin(async move {
            Ok(Box::new(ready.await?.0) as SequenceState)
        }))
    }

    pub fn export(&self, gpu: &Vulkan, residual: SequenceState) -> Result<MappedProjection> {
        let slot = residual
            .downcast::<Slot>()
            .map_err(|_| anyhow::anyhow!("foreign sequence residual export"))?;
        ensure!(self.slots.owns(&slot), "invalid sequence residual export");
        if slot.is_mapped() {
            return Ok(Box::pin(async move { Ok(slot as Box<dyn DecoderRead>) }));
        }
        let encoder = gpu.device.create_command_encoder(&Default::default());
        let ready = gpu.completion()?.map_owned(gpu, encoder, *slot, ())?;
        Ok(Box::pin(async move { Ok(ready.await?.0) }))
    }
}

fn config(gpu: &Vulkan, span: &Range<usize>, width: usize, tag: u32) -> Buffer {
    gpu.device
        .create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("sequence span"),
            contents: bytemuck::cast_slice(&[
                span.start as u32,
                span.len() as u32,
                tag,
                width as u32,
            ]),
            usage: Usage::UNIFORM,
        })
}

fn bind(
    gpu: &Vulkan,
    pipeline: &ComputePipeline,
    rows: &[Row],
    buffers: &[(u32, &Buffer)],
) -> BindGroup {
    let row_entries = [0, 5, 6, 7]
        .into_iter()
        .enumerate()
        .take(if rows.is_empty() { 0 } else { 4 })
        .map(|(index, binding)| wgpu::BindGroupEntry {
            binding,
            resource: rows[index.min(rows.len() - 1)].binding(),
        });
    let entries = buffers
        .iter()
        .map(|&(binding, buffer)| wgpu::BindGroupEntry {
            binding,
            resource: buffer.as_entire_binding(),
        })
        .chain(row_entries)
        .collect::<Vec<_>>();
    gpu.device.create_bind_group(&wgpu::BindGroupDescriptor {
        label: Some("sequence exchange"),
        layout: &pipeline.get_bind_group_layout(0),
        entries: &entries,
    })
}

fn slot_binding(slot: &Slot) -> wgpu::BufferBinding<'_> {
    wgpu::BufferBinding {
        buffer: &slot.buffer,
        offset: 0,
        size: wgpu::BufferSize::new(slot.bytes),
    }
}
