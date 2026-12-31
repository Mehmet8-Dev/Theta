//! INT8 sequence exchange over the tensor transport's mapped packet slots.
use super::{
    Usage, Vulkan,
    reduction::Row,
    ring::{Ring, Slot},
};
use anyhow::{Context, Result, ensure};
use infer_backend::{
    DecoderInput, DecoderOutput, DecoderResult, ReductionRow, SequencePack, SequenceState,
};
use std::ops::Range;
use wgpu::{BindGroup, Buffer, ComputePipeline, util::DeviceExt};

pub(super) const STORAGE_BINDINGS: u32 = 6;

pub(super) struct Codec {
    width: usize,
    pack: ComputePipeline,
    merge: ComputePipeline,
    slots: Ring,
}

struct State {
    local: Vec<Row>,
    owned: Range<usize>,
    residual: Slot,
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
        let slots = Ring::new(device, (width * 8) as u64, true);
        let validation = pollster::block_on(device.pop_error_scope());
        let memory = pollster::block_on(device.pop_error_scope());
        if let Some(error) = validation.or(memory) {
            return Err(error.into());
        }
        Ok(Some(Self {
            width,
            pack,
            merge,
            slots,
        }))
    }

    pub fn pack(
        &self,
        gpu: &Vulkan,
        rows: Vec<ReductionRow>,
        owned: Range<usize>,
        residual: &[f32],
    ) -> Result<(Box<dyn DecoderInput>, SequencePack)> {
        let count = rows.len() * self.width;
        ensure!(
            (2..=4).contains(&rows.len())
                && owned.len() == residual.len()
                && residual.iter().all(|v| v.is_finite())
                && (owned.start == 0 || owned.end == count)
                && owned.end <= count
                && (self.width..=2 * self.width).contains(&owned.len())
                && (self.width..=2 * self.width).contains(&(count - owned.len())),
            "invalid sequence codec extent"
        );
        let mut remote = self.slots.reserve((owned.len() * 4) as u64)?;
        remote.map_write(gpu)?;
        let residual_slot = self.slots.reserve((owned.len() * 4) as u64)?;
        gpu.upload(&residual_slot.buffer, 0, bytemuck::cast_slice(residual));

        let outgoing = if owned.start == 0 {
            owned.end..count
        } else {
            0..owned.start
        };
        let tx = gpu
            .completion()?
            .output_slot(gpu, ((1 + outgoing.len()) * 4) as u64)?;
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
    ) -> Result<DecoderOutput> {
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
        let config = config(gpu, &state.owned, self.width, tag);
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
        let ready =
            gpu.completion()?
                .map_owned(gpu, encoder, state.residual, (remote, state.local))?;
        Ok(Box::pin(async move {
            Ok(DecoderResult::Mapped(ready.await?.0))
        }))
    }
}

fn config(gpu: &Vulkan, span: &Range<usize>, width: usize, tag: u8) -> Buffer {
    gpu.device
        .create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("sequence span"),
            contents: bytemuck::cast_slice(&[
                span.start as u32,
                span.len() as u32,
                u32::from(tag),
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
