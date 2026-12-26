//! Keep both residual and local rounded FFN row pinned while Quinn owns
//! the outgoing bytes. Only the final merged activation is read by the host.
use super::{Slot, Usage, Vulkan, dispatch};
use anyhow::{Context, Result, ensure};
use infer_backend::{Bytes, DecoderRow, TensorInput, TensorOutput, TensorResult, TensorStep};
use wgpu::{BindGroup, Buffer, ComputePipeline, util::DeviceExt};

pub(super) struct Chain {
    formats: [Buffer; 4],
    merge: ComputePipeline,
    pack: ComputePipeline,
    codec: BindGroup,
}
struct State {
    residual: Slot,
    local: Slot,
    next: usize,
    pos: usize,
}

fn group(gpu: &Vulkan, pipe: &ComputePipeline, first: u32, buffers: &[&Buffer]) -> BindGroup {
    let entries: Vec<_> = buffers
        .iter()
        .enumerate()
        .map(|(i, b)| wgpu::BindGroupEntry {
            binding: first + i as u32,
            resource: b.as_entire_binding(),
        })
        .collect();
    gpu.device.create_bind_group(&wgpu::BindGroupDescriptor {
        label: Some("tensor decoder"),
        layout: &pipe.get_bind_group_layout(0),
        entries: &entries,
    })
}

impl Vulkan {
    pub(crate) fn prepare_tensor(&mut self, format: &str) -> Result<bool> {
        let Some(c) = &self.decoder else {
            return Ok(false);
        };
        if !(8..=4096).contains(&c.width)
            || c.width % 4 != 0
            || c.ring.buffers.len() < 2
            || self.reduction.as_ref().is_none_or(|r| r.width != c.width)
            || !cfg!(target_endian = "little")
        {
            return Ok(false);
        }
        let mode = match format {
            "auto" => 0,
            "fp32" => 2,
            "fp16" => 5,
            "bf16" => 6,
            "int8" => 7,
            _ => anyhow::bail!("unknown tensor codec"),
        };
        let d = &self.device;
        d.push_error_scope(wgpu::ErrorFilter::Validation);
        let module = d.create_shader_module(wgpu::include_wgsl!("tensor.wgsl"));
        let make = |name| {
            d.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
                label: Some(name),
                layout: None,
                module: &module,
                entry_point: Some(name),
                compilation_options: Default::default(),
                cache: None,
            })
        };
        let pack = make("pack");
        let merge = make("merge");
        if let Some(e) = pollster::block_on(d.pop_error_scope()) {
            return Err(e.into());
        }
        let formats = [2u32, 5, 6, 7].map(|tag| {
            d.create_buffer_init(&wgpu::util::BufferInitDescriptor {
                label: None,
                contents: bytemuck::cast_slice(&[c.width as u32, mode, tag, 0]),
                usage: Usage::UNIFORM,
            })
        });
        let codec = group(self, &pack, 0, &[&self.x, &self.y, &formats[0]]);
        self.decoder.as_mut().unwrap().tensor = Some(Chain {
            formats,
            merge,
            pack,
            codec,
        });
        Ok(true)
    }

    pub(crate) fn run_tensor(&self, step: TensorStep<'_>) -> Result<TensorOutput> {
        let c = self.decoder.as_ref().context("missing decoder")?;
        let chain = c.tensor.as_ref().context("missing tensor chain")?;
        let width = c.width;
        let bytes = (width * 4) as u64;
        ensure!(
            step.layer <= c.layers.len()
                && step.pos < step.capacity
                && step.capacity <= self.banks.context,
            "invalid tensor position"
        );
        let mut encoder = self.device.create_command_encoder(&Default::default());
        let mut held = None;
        let mut state = match step.input {
            TensorInput::Start(x) => {
                ensure!(
                    step.layer == 0 && x.len() == width && x.iter().all(|v| v.is_finite()),
                    "invalid tensor embedding"
                );
                let residual = c.ring.reserve(bytes)?;
                let local = c.ring.reserve(bytes)?;
                self.queue
                    .write_buffer(&residual.buffer, 0, bytemuck::cast_slice(&x));
                State {
                    residual,
                    local,
                    next: 0,
                    pos: step.pos,
                }
            }
            TensorInput::Continue { state, peer, tag } => {
                let s = *state
                    .downcast::<State>()
                    .map_err(|_| anyhow::anyhow!("wrong tensor state"))?;
                let peer: Box<dyn std::any::Any + Send> = peer;
                let mut rx = peer
                    .downcast::<Slot>()
                    .map_err(|_| anyhow::anyhow!("wrong peer slot"))?;
                let r = self.reduction.as_ref().context("missing GPU reduction")?;
                ensure!(
                    s.next == step.layer
                        && s.pos == step.pos
                        && c.ring.owns(&s.residual)
                        && c.ring.owns(&s.local)
                        && r.ring.owns(&rx)
                        && rx.bytes == bytes,
                    "stale tensor step"
                );
                rx.unmap();
                let bind = group(
                    self,
                    &chain.merge,
                    2,
                    &[
                        &chain.formats[match tag {
                            2 => 0,
                            5 => 1,
                            6 => 2,
                            7 => 3,
                            _ => anyhow::bail!("invalid peer format"),
                        }],
                        &s.residual.buffer,
                        &s.local.buffer,
                        &rx.buffer,
                    ],
                );
                dispatch(&mut encoder, &chain.merge, &bind, width.div_ceil(128), 1);
                held = Some(rx);
                s
            }
        };
        if step.layer == c.layers.len() {
            let output = state.residual.buffer.clone();
            let ready = self.completion()?.read_into(
                self,
                encoder,
                &output,
                bytes,
                vec![],
                move |values| {
                    drop((state, held));
                    values.to_vec()
                },
            )?;
            return Ok(Box::pin(async move {
                let x = ready.await?;
                ensure!(x.iter().all(|v| v.is_finite()), "nonfinite tensor result");
                Ok(TensorResult::Complete(x))
            }));
        }
        let row = DecoderRow {
            input: vec![],
            pos: step.pos,
            capacity: step.capacity,
            caches: vec![step.cache],
        };
        let readers = self.encode_layer(
            &mut encoder,
            &mut [row],
            0,
            &c.layers[step.layer],
            state.residual.index,
        )?;
        dispatch(&mut encoder, &chain.pack, &chain.codec, 1, 1);
        encoder.copy_buffer_to_buffer(&self.x, 0, &state.local.buffer, 0, bytes);
        state.next += 1;
        let ready = self.completion()?.read_lease(
            self,
            encoder,
            &self.y,
            bytes + 4,
            readers,
            move |values| {
                drop(held);
                let tag = u32::from_le_bytes(values[..4].try_into()?);
                let len = match tag {
                    2 => width * 4,
                    5 | 6 => width * 2,
                    7 => width + 4,
                    _ => anyhow::bail!("invalid GPU activation"),
                };
                let data = Bytes::copy_from_slice(&values[4..4 + len]);
                Ok(TensorResult::Contribution {
                    state: Box::new(state),
                    tag: tag as u8,
                    data,
                })
            },
        )?;
        Ok(Box::pin(async move { Ok(ready.await?.0) }))
    }
}
