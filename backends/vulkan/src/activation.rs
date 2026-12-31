//! A local decoder segment owns the residual stream until its final readback.
//! The matrix kernels use x/y as temporary projection storage.
use super::{
    Usage, Vulkan,
    ring::{Ring, Slot},
};
use anyhow::{Context, Result, ensure};
use infer_backend::{Attention, Backend, DecoderLayer, DecoderOutput, DecoderResult, DecoderRow};
use wgpu::{BindGroup, Buffer, ComputePipeline, util::DeviceExt};

mod tensor;
struct Layer {
    qkv: Vec<usize>,
    output: usize,
    gate: Vec<super::stripes::Projection>,
    separate_gate: bool,
    down: Vec<super::stripes::Projection>,
    norms: [Vec<BindGroup>; 2],
}

struct Head {
    norm: Vec<BindGroup>,
    logits: Vec<super::stripes::Projection>,
    vocab: usize,
    shape: [u32; 4],
}

pub(super) struct Decoder {
    pub(super) tensor: Option<tensor::Chain>,
    head: Option<Head>,
    layers: Vec<Layer>,
    pub(super) ring: Ring,
    rms: ComputePipeline,
    residual: ComputePipeline,
    add: Vec<BindGroup>,
    width: usize,
    heads: usize,
    kv: usize,
    base: f32,
    limit: usize,
}

pub(super) fn timed_dispatch(
    gpu: &Vulkan,
    label: &'static str,
    encoder: &mut wgpu::CommandEncoder,
    pipeline: &ComputePipeline,
    group: &BindGroup,
    x: usize,
    y: usize,
) {
    let mut pass = encoder.begin_compute_pass(&Default::default());
    pass.set_pipeline(pipeline);
    pass.set_bind_group(0, group, &[]);
    gpu.mark(&mut pass, Some((label, x)));
    pass.dispatch_workgroups(x as u32, y as u32, 1);
    gpu.mark(&mut pass, None);
}

impl Vulkan {
    pub(super) fn configure_chain(
        &mut self,
        layers: &[DecoderLayer<'_>],
        heads: usize,
        kv: usize,
        base: f32,
        eps: f32,
        head: Option<(usize, &[f32])>,
    ) -> Result<usize> {
        self.decoder = None;
        let Some(first) = layers.first() else {
            return Ok(0);
        };
        let width = first.norms[0].len();
        if !(1..=16384).contains(&width)
            || !(1..=256).contains(&heads)
            || width % heads != 0
            || kv == 0
            || heads % kv != 0
            || !eps.is_finite()
            || eps <= 0.
        {
            return Ok(0);
        }
        let dim = width / heads;
        let mut limit = 4;
        for layer in layers {
            let Some((k, n, kind, gated)) = self.matrix_shape(layer.gate) else {
                return Ok(0);
            };
            let gate_limit = if let Some(up) = layer.up {
                if gated
                    || kind != 0
                    || !matches!(self.matrix_shape(up), Some((a, b, 0, false)) if a == k && b == n)
                {
                    return Ok(0);
                }
                (65536 / k.max(n)).min(4)
            } else if gated {
                (65536 / k.max(n)).min(4)
            } else {
                return Ok(0);
            };
            if k != width
                || n > 65535
                || !matches!(self.matrix_shape(layer.down), Some((a,b,_,false)) if a==n && b==width)
                || !matches!(self.matrix_shape(layer.output), Some((a,b,_,false)) if a==width && b==width)
                || layer
                    .norms
                    .iter()
                    .any(|w| w.len() != width || !w.iter().all(|v| v.is_finite()))
            {
                return Ok(0);
            }
            limit = limit
                .min(self.attention_limit(&layer.qkv, layer.output, kv * dim, dim))
                .min(gate_limit);
        }
        // Existing projection limits use one as the unsupported sentinel.
        if limit < 2 {
            return Ok(0);
        }
        let d = &self.device;
        d.push_error_scope(wgpu::ErrorFilter::OutOfMemory);
        d.push_error_scope(wgpu::ErrorFilter::Validation);
        let module = d.create_shader_module(wgpu::include_wgsl!("activation.wgsl"));
        let pipeline = |name| {
            d.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
                label: Some(name),
                layout: None,
                module: &module,
                entry_point: Some(name),
                compilation_options: Default::default(),
                cache: None,
            })
        };
        let rms = pipeline("rms");
        let residual = pipeline("residual");
        let shared = d
            .features()
            .contains(wgpu::Features::MAPPABLE_PRIMARY_BUFFERS);
        let bytes = (width * limit * 4) as u64;
        let ring = if self.shared_rdma {
            match Ring::metal_shared(d, bytes) {
                Ok(ring) => ring,
                Err(error) => {
                    // Pop both error scopes before returning to the caller.
                    let _ = pollster::block_on(d.pop_error_scope());
                    let _ = pollster::block_on(d.pop_error_scope());
                    return Err(error);
                }
            }
        } else {
            Ring::new(d, bytes, shared)
        };
        let init = |contents: &[u8], usage| {
            d.create_buffer_init(&wgpu::util::BufferInitDescriptor {
                label: None,
                contents,
                usage,
            })
        };
        let params = init(
            bytemuck::cast_slice(&[width as u32, eps.to_bits(), 0, 0]),
            Usage::UNIFORM,
        );
        let bind = |pipe: &ComputePipeline, buffers: &[(u32, &Buffer)]| {
            let entries: Vec<_> = buffers
                .iter()
                .map(|(binding, b)| wgpu::BindGroupEntry {
                    binding: *binding,
                    resource: b.as_entire_binding(),
                })
                .collect();
            d.create_bind_group(&wgpu::BindGroupDescriptor {
                label: None,
                layout: &pipe.get_bind_group_layout(0),
                entries: &entries,
            })
        };
        let add = ring
            .buffers
            .iter()
            .map(|a| bind(&residual, &[(0, a), (1, &self.x), (3, &params)]))
            .collect();
        let norm = |values: &[f32]| {
            let weight = init(bytemuck::cast_slice(values), Usage::STORAGE);
            ring.buffers
                .iter()
                .map(|a| bind(&rms, &[(0, a), (1, &self.x), (2, &weight), (3, &params)]))
                .collect::<Vec<_>>()
        };
        let head = head.and_then(|(slot, values)| {
            let (k, n, kind, false) = self.matrix_shape(slot)? else {
                return None;
            };
            (k == width
                && n <= 65535
                && values.len() == width
                && values.iter().all(|v| v.is_finite()))
            .then(|| Head {
                norm: norm(values),
                logits: {
                    let mut offset = 0;
                    self.matrix_slots(&slot)
                        .iter()
                        .map(|&slot| {
                            let rows = self.weights[slot].1;
                            let binding = self.bind_stripe(
                                &self.packed,
                                slot,
                                None,
                                [&self.x, &self.y],
                                [n as u32, offset << 1, k as u32, kind],
                            );
                            offset += rows as u32;
                            super::stripes::Projection {
                                binding,
                                rows,
                                kind,
                            }
                        })
                        .collect()
                },
                vocab: n,
                shape: [n as u32, 0, k as u32, kind],
            })
        });
        let layers = layers
            .iter()
            .map(|layer| {
                let (k, n, kind, _) = self.matrix_shape(layer.gate).unwrap();
                let gate = if let Some(up) = layer.up {
                    self.gate_stripes(layer.gate, up, n)
                } else {
                    let binding = self.bind_stripe(
                        &self.packed,
                        layer.gate,
                        None,
                        [&self.x, &self.y],
                        [n as u32, 1, k as u32, kind],
                    );
                    vec![super::stripes::Projection {
                        binding,
                        rows: n,
                        kind,
                    }]
                };
                let norms = layer.norms.map(norm);
                Layer {
                    qkv: layer.qkv.clone(),
                    output: layer.output,
                    gate,
                    separate_gate: layer.up.is_some(),
                    down: self.reverse_stripes(layer.down, width),
                    norms,
                }
            })
            .collect();
        let validation = pollster::block_on(d.pop_error_scope());
        let memory = pollster::block_on(d.pop_error_scope());
        if let Some(e) = validation.or(memory) {
            return Err(e.into());
        }
        self.decoder = Some(Decoder {
            tensor: None,
            head,
            layers,
            ring,
            rms,
            residual,
            add,
            width,
            heads,
            kv,
            base,
            limit,
        });
        Ok(limit)
    }

    pub(super) fn acquire_input(
        &self,
        rows: usize,
    ) -> Result<Option<Box<dyn infer_backend::DecoderInput>>> {
        let c = self.decoder.as_ref().context("missing decoder")?;
        if c.ring.buffers.len() == 1 {
            return Ok(None);
        }
        ensure!((1..=c.limit).contains(&rows), "invalid shared batch");
        let mut slot = c.ring.reserve((rows * c.width * 4) as u64)?;
        slot.map_write(self)?;
        Ok(Some(Box::new(slot)))
    }

    // Both local and tensor chains use the same RMSNorm, attention, residual
    // and FFN kernels. The caller decides when the FFN row is complete.
    fn encode_layer(
        &self,
        encoder: &mut wgpu::CommandEncoder,
        rows: &mut [DecoderRow<'_>],
        i: usize,
        l: &Layer,
        index: usize,
    ) -> Result<Vec<std::sync::Arc<super::pages::Table>>> {
        let c = self.decoder.as_ref().context("missing decoder")?;
        let count = rows.len();
        let width = c.width;
        timed_dispatch(
            self,
            "layer_norm",
            encoder,
            &c.rms,
            &l.norms[0][index],
            count,
            1,
        );
        let mut ops = Vec::with_capacity(count);
        let mut caches = Vec::with_capacity(count);
        for row in rows {
            ops.push(Attention {
                slots: &l.qkv,
                output: l.output,
                input: &row.input,
                heads: c.heads,
                kv: c.kv,
                dim: width / c.heads,
                pos: row.pos,
                capacity: row.capacity,
                base: c.base,
            });
            caches.push(&mut *row.caches[i]);
        }
        let readers = self
            .encode_rows(&ops, &mut caches, encoder, false, None, None)?
            .context("unsupported resident attention")?;
        let mut pass = encoder.begin_compute_pass(&Default::default());
        let mut run = |label, pipeline: &ComputePipeline, group: &BindGroup, x: usize, y: usize| {
            pass.set_pipeline(pipeline);
            pass.set_bind_group(0, group, &[]);
            self.mark(&mut pass, Some((label, x)));
            pass.dispatch_workgroups(x as u32, y as u32, 1);
            self.mark(&mut pass, None);
        };
        run(
            "residual",
            &c.residual,
            &c.add[index],
            width.div_ceil(128),
            count,
        );
        run("rms", &c.rms, &l.norms[1][index], count, 1);
        for stripe in &l.gate {
            let (gate, rows) = if l.separate_gate {
                (&self.dense_gate, count)
            } else {
                self.projection_rows(stripe.kind, count)
            };
            run("gate_up", gate, &stripe.binding, stripe.rows, rows);
        }
        for stripe in &l.down {
            let (down, rows) = self.projection_rows(stripe.kind, count);
            run("down", down, &stripe.binding, stripe.rows, rows);
        }
        Ok(readers)
    }

    pub(super) fn run_chain(
        &self,
        mut rows: Vec<DecoderRow<'_>>,
        predict: bool,
        input: Option<Slot>,
    ) -> Result<DecoderOutput> {
        let c = self.decoder.as_ref().context("missing resident decoder")?;
        let count = rows.len();
        let width = c.width;
        ensure!(
            (1..=c.limit).contains(&count) && self.stats.get().is_none(),
            "invalid decoder submission"
        );
        let shared = input.is_some();
        let bytes = (count * width * 4) as u64;
        let mut slot = match input {
            Some(slot) => {
                ensure!(
                    c.ring.owns(&slot) && slot.bytes == bytes,
                    "stale activation mapping"
                );
                slot
            }
            None => c.ring.reserve(bytes)?,
        };
        let index = slot.index;
        for (i, row) in rows.iter().enumerate() {
            ensure!(
                row.caches.len() == c.layers.len()
                    && row.pos < row.capacity
                    && row.capacity <= self.banks.context,
                "invalid decoder cache"
            );
            if !shared {
                ensure!(
                    row.input.len() == width && row.input.iter().all(|v| v.is_finite()),
                    "invalid resident input"
                );
                self.upload(
                    &slot.buffer,
                    (i * width * 4) as u64,
                    bytemuck::cast_slice(&row.input),
                );
            }
        }
        if shared {
            infer_backend::profile::count(|v| {
                v.mapped_in += bytes;
                v.external = slot.external()
            });
        }
        slot.unmap();
        let mut encoder = self.device.create_command_encoder(&Default::default());
        let mut readers = Vec::with_capacity(count * c.layers.len());
        for (i, l) in c.layers.iter().enumerate() {
            readers.extend(self.encode_layer(&mut encoder, &mut rows, i, l, index)?);
            timed_dispatch(
                self,
                "ffn_residual",
                &mut encoder,
                &c.residual,
                &c.add[index],
                width.div_ceil(128),
                count,
            );
        }
        // A local, unsharded head can consume the residual stream directly.
        if let Some(head) = c
            .head
            .as_ref()
            .filter(|h| predict && count * h.vocab <= 65536)
        {
            self.upload(&self.shape, 0, bytemuck::cast_slice(&head.shape));
            timed_dispatch(
                self,
                "head_norm",
                &mut encoder,
                &c.rms,
                &head.norm[index],
                count,
                1,
            );
            for stripe in &head.logits {
                timed_dispatch(
                    self,
                    "logits",
                    &mut encoder,
                    &self.packed,
                    &stripe.binding,
                    stripe.rows,
                    count,
                );
            }
            timed_dispatch(
                self,
                "argmax",
                &mut encoder,
                &self.greedy,
                &self.read_logits,
                1,
                count,
            );
            let vocab = head.vocab;
            let ready = self.completion()?.read_into(
                self,
                encoder,
                &self.x,
                (8 * count) as u64,
                readers,
                move |data| {
                    drop(slot);
                    data.chunks_exact(2)
                        .map(|pair| {
                            let id = pair[0];
                            ensure!(
                                id >= 0. && id < vocab as f32 && id.fract() == 0.,
                                "invalid resident token"
                            );
                            Ok(id as u32)
                        })
                        .collect::<Result<Vec<_>>>()
                },
            )?;
            return Ok(Box::pin(
                async move { Ok(DecoderResult::Tokens(ready.await??)) },
            ));
        }
        if shared {
            return self
                .completion()?
                .map_activation(self, encoder, slot, readers);
        }
        let output = slot.buffer.clone();
        // Reuse the original host rows. No intermediate flat Vec or per-layer map.
        let mut outputs: Vec<_> = rows.into_iter().map(|r| r.input).collect();
        let ready = self.completion()?.read_into(
            self,
            encoder,
            &output,
            (count * width * 4) as u64,
            readers,
            move |data| {
                drop(slot);
                let bytes = std::mem::size_of_val(data);
                infer_backend::profile::count(|v| v.host_copy_bytes += bytes as u64);
                infer_backend::profile::timed("host_copy", bytes, || {
                    for (dst, src) in outputs.iter_mut().zip(data.chunks_exact(width)) {
                        dst.copy_from_slice(src);
                    }
                });
                DecoderResult::Activations(outputs)
            },
        )?;
        Ok(Box::pin(ready))
    }
}
