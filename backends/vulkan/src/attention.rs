//! Cache lifetime is owned by one decoder sequence. A rejected draft is
//! overwritten at the restored cursor and cannot contribute to earlier rows.
use super::Vulkan;
use anyhow::{Context, Result, ensure};
use infer_backend::{Attention, DeviceCache};
use wgpu::BufferUsages as Usage;

pub(super) const PARAM_BYTES: u64 = 32 + 2048 * 4;
pub(super) struct Pipelines {
    rotate: wgpu::ComputePipeline,
    attend: wgpu::ComputePipeline,
}
impl Pipelines {
    pub(super) fn new(device: &wgpu::Device) -> Self {
        let module = device.create_shader_module(wgpu::include_wgsl!("attention.wgsl"));
        let create = |entry| {
            device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
                label: Some(entry),
                layout: None,
                module: &module,
                entry_point: Some(entry),
                compilation_options: Default::default(),
                cache: None,
            })
        };
        Self {
            rotate: create("rotary"),
            attend: create("attend"),
        }
    }
}

use infer_backend::Pending;
use std::sync::Arc;
struct State {
    owner: wgpu::Buffer,
    slots: Vec<usize>,
    geometry: [usize; 6],
    written: usize,
    params: wgpu::Buffer,
    header: [u32; 24],
    single_rotate: wgpu::BindGroup,
    single_attend: wgpu::BindGroup,
    projections: Vec<QkvStripe>,
    output: Vec<super::stripes::Projection>,
    rotate: wgpu::BindGroup,
    attend: wgpu::BindGroup,
    kv: Arc<super::pages::Table>,
}

struct QkvStripe {
    label: &'static str,
    projection: super::stripes::Projection,
    slot: usize,
    shape: [u32; 4],
}

impl Vulkan {
    fn attention_state(&self, op: &Attention<'_>, geometry: [usize; 6]) -> Result<State> {
        let d = &self.device;
        let width = op.kv * op.dim;
        let bytes = (op.capacity * width * 8) as u64;
        ensure!(
            bytes <= d.limits().max_storage_buffer_binding_size as u64,
            "KV binding exceeds device limit"
        );
        let kv = self.banks.open(self, op.output, width, op.capacity)?;
        d.push_error_scope(wgpu::ErrorFilter::OutOfMemory);
        d.push_error_scope(wgpu::ErrorFilter::Validation);
        let params = d.create_buffer(&wgpu::BufferDescriptor {
            label: Some("Theta attention dimensions"),
            size: PARAM_BYTES,
            usage: Usage::COPY_SRC | Usage::COPY_DST | Usage::STORAGE,
            mapped_at_creation: false,
        });
        let group = |pipeline: &wgpu::ComputePipeline, buffers: [&wgpu::Buffer; 4]| {
            let entries: Vec<_> = buffers
                .iter()
                .enumerate()
                .map(|(i, b)| wgpu::BindGroupEntry {
                    binding: i as u32,
                    resource: b.as_entire_binding(),
                })
                .collect();
            d.create_bind_group(&wgpu::BindGroupDescriptor {
                label: None,
                layout: &pipeline.get_bind_group_layout(0),
                entries: &entries,
            })
        };
        let mut offset = 0;
        let mut projections = vec![];
        for (i, id) in op.slots.iter().enumerate() {
            let label = if op.slots.len() == 1 {
                "qkv"
            } else {
                ["q", "k", "v"][i]
            };
            for &slot in self.matrix_slots(id) {
                let (k, rows, kind, _, _) = self.weights[slot];
                let stride = op.heads * op.dim + 2 * width;
                let shape = [stride as u32, offset << 1, k as u32, kind];
                let binding = self.bind_stripe(&self.packed, slot, None, [&self.x, &self.y], shape);
                projections.push(QkvStripe {
                    label,
                    projection: super::stripes::Projection {
                        binding,
                        rows,
                        kind,
                    },
                    slot,
                    shape,
                });
                offset += rows as u32;
            }
        }
        let output = self.reverse_stripes(
            op.output,
            self.matrix_shape(op.output)
                .context("invalid output slot")?
                .1,
        );
        let direct = [&self.x, &self.y, kv.buffer(), &params];
        let single_rotate = group(&self.attention.rotate, direct);
        let single_attend = group(&self.attention.attend, direct);
        let bindings = [&self.x, &self.y, kv.buffer(), &self.batch_params];
        let rotate = group(&self.attention.rotate, bindings);
        let attend = group(&self.attention.attend, bindings);
        let validation = pollster::block_on(d.pop_error_scope());
        let memory = pollster::block_on(d.pop_error_scope());
        if let Some(e) = validation.or(memory) {
            return Err(e.into());
        }
        Ok(State {
            kv,
            owner: self.x.clone(),
            slots: op.slots.to_vec(),
            geometry,
            written: 0,
            single_rotate,
            single_attend,
            header: {
                let mut header = [0; 24];
                header[..6].copy_from_slice(&[
                    op.heads as u32,
                    op.kv as u32,
                    op.dim as u32,
                    0,
                    op.base.to_bits(),
                    op.capacity as u32,
                ]);
                header
            },
            params,
            projections,
            output,
            rotate,
            attend,
        })
    }

    pub(super) fn run_attention(
        &self,
        op: Attention<'_>,
        cache: &mut Option<DeviceCache>,
        defer: bool,
    ) -> Result<Option<Pending>> {
        self.run_rows(&[op], &mut [cache], defer)
    }
    fn prepare(
        &self,
        op: &Attention<'_>,
        cache: &mut Option<DeviceCache>,
        len: usize,
    ) -> Result<bool> {
        if !matches!(op.dim, 64 | 128) || op.capacity > 2048 {
            ensure!(cache.is_none(), "changed live KV geometry");
            return Ok(false);
        }
        ensure!(
            op.pos < op.capacity
                && (1..=256).contains(&op.heads)
                && op.kv > 0
                && op.heads % op.kv == 0
                && op.base.is_finite()
                && op.base >= 1.
                && op.input.iter().all(|v| v.is_finite()),
            "invalid attention parameters"
        );
        let n = op.heads * op.dim;
        let width = op.kv * op.dim;
        let geometry = [
            op.heads,
            op.kv,
            op.dim,
            op.capacity,
            op.output,
            op.base.to_bits() as usize,
        ];
        if cache.is_none() {
            let sizes = match op.slots.len() {
                1 => vec![n + 2 * width],
                3 => vec![n, width, width],
                _ => return Ok(false),
            };
            ensure!(op.pos == 0, "missing KV history");
            if n + 2 * width > 65536
                || op.capacity * width * 8
                    > self.device.limits().max_storage_buffer_binding_size as usize
            {
                return Ok(false);
            }
            for (&slot, rows) in op.slots.iter().zip(sizes) {
                let (k, m, _, gated) = self.matrix_shape(slot).context("invalid QKV slot")?;
                ensure!(k == len && m == rows && !gated, "invalid QKV shape");
            }
            let (k, m, _, gated) = self
                .matrix_shape(op.output)
                .context("invalid output slot")?;
            ensure!(k == n && m == len && !gated, "invalid output shape");
            *cache = Some(Box::new(self.attention_state(op, geometry)?));
        }
        let state = cache
            .as_mut()
            .unwrap()
            .downcast_mut::<State>()
            .context("foreign attention state")?;
        ensure!(
            state.owner == self.x
                && state.geometry == geometry
                && state.slots == op.slots
                && state.written >= op.pos
                && self
                    .matrix_shape(op.output)
                    .is_some_and(|(_, n, _, _)| n == len),
            "stale attention state"
        );
        // Reuse the initialized GPU metadata and patch only the position and
        // newly mapped page. Near the start, coalesce both into one write.
        const INLINE_PAGES: usize = 16;
        if let Some(physical) = state.kv.map(op.pos)? {
            if op.pos < INLINE_PAGES {
                state.header[8 + op.pos] = physical;
            } else {
                self.upload(
                    &state.params,
                    32 + op.pos as u64 * 4,
                    bytemuck::bytes_of(&physical),
                );
            }
        }
        let position = op.pos as u32;
        state.header[3] = position;
        if op.pos < INLINE_PAGES {
            self.upload(
                &state.params,
                0,
                bytemuck::cast_slice(&state.header[..9 + op.pos]),
            );
        } else {
            self.upload(&state.params, 12, bytemuck::bytes_of(&position));
        }
        Ok(true)
    }
    pub(super) fn run_rows(
        &self,
        ops: &[Attention<'_>],
        caches: &mut [&mut Option<DeviceCache>],
        defer: bool,
    ) -> Result<Option<Pending>> {
        self.run_rows_from(ops, caches, defer, None)
    }

    pub(super) fn run_rows_from(
        &self,
        ops: &[Attention<'_>],
        caches: &mut [&mut Option<DeviceCache>],
        defer: bool,
        source: Option<(&super::sequence::Gathered, usize)>,
    ) -> Result<Option<Pending>> {
        let mut encoder = self.device.create_command_encoder(&Default::default());
        let resident = if let Some((input, row)) = source {
            ensure!(
                ops.len() == 1,
                "resident sequence attention uses a single KV position"
            );
            Some((input.row(row)?, input.width))
        } else {
            None
        };
        let direct = if defer && self.stats.get().is_none() {
            self.direct_projection(
                ops.first().context("empty attention")?.output,
                ops.len(),
                true,
            )?
        } else {
            None
        };
        let Some(readers) = self.encode_rows(
            ops,
            caches,
            &mut encoder,
            source.is_none(),
            resident,
            direct.as_ref(),
        )?
        else {
            return Ok(None);
        };
        let rows = ops.len();
        let len = source.map_or_else(|| ops[0].input.len(), |(input, _)| input.width);
        let result = if let Some(target) = direct {
            target.submit(self, encoder, readers)?
        } else if defer && self.stats.get().is_none() {
            self.completion()?
                .submit(self, encoder, &self.x, (rows * len * 4) as u64, readers)?
        } else {
            let result = self.finish(
                encoder,
                &self.x,
                (rows * len * 4) as u64,
                (rows * (len * 4 + 32)) as u64,
            )?;
            ensure!(
                result.iter().all(|x| x.is_finite()),
                "nonfinite GPU attention"
            );
            Pending::Ready(result)
        };
        Ok(Some(result))
    }
    pub(super) fn encode_rows(
        &self,
        ops: &[Attention<'_>],
        caches: &mut [&mut Option<DeviceCache>],
        encoder: &mut wgpu::CommandEncoder,
        upload: bool,
        resident: Option<(wgpu::BufferBinding<'_>, usize)>,
        direct: Option<&super::reduction::Projection<'_>>,
    ) -> Result<Option<Vec<Arc<super::pages::Table>>>> {
        let rows = ops.len();
        ensure!(
            (1..=4).contains(&rows) && caches.len() == rows,
            "invalid attention batch size"
        );
        let op = &ops[0];
        let len = if upload {
            op.input.len()
        } else {
            resident
                .as_ref()
                .map_or(op.heads * op.dim, |(_, width)| *width)
        };
        ensure!(
            (1..=65536 / rows).contains(&len)
                && op.kv <= op.heads
                && op.heads <= 256
                && op.dim <= 65536,
            "invalid attention shape"
        );
        let n = op.heads * op.dim;
        let width = op.kv * op.dim;
        if rows > 1 {
            ensure!((n + 2 * width) * rows <= 65536, "batch exceeds GPU scratch");
        }
        for (item, cache) in ops.iter().zip(caches.iter_mut()) {
            ensure!(
                item.slots == op.slots
                    && item.output == op.output
                    && item.heads == op.heads
                    && item.kv == op.kv
                    && item.dim == op.dim
                    && (!upload || item.input.len() == len),
                "mixed attention layer"
            );
            if !self.prepare(item, cache, len)? {
                return Ok(None);
            }
        }
        let state = caches[0].as_ref().unwrap().downcast_ref::<State>().unwrap();

        let mut readers = Vec::with_capacity(rows);
        for (row, (item, cache)) in ops.iter().zip(caches.iter()).enumerate() {
            let current = cache.as_ref().unwrap().downcast_ref::<State>().unwrap();
            ensure!(
                current.kv.buffer() == state.kv.buffer(),
                "separate KV banks"
            );
            readers.push(current.kv.clone());
            if upload {
                self.upload(
                    &self.x,
                    (row * len * 4) as u64,
                    bytemuck::cast_slice(item.input),
                );
            }
            if rows > 1 {
                if let Some(mut stats) = self.stats.get() {
                    stats.copy_bytes += 32 + (item.pos as u64 + 1) * 4;
                    self.stats.set(Some(stats));
                }
                self.copy(
                    encoder,
                    &current.params,
                    &self.batch_params,
                    row as u64 * PARAM_BYTES,
                    32 + (item.pos as u64 + 1) * 4,
                );
            }
        }
        // Compute dispatches have separate resource usage scopes. The
        // encoder inserts storage dependencies within this single pass.
        let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
            label: Some("decoder attention"),
            timestamp_writes: self.stats.get().and(self.timestamps.as_ref()).map(
                |(query_set, _)| wgpu::ComputePassTimestampWrites {
                    query_set,
                    beginning_of_pass_write_index: Some(0),
                    end_of_pass_write_index: Some(1),
                },
            ),
        });
        let mut dispatch = |label,
                            pipe: &wgpu::ComputePipeline,
                            group: &wgpu::BindGroup,
                            count: u32,
                            batch: usize| {
            pass.set_pipeline(pipe);
            pass.set_bind_group(0, group, &[]);
            self.mark(&mut pass, Some((label, count as usize)));
            pass.dispatch_workgroups(count, batch as u32, 1);
            self.mark(&mut pass, None);
        };
        for stripe in &state.projections {
            let (projection, batch) = self.projection_rows(stripe.projection.kind, rows);
            let direct;
            let binding = if let Some((input, _)) = &resident {
                direct = self.bind_stripe_input(
                    projection,
                    stripe.slot,
                    None,
                    wgpu::BindingResource::Buffer(input.clone()),
                    &self.y,
                    stripe.shape,
                );
                &direct
            } else {
                &stripe.projection.binding
            };
            dispatch(
                stripe.label,
                projection,
                binding,
                stripe.projection.rows as u32,
                batch,
            );
        }
        dispatch(
            "rope",
            &self.attention.rotate,
            if rows == 1 {
                &state.single_rotate
            } else {
                &state.rotate
            },
            (n + width).div_ceil(128) as u32,
            rows,
        );
        dispatch(
            "attention",
            &self.attention.attend,
            if rows == 1 {
                &state.single_attend
            } else {
                &state.attend
            },
            op.heads as u32,
            rows,
        );
        if let Some(target) = direct {
            let (_, batch) = self.projection_rows(state.output[0].kind, rows);
            dispatch("output", target.pipe, &target.group, len as u32, batch);
        } else {
            for stripe in &state.output {
                let (output, batch) = self.projection_rows(stripe.kind, rows);
                dispatch("output", output, &stripe.binding, stripe.rows as u32, batch);
            }
        }
        drop(pass);
        for (cache, item) in caches.iter_mut().zip(ops) {
            cache
                .as_mut()
                .unwrap()
                .downcast_mut::<State>()
                .unwrap()
                .written = item.pos + 1;
        }
        Ok(Some(readers))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn identity(n: usize, rows: usize) -> Vec<u8> {
        let mut data = Vec::new();
        for row in 0..rows {
            for block in 0..n / 32 {
                data.extend([0, 60]); // FP16 scale 1
                data.extend((0..32).map(|lane| u8::from(block * 32 + lane == row % n)));
            }
        }
        data
    }

    #[test]
    #[ignore = "requires a physical Vulkan adapter"]
    fn k_words_match_scalar_weights_for_odd_row_counts() -> Result<()> {
        let mut dev = crate::open(0)?;
        let x: Vec<f32> = (0..256).map(|i| ((13 * i) % 17 - 8) as f32).collect();
        for (kind, stride) in [(12, 144), (14, 210)] {
            let mut data = vec![0u8; 3 * stride];
            let mut expected = Vec::new();
            for (r, block) in data.chunks_exact_mut(stride).enumerate() {
                for (j, v) in block.iter_mut().enumerate() {
                    *v = (j * 73 + r * 101) as u8;
                }
                if kind == 12 {
                    block[..4].copy_from_slice(&[0, 60, 0, 60]);
                } else {
                    block[208..].copy_from_slice(&[0, 60]);
                }
                let mut total = 0.;
                for (i, &input) in x.iter().enumerate() {
                    let weight = if kind == 12 {
                        let j = i / 32;
                        let a = if j < 4 {
                            block[4 + j] & 63
                        } else {
                            (block[8 + j] & 15) | ((block[j] >> 6) << 4)
                        };
                        let m = if j < 4 {
                            block[8 + j] & 63
                        } else {
                            (block[8 + j] >> 4) | ((block[4 + j] >> 6) << 4)
                        };
                        let q = (block[16 + i / 64 * 32 + i % 32] >> (4 * (j % 2))) & 15;
                        i32::from(a) * i32::from(q) - i32::from(m)
                    } else {
                        let j = i % 128 / 32;
                        let lo = (block[i / 128 * 64 + i % 64] >> (j / 2 * 4)) & 15;
                        let hi = (block[128 + i / 128 * 32 + i % 32] >> (j * 2)) & 3;
                        (i32::from(lo | (hi << 4)) - 32) * i32::from(block[192 + i / 16] as i8)
                    };
                    total += input * weight as f32;
                }
                expected.push(total);
            }
            let slot = dev.pin_quant(&data, 256, kind, false)?;
            assert_eq!(dev.matvec(slot, &x)?, expected);
            let min = expected
                .iter()
                .enumerate()
                .min_by(|a, b| a.1.total_cmp(b.1))
                .unwrap()
                .0;
            let max = expected
                .iter()
                .enumerate()
                .max_by(|a, b| a.1.total_cmp(b.1))
                .unwrap()
                .0;
            let pair: Vec<_> = x.iter().copied().chain(x.iter().map(|v| -v)).collect();
            assert_eq!(
                dev.greedy_pair(slot, &pair)?,
                Some([max as u32, min as u32])
            );
        }
        Ok(())
    }

    #[test]
    #[ignore = "requires a physical Vulkan adapter with mappable primary buffers"]
    fn tensor_chain_merges_rounded_peer_once_and_releases_slots() -> Result<()> {
        use infer_backend::{DecoderLayer, TensorInput, TensorResult, TensorStep};
        let mut dev = crate::open(0)?;
        dev.set_kv_context(16);
        let output = dev.pin_quant(&identity(128, 128), 128, 8, false)?;
        let layer = DecoderLayer {
            qkv: vec![dev.pin_quant(&identity(128, 384), 128, 8, false)?],
            output,
            gate: dev.pin_quant(&identity(128, 256), 128, 8, true)?,
            up: None,
            down: output,
            norms: [&[1.; 128], &[1.; 128]],
        };
        assert!(dev.configure_reduction(128)?);
        assert_eq!(
            dev.configure_decoder(&[layer], 2, 2, 10000., 1e-5, None)?,
            4
        );
        let x: Vec<_> = (0..128).map(|i| (i as f32 - 64.) / 32.).collect();
        let normalize = |v: &[f32]| (v.iter().map(|a| a * a).sum::<f32>() / 128. + 1e-5).sqrt();
        let rms = normalize(&x);
        let residual: Vec<_> = x.iter().map(|v| v + v / rms).collect();
        let rms = normalize(&residual);
        for (mode, expected_tag, tol) in [
            ("fp32", 2, 1e-4),
            ("fp16", 5, 0.003),
            ("bf16", 6, 0.02),
            ("int8", 7, 0.025),
            ("auto", 0, 0.025),
        ] {
            assert!(dev.configure_tensor_chain(mode)?);
            let mut cache = None;
            let first = dev.tensor_step(TensorStep {
                layer: 0,
                pos: 0,
                capacity: 4,
                cache: &mut cache,
                input: TensorInput::Start(x.clone()),
            })?;
            let TensorResult::Contribution { state, tag, data } = pollster::block_on(first)? else {
                panic!("expected FFN")
            };
            assert!(expected_tag == 0 || tag == expected_tag);
            let mut peer = dev.reduction_input()?;
            {
                let mut view = peer.write();
                let dst: &mut [u8] = bytemuck::cast_slice_mut(view.as_mut().as_mut());
                dst[..data.len()].copy_from_slice(&data);
                if tag == 7 {
                    dst[4..132].fill(0xff);
                }
            }
            let last = dev.tensor_step(TensorStep {
                layer: 1,
                pos: 0,
                capacity: 4,
                cache: &mut cache,
                input: TensorInput::Continue { state, peer, tag },
            })?;
            let TensorResult::Complete(y) = pollster::block_on(last)? else {
                panic!("expected merged residual")
            };
            let view = y.read();
            for (v, a) in residual.iter().zip(view.as_ref().as_ref().iter().copied()) {
                let z = v / rms;
                let local = z * z / (1. + (-z).exp());
                let remote = if tag == 7 {
                    -f32::from_le_bytes(data[..4].try_into()?)
                } else {
                    local
                };
                let expected = v + local + remote;
                assert!((a - expected).abs() < tol, "{mode}: {a} vs {expected}");
            }
        }
        assert_eq!(dev.page_stats().live, 0);
        Ok(())
    }

    #[test]
    #[ignore = "requires a physical Vulkan adapter with mappable primary buffers"]
    fn direct_reduction_pins_rows_and_adds_the_residual_once() -> Result<()> {
        use infer_backend::DecoderResult;
        let mut dev = crate::open(0)?;
        let dim = 192; // partial final workgroup
        assert!(!dev.configure_reduction(0)?);
        assert!(dev.configure_reduction(dim)?);
        let gate = dev.pin_quant(&identity(dim, 2 * dim), dim, 8, true)?;
        let down = dev.pin_quant(&identity(dim, dim), dim, 8, false)?;
        let x: Vec<_> = (0..4 * dim).map(|i| (i as f32 - 312.) / 256.).collect();
        let Pending::Tensor(batch) = dev.submit_batch(gate, down, &x, 4)? else {
            panic!("missing GPU contribution")
        };
        let (parts, rows) = pollster::block_on(batch)?;
        assert!(matches!(parts, infer_backend::ProjectionValues::Mapped(_)));
        let parts = parts.into_host();
        // Overwrite projection scratch before reducing in reverse wire order.
        let _ = dev.gated_down(gate, down, &vec![1.; dim])?;
        let mut outputs = Vec::new();
        for (lane, local) in rows.into_iter().enumerate().rev() {
            let residual = vec![2.5 + lane as f32; dim];
            let mut slot = dev.reduction_input()?;
            let mut expected = Vec::new();
            {
                let mut view = slot.write();
                for (i, remote) in view.as_mut().as_mut().iter_mut().enumerate() {
                    *remote = i as f32 / 64. - 1.25;
                    expected.push(residual[i] + (parts[lane * dim + i] + *remote));
                }
            }
            outputs.push((
                dev.submit_reduction(local, slot, infer_backend::Residual::Host(&residual), None)?,
                expected,
            ));
        }
        let extra = (0..4)
            .map(|_| dev.reduction_input())
            .collect::<Result<Vec<_>>>()?;
        assert!(dev.reduction_input().is_err());
        drop(extra);
        for (pending, expected) in outputs.into_iter().rev() {
            let DecoderResult::Mapped(result) = pollster::block_on(pending)? else {
                panic!("missing mapped result")
            };
            assert_eq!(result.read().as_ref().as_ref(), expected);
        }
        // Dropping a partially written RX lease never schedules a sum.
        for _ in 0..5 {
            let mut partial = dev.reduction_input()?;
            partial.write().as_mut().as_mut()[0] = f32::NAN;
        }
        let Pending::Tensor(next) = dev.submit_gated_down(gate, down, &x[..dim])? else {
            panic!("missing GPU contribution")
        };
        let (_, mut rows) = pollster::block_on(next)?;
        assert!(dev.configure_reduction(dim)?);
        let slot = dev.reduction_input()?;
        assert!(
            dev.submit_reduction(
                rows.pop().unwrap(),
                slot,
                infer_backend::Residual::Host(&x[..dim]),
                None
            )
            .is_err()
        );
        Ok(())
    }

    #[test]
    #[ignore = "requires a physical Vulkan adapter"]
    fn mixed_q4_k_q6_k_chain_matches_fused_gqa_across_positions() -> Result<()> {
        use infer_backend::{DecoderLayer, DecoderResult, DecoderRow};
        let mut dev = crate::open(0)?;
        dev.set_kv_context(16);
        // Exact unit diagonals, one GGML superblock per row.
        let mut q = vec![0u8; 256 * 144];
        for (i, block) in q.chunks_exact_mut(144).enumerate() {
            block[1] = 60;
            block[4..8].fill(1);
            block[12..16].fill(1);
            block[16 + (i / 64) * 32 + i % 32] = 1 << ((i / 32 % 2) * 4);
        }
        let mut v = vec![0u8; 64 * 210];
        for (i, block) in v.chunks_exact_mut(210).enumerate() {
            block[128..192].fill(0xaa);
            block[192..208].fill(1);
            block[209] = 60;
            block[i] = 1;
        }
        let split = vec![
            dev.pin_quant(&q, 256, 12, false)?,
            dev.pin_quant(&q[..64 * 144], 256, 12, false)?,
            dev.pin_quant(&v, 256, 14, false)?,
        ];
        let mut fused = identity(256, 256);
        fused.extend(identity(256, 64));
        fused.extend(identity(256, 64));
        let fused = vec![dev.pin_quant(&fused, 256, 8, false)?];
        let output = dev.pin_quant(&identity(256, 256), 256, 8, false)?;
        let gate = dev.pin_quant(&identity(256, 512), 256, 8, true)?;
        assert_eq!(dev.attention_limit(&split[..2], output, 64, 64), 1);
        assert_eq!(dev.attention_limit(&split, output, 128, 64), 1);
        let mut run = |qkv, count: usize| -> Result<Vec<Vec<f32>>> {
            let layer = DecoderLayer {
                qkv,
                output,
                gate,
                up: None,
                down: output,
                norms: [&[1.; 256]; 2],
            };
            assert_eq!(
                dev.configure_decoder(&[layer], 4, 1, 10000., 1e-5, None)?,
                4
            );
            let mut caches: [Option<DeviceCache>; 4] = Default::default();
            let mut values = Vec::new();
            for pos in 0..3 {
                let rows = caches
                    .iter_mut()
                    .take(count)
                    .enumerate()
                    .map(|(lane, cache)| DecoderRow {
                        input: (0..256)
                            .map(|i| ((i * 7 + lane * 13 + pos * 19) as f32).sin())
                            .collect(),
                        caches: vec![cache],
                        pos,
                        capacity: 4,
                    })
                    .collect();
                let DecoderResult::Activations(batch) =
                    pollster::block_on(dev.submit_decoder(rows, false)?)?
                else {
                    panic!("unexpected token")
                };
                values.extend(batch);
            }
            Ok(values)
        };
        for count in [1, 4] {
            let expected = run(fused.clone(), count)?;
            let actual = run(split.clone(), count)?;
            assert_eq!(actual.len(), 3 * count);
            for (a, b) in actual.iter().flatten().zip(expected.iter().flatten()) {
                assert!(
                    (a - b).abs() < 2e-5 * (1. + b.abs()),
                    "mixed {a}, fused {b}"
                );
            }
        }
        assert_eq!(dev.page_stats().live, 0);
        Ok(())
    }

    #[test]
    #[ignore = "requires a physical Vulkan adapter"]
    fn mapped_ring_pins_inflight_and_unconsumed_results() -> Result<()> {
        use infer_backend::{DecoderLayer, DecoderResult, DecoderRow};
        let mut dev = crate::open(0)?;
        dev.set_kv_context(16);
        let output = dev.pin_quant(&identity(128, 128), 128, 8, false)?;
        let layer = DecoderLayer {
            qkv: vec![dev.pin_quant(&identity(128, 384), 128, 8, false)?],
            output,
            gate: dev.pin_quant(&identity(128, 256), 128, 8, true)?,
            up: None,
            down: output,
            norms: [&[1.; 128]; 2],
        };
        dev.configure_decoder(&[layer], 2, 2, 10000., 1e-5, None)?;
        let mut pending = Vec::new();
        for lane in 0..4 {
            let mut slot = dev.decoder_input(1)?.context("missing shared storage")?;
            assert_eq!(slot.index(), lane);
            {
                let mut view = slot.write();
                let row = view.as_mut().as_mut();
                row.fill(0.);
                row[lane] = 1.;
            }
            let mut cache = None;
            let row = DecoderRow {
                input: vec![],
                pos: 0,
                capacity: 4,
                caches: vec![&mut cache],
            };
            pending.push(dev.submit_mapped(vec![row], false, slot)?);
        }
        assert!(dev.decoder_input(1).is_err());
        // Abandon one result. Later completions on the same poll worker fence its release.
        drop(pending.remove(1));
        let mut held = Vec::new();
        for (future, lane) in pending.into_iter().zip([0, 2, 3]) {
            let DecoderResult::Mapped(slot) = pollster::block_on(future)? else {
                panic!("missing mapping")
            };
            {
                let view = slot.read();
                let row = view.as_ref().as_ref();
                assert!(row[lane] > 1. && row.iter().filter(|&&v| v != 0.).count() == 1);
            }
            held.push(slot);
        }
        let next = dev.decoder_input(1)?.unwrap();
        assert_eq!(next.index(), 1);
        assert!(dev.decoder_input(1).is_err());
        // A split payload may outlive both the original batch and send future.
        let bytes = held.remove(0).into_bytes();
        let fragment = bytes.slice(0..4);
        assert_eq!(fragment.as_ptr(), bytes.as_ptr());
        drop(bytes);
        let waiting = dev.decoder_wait().context("ring should still be full")?;
        assert!(dev.decoder_input(1).is_err());
        assert!(f32::from_le_bytes(fragment[..].try_into()?) > 1.);
        drop(fragment);
        pollster::block_on(waiting);
        assert_eq!(dev.decoder_input(1)?.unwrap().index(), 0);
        drop(next);
        drop(held);
        assert_eq!(dev.page_stats().live, 0);
        Ok(())
    }

    #[test]
    #[ignore = "requires a physical Metal or Vulkan adapter"]
    fn dense_decoder_applies_silu_only_to_the_gate_projection() -> Result<()> {
        use infer_backend::{DecoderLayer, DecoderResult, DecoderRow};
        let mut dev = if cfg!(all(target_os = "macos", target_arch = "aarch64")) {
            crate::open_metal(0)?
        } else {
            crate::open(0)?
        };
        dev.set_kv_context(16);
        let diagonal = |rows, coefficient| {
            (0..128 * rows)
                .map(|i| {
                    if i / 128 % 128 == i % 128 {
                        coefficient
                    } else {
                        0.
                    }
                })
                .collect::<Vec<f32>>()
        };
        let identity = dev.pin_rows(&diagonal(128, 1.), 128)?;
        let layer = DecoderLayer {
            qkv: vec![dev.pin_rows(&diagonal(384, 1.), 128)?],
            output: identity,
            gate: dev.pin_rows(&diagonal(128, 0.5), 128)?,
            up: Some(dev.pin_rows(&diagonal(128, 2.), 128)?),
            down: identity,
            norms: [&[1.; 128]; 2],
        };
        let eps = 1e-5;
        assert_eq!(dev.configure_decoder(&[layer], 2, 2, 10000., eps, None)?, 4);
        let mut cache = None;
        let x: Vec<_> = (0..128).map(|i| (i as f32 - 55.) / 32.).collect();
        let rms = |row: &[f32]| (row.iter().map(|v| v * v).sum::<f32>() / 128. + eps).sqrt();
        let scale = rms(&x);
        let residual: Vec<_> = x.iter().map(|v| v + v / scale).collect();
        let scale = rms(&residual);
        let row = DecoderRow {
            input: x,
            pos: 0,
            capacity: 4,
            caches: vec![&mut cache],
        };
        let DecoderResult::Activations(outputs) =
            pollster::block_on(dev.submit_decoder(vec![row], false)?)?
        else {
            anyhow::bail!("missing dense activation");
        };
        for (&actual, residual) in outputs[0].iter().zip(residual) {
            let hidden = residual / scale;
            let gate = 0.5 * hidden;
            let expected = residual + gate / (1. + (-gate).exp()) * (2. * hidden);
            assert!((actual - expected).abs() < 2e-5 * (1. + expected.abs()));
        }
        Ok(())
    }

    #[test]
    #[ignore = "requires Metal or a Vulkan adapter"]
    fn unequal_dense_stripes_match_a_contiguous_decoder() -> Result<()> {
        use infer_backend::{DecoderLayer, DecoderResult, DecoderRow};
        let mut dev = if cfg!(all(target_os = "macos", target_arch = "aarch64")) {
            crate::open_metal(0)?
        } else {
            crate::open(0)?
        };
        dev.set_kv_context(16);
        let norm = [1.; 128];
        let mut reference = Vec::new();
        for stripes in [false, true] {
            let mut matrix = |k, n, cuts: &[usize], seed| -> Result<usize> {
                let data: Vec<f32> = (0..k * n)
                    .map(|i| (((i * 31 + i / k * 7 + seed) % 113) as f32 - 56.) / 2048.)
                    .collect();
                let mut slots = Vec::new();
                let mut start = 0;
                for end in cuts.iter().copied().filter(|_| stripes).chain([n]) {
                    slots.push(dev.pin_rows(&data[start * k..end * k], k)?);
                    start = end;
                }
                dev.attention_matrix(&slots)?
                    .context("dense stripes were not admitted")
            };
            let layer = DecoderLayer {
                qkv: vec![
                    matrix(128, 128, &[35], 7)?,
                    matrix(128, 64, &[17], 23)?,
                    matrix(128, 64, &[38], 43)?,
                ],
                output: matrix(128, 128, &[55], 37)?,
                gate: matrix(128, 173, &[63, 111], 29)?,
                up: Some(matrix(128, 173, &[41, 90, 139], 41)?),
                down: matrix(173, 128, &[49], 31)?,
                norms: [&norm; 2],
            };
            let head = matrix(128, 193, &[31, 122], 53)?;
            assert_eq!(
                dev.configure_decoder(&[layer], 2, 1, 10000., 1e-5, Some((head, &norm)))?,
                4
            );
            let mut caches = [None, None];
            for pos in 0..3 {
                let rows = caches
                    .iter_mut()
                    .enumerate()
                    .map(|(i, cache)| DecoderRow {
                        input: (0..128)
                            .map(|j| ((j + i * 7 + pos * 13) as f32 - 55.) / 64.)
                            .collect(),
                        pos,
                        capacity: 4,
                        caches: vec![cache],
                    })
                    .collect();
                let result = pollster::block_on(dev.submit_decoder(rows, pos == 2)?)?;
                match result {
                    DecoderResult::Activations(rows) if !stripes && pos < 2 => {
                        reference.push(rows.into_iter().flatten().collect::<Vec<_>>());
                    }
                    DecoderResult::Activations(rows) if pos < 2 => {
                        assert_eq!(
                            rows.iter().map(Vec::len).sum::<usize>(),
                            reference[pos].len()
                        );
                        for (i, (actual, expected)) in
                            rows.into_iter().flatten().zip(&reference[pos]).enumerate()
                        {
                            assert!(
                                (actual - expected).abs() < 2e-5 * (1. + expected.abs()),
                                "stripe case {stripes} position {pos} element {i} got {actual} expected {expected}"
                            );
                        }
                    }
                    DecoderResult::Tokens(tokens) if !stripes && pos == 2 => {
                        reference.push(tokens.into_iter().map(|t| t as f32).collect());
                    }
                    DecoderResult::Tokens(tokens) if pos == 2 => {
                        assert_eq!(
                            tokens,
                            reference[pos].iter().map(|&t| t as u32).collect::<Vec<_>>()
                        );
                    }
                    _ => anyhow::bail!("unexpected dense decoder result"),
                }
            }
            drop(caches);
            assert_eq!(dev.page_stats().live, 0);
        }
        Ok(())
    }

    #[test]
    #[ignore = "requires a physical Vulkan adapter"]
    fn resident_chain_matches_two_cpu_blocks_and_reuses_rows() -> Result<()> {
        use infer_backend::{DecoderLayer, DecoderRow};
        let mut dev = crate::open(0)?;
        dev.set_kv_context(16);
        let scales: [Vec<f32>; 4] = std::array::from_fn(|i| {
            (0..128)
                .map(|j| 0.25 + ((j + 3 * i) % 13) as f32 / 16.)
                .collect()
        });
        let mut layers = Vec::new();
        for pair in scales.chunks_exact(2) {
            let output = dev.pin_quant(&identity(128, 128), 128, 8, false)?;
            layers.push(DecoderLayer {
                qkv: vec![dev.pin_quant(&identity(128, 384), 128, 8, false)?],
                output,
                gate: dev.pin_quant(&identity(128, 256), 128, 8, true)?,
                up: None,
                down: output,
                norms: [&pair[0], &pair[1]],
            });
        }
        let eps = 1e-5;
        assert_eq!(dev.configure_decoder(&layers, 2, 2, 10000., eps, None)?, 4);
        let mut caches: [[Option<DeviceCache>; 2]; 4] = Default::default();
        let rows: Vec<_> = caches
            .iter_mut()
            .enumerate()
            .map(|(i, c)| DecoderRow {
                input: (0..128)
                    .map(|j| (i as f32) * ((j + 3 * i) as f32).sin())
                    .collect(),
                caches: c.iter_mut().collect(),
                pos: 0,
                capacity: 4,
            })
            .collect();
        let addresses: Vec<_> = rows.iter().map(|r| r.input.as_ptr()).collect();
        let mut reference: Vec<_> = rows.iter().map(|r| r.input.clone()).collect();
        // At position zero each head attends only to its own V. Identity
        // weights make the two residual additions independently checkable.
        for x in &mut reference {
            for (step, scale) in scales.iter().enumerate() {
                let rms = (x.iter().map(|v| v * v).sum::<f32>() / 128. + eps).sqrt();
                for (v, w) in x.iter_mut().zip(scale) {
                    let z = *v * w / rms;
                    *v += if step % 2 == 0 {
                        z
                    } else {
                        z * z / (1. + (-z).exp())
                    };
                }
            }
        }
        let pending = dev.submit_decoder(rows, false)?;
        drop(caches);
        let infer_backend::DecoderResult::Activations(outputs) = pollster::block_on(pending)?
        else {
            panic!("unexpected tokens")
        };
        assert_eq!(outputs.len(), 4);
        for ((actual, expected), ptr) in outputs.iter().zip(reference).zip(addresses) {
            assert_eq!(actual.as_ptr(), ptr);
            for (a, b) in actual.iter().zip(expected) {
                assert!((a - b).abs() < 2e-5 * (1. + b.abs()), "GPU {a}, CPU {b}");
            }
        }
        let head = dev.pin_quant(&identity(128, 128), 128, 8, false)?;
        dev.configure_decoder(&layers, 2, 2, 10000., eps, Some((head, &[1.; 128])))?;
        let mut caches: [[Option<DeviceCache>; 2]; 4] = Default::default();
        let expected = [7, 64, 80, 127];
        let rows = caches
            .iter_mut()
            .zip(expected)
            .map(|(c, hot)| {
                let mut input = vec![0.; 128];
                input[hot] = 1.;
                DecoderRow {
                    input,
                    pos: 0,
                    capacity: 4,
                    caches: c.iter_mut().collect(),
                }
            })
            .collect();
        let infer_backend::DecoderResult::Tokens(tokens) =
            pollster::block_on(dev.submit_decoder(rows, true)?)?
        else {
            panic!("expected GPU token selection")
        };
        assert_eq!(tokens, expected.map(|v| v as u32));
        drop(caches);
        assert_eq!(dev.page_stats().live, 0);
        Ok(())
    }

    #[test]
    #[ignore = "requires a physical Vulkan adapter"]
    fn grouped_attention_overwrites_rejected_drafts_and_keeps_lowest_tie() -> Result<()> {
        let mut dev = crate::open(0)?;
        let output = dev.pin_quant(&identity(128, 128), 128, 8, false)?;
        let kv = dev.pin_quant(&identity(128, 64), 128, 8, false)?;
        let mut cache = None;
        let mut x = [0f32; 128];
        let slots = [output, kv, kv];
        let project = |dev: &mut dyn infer_backend::Backend,
                       cache: &mut Option<DeviceCache>,
                       input: &[f32],
                       pos| {
            dev.attention(
                Attention {
                    slots: &slots,
                    output,
                    input,
                    heads: 2,
                    kv: 1,
                    dim: 64,
                    pos,
                    capacity: 4,
                    base: 10000.,
                },
                cache,
            )
        };
        x[0] = 1.;
        x[64] = 2.;
        assert!(project(dev.as_mut(), &mut cache, &x, 1).is_err());
        let first = project(dev.as_mut(), &mut cache, &x, 0)?.unwrap();
        assert_eq!((first[0], first[64]), (1., 1.));
        x[0] = 9.;
        project(dev.as_mut(), &mut cache, &x, 1)?;
        x[0] = 3.;
        let second = project(dev.as_mut(), &mut cache, &x, 1)?.unwrap();
        for (head, q) in [3f32, 2.].into_iter().enumerate() {
            let prior = (q * 1f32.cos() / 8.).exp();
            let current = (q * 3. / 8.).exp();
            let expected = (prior + 3. * current) / (prior + current);
            assert!((second[head * 64] - expected).abs() < 1e-5);
        }
        assert!(project(dev.as_mut(), &mut cache, &x, 3).is_err());
        x[65] = 4.;
        x[7] = 4.;
        dev.trace_dispatch(true);
        assert_eq!(dev.greedy(output, &x)?, Some(7));
        assert_eq!(dev.take_dispatch().unwrap().readback, 4);
        assert_eq!(dev.greedy_score(output, &x)?, Some((7, 4.)));
        assert_eq!(dev.take_dispatch().unwrap().readback, 8);
        Ok(())
    }

    #[test]
    #[ignore = "requires a physical Vulkan adapter"]
    fn two_readbacks_and_cancelled_kv_keep_results_isolated() -> Result<()> {
        let mut dev = crate::open(0)?;
        dev.set_kv_budget(2 * 4 * 64 * 8);
        let out = dev.pin_quant(&identity(128, 128), 128, 8, false)?;
        let kv = dev.pin_quant(&identity(128, 64), 128, 8, false)?;
        let gate = dev.pin_quant(&identity(128, 256), 128, 8, true)?;
        let slots = [out, kv, kv];
        let submit = |dev: &mut dyn infer_backend::Backend, cache: &mut Option<DeviceCache>, v| {
            let mut input = [0.; 128];
            input[0] = v;
            dev.submit_attention(
                Attention {
                    slots: &slots,
                    output: out,
                    input: &input,
                    heads: 2,
                    kv: 1,
                    dim: 64,
                    pos: 0,
                    capacity: 4,
                    base: 10000.,
                },
                cache,
            )?
            .context("expected Vulkan attention")
        };
        let (mut a, mut b) = (None, None);
        let sample = infer_backend::profile::Sample::start();
        let first =
            infer_backend::profile::scope(Some(&sample), || submit(dev.as_mut(), &mut a, 1.))?;
        let second = submit(dev.as_mut(), &mut b, 3.)?;
        let direct = matches!(second, Pending::Mapped(_));
        assert!(direct || matches!(second, Pending::Async(_)));
        assert!(submit(dev.as_mut(), &mut None, 7.).is_err());
        assert_eq!(pollster::block_on(second.complete())?[0], 3.);
        assert_eq!(pollster::block_on(first.complete())?[0], 1.);
        let stats = sample.snapshot();
        assert_eq!(stats.submits, 1);
        assert_eq!(stats.write_bytes, 548);
        if direct {
            assert_eq!(
                (
                    stats.copy_bytes,
                    stats.readback_bytes,
                    stats.host_copy_bytes,
                    stats.mapped_out
                ),
                (0, 0, 0, 512)
            );
        } else {
            assert_eq!(
                (
                    stats.copy_bytes,
                    stats.readback_bytes,
                    stats.host_copy_bytes
                ),
                (512, 512, 512)
            );
        }
        assert!(!stats.invalid_timestamps);
        assert!(stats.completed_ns >= stats.submit_ns);
        if !stats.operators.iter().all(|o| o.0 == "host_copy") {
            for op in ["q", "k", "v", "attention", "output"] {
                assert!(stats.operators.iter().any(|o| o.0 == op), "missing {op}");
            }
        }
        drop(a);
        drop(b);
        let cancelled = submit(dev.as_mut(), &mut None, 9.)?;
        drop(cancelled);
        let next = submit(dev.as_mut(), &mut None, 5.)?;
        assert_eq!(pollster::block_on(next.complete())?[0], 5.);
        dev.set_kv_budget(4 * 4 * 64 * 8);
        let mut caches: [Option<DeviceCache>; 4] = Default::default();
        let mut pending = Vec::new();
        for (i, cache) in caches.iter_mut().enumerate() {
            let value = (i + 1) as f32;
            pending.push((value, submit(dev.as_mut(), cache, value)?));
        }
        assert!(submit(dev.as_mut(), &mut None, 6.).is_err());
        drop(caches);
        for (value, result) in pending.into_iter().rev() {
            assert_eq!(pollster::block_on(result.complete())?[0], value);
        }
        let x = [2.; 128];
        let expected = dev.gated_down(gate, out, &x)?;
        let projection = dev.submit_gated_down(gate, out, &x)?;
        assert_eq!(matches!(projection, Pending::Mapped(_)), direct);
        assert_eq!(pollster::block_on(projection.complete())?, expected);
        for rows in 2..=4 {
            let input: Vec<_> = (0..rows * 128).map(|i| i as f32 / 127. - 1.).collect();
            let mut reference = vec![];
            for row in input.chunks_exact(128) {
                reference.extend(dev.gated_down(gate, out, row)?);
            }
            let batch = dev.submit_batch(gate, out, &input, rows)?;
            assert_eq!(pollster::block_on(batch.complete())?, reference);
        }
        assert!(dev.submit_batch(gate, out, &x, 2).is_err());
        assert!(dev.submit_batch(gate, out, &x, 5).is_err());
        Ok(())
    }

    #[test]
    #[ignore = "requires a physical Vulkan adapter"]
    fn interleaved_kv_pages_reuse_only_released_rows() -> Result<()> {
        let mut dev = crate::open(0)?;
        dev.set_kv_budget(4 * 64 * 8);
        dev.set_kv_context(4);
        let output = dev.pin_quant(&identity(128, 128), 128, 8, false)?;
        let kv = dev.pin_quant(&identity(128, 64), 128, 8, false)?;
        let slots = [output, kv, kv];
        let step =
            |dev: &mut dyn infer_backend::Backend, cache: &mut Option<DeviceCache>, pos, value| {
                let mut input = [0.; 128];
                input[0] = value;
                dev.attention(
                    Attention {
                        slots: &slots,
                        output,
                        input: &input,
                        heads: 2,
                        kv: 1,
                        dim: 64,
                        pos,
                        capacity: 4,
                        base: 10000.,
                    },
                    cache,
                )?
                .context("no GPU result")
            };
        let (mut a, mut b, mut c) = (None, None, None);
        step(dev.as_mut(), &mut a, 0, 2.)?;
        step(dev.as_mut(), &mut b, 0, 8.)?;
        assert_eq!(step(dev.as_mut(), &mut a, 1, 0.)?[0], 1.);
        assert_eq!(dev.page_stats().live, 3);
        drop(a);
        assert_eq!(step(dev.as_mut(), &mut c, 0, 6.)?[0], 6.);
        assert_eq!(step(dev.as_mut(), &mut b, 1, 0.)?[0], 4.);
        assert_eq!(dev.page_stats().reused, 2);
        drop((b, c));
        assert_eq!(dev.page_stats().live, 0);
        Ok(())
    }

    #[test]
    #[ignore = "requires a physical Vulkan adapter"]
    fn batch_matches_individual_rows_at_different_positions() -> Result<()> {
        let mut dev = crate::open(0)?;
        dev.set_kv_budget(16 * 64 * 8);
        dev.set_kv_context(16);
        let output = dev.pin_quant(&identity(128, 128), 128, 8, false)?;
        let packed = [identity(128, 128), identity(128, 64), identity(128, 64)].concat();
        let slots = [dev.pin_quant(&packed, 128, 8, false)?];
        let mut caches: [Option<DeviceCache>; 4] = Default::default();
        let inputs: Vec<Vec<f32>> = (0..4)
            .map(|i| (0..128).map(|j| ((i * 128 + j) as f32).sin()).collect())
            .collect();
        let op = |i: usize, pos| Attention {
            slots: &slots,
            output,
            input: inputs[i].as_slice(),
            heads: 2,
            kv: 1,
            dim: 64,
            pos,
            capacity: 4,
            base: 10000.,
        };
        for (i, cache) in caches.iter_mut().enumerate() {
            for pos in 0..i {
                dev.attention(op(pos, pos), cache)?;
            }
        }
        let mut reference = Vec::new();
        for (i, cache) in caches.iter_mut().enumerate() {
            reference.extend(dev.attention(op(i, i), cache)?.unwrap());
        }
        let order = [3, 0, 2, 1];
        let ops: Vec<_> = order.iter().map(|&i| op(i, i)).collect();
        let [a, b, c, d] = &mut caches;
        let batch = dev.submit_attention_rows(&ops, &mut [d, a, c, b])?;
        drop(caches);
        let result = pollster::block_on(batch.complete())?;
        assert_eq!(result.len(), 512);
        for (i, row) in order.into_iter().zip(result.chunks_exact(128)) {
            assert_eq!(row, &reference[i * 128..(i + 1) * 128]);
        }
        assert_eq!(dev.page_stats().live, 0);
        Ok(())
    }
}
