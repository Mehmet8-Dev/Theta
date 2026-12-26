//! Cache lifetime is owned by one decoder sequence. A rejected draft is
//! overwritten at the restored cursor and cannot contribute to earlier rows.
use super::Vulkan;
use anyhow::{Context, Result, ensure};
use infer_backend::{Attention, DeviceCache};
use wgpu::{BufferUsages as Usage, util::DeviceExt};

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
    projections: Vec<(wgpu::BindGroup, u32)>,
    rotate: wgpu::BindGroup,
    attend: wgpu::BindGroup,
    kv: Arc<super::pool::Lease>,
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
        let kv = Arc::new(self.kv_pool.acquire(d, bytes, Usage::STORAGE)?);
        d.push_error_scope(wgpu::ErrorFilter::OutOfMemory);
        d.push_error_scope(wgpu::ErrorFilter::Validation);
        let params = d.create_buffer(&wgpu::BufferDescriptor {
            label: Some("Theta attention dimensions"),
            size: 32,
            usage: Usage::UNIFORM | Usage::COPY_DST,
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
        for &slot in op.slots {
            let (k, n, kind, _, _) = self.weights[slot];
            let args = [n as u32, offset << 1, k as u32, kind];
            let shape = d.create_buffer_init(&wgpu::util::BufferInitDescriptor {
                label: Some("Theta QKV shape"),
                contents: bytemuck::cast_slice(&args),
                usage: Usage::UNIFORM,
            });
            projections.push((
                group(
                    &self.packed,
                    [&self.x, &self.resident[slot], &self.y, &shape],
                ),
                n as u32,
            ));
            offset += n as u32;
        }
        let bindings = [&self.x, &self.y, &kv.buffer, &params];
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
            params,
            projections,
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
        if !matches!(op.dim, 64 | 128) || op.capacity > 2048 {
            ensure!(cache.is_none(), "changed live KV geometry");
            return Ok(None);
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
        let len = op.input.len();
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
                _ => return Ok(None),
            };
            ensure!(op.pos == 0, "missing KV history");
            if n + 2 * width > 65536
                || op.capacity * width * 8
                    > self.device.limits().max_storage_buffer_binding_size as usize
            {
                return Ok(None);
            }
            for (&slot, rows) in op.slots.iter().zip(sizes) {
                let (k, m, kind, gated, _) = self.weights.get(slot).context("invalid QKV slot")?;
                if *kind == 0 {
                    return Ok(None);
                }
                ensure!(*k == len && *m == rows && !gated, "invalid QKV shape");
            }
            let (k, m, kind, gated, _) =
                self.weights.get(op.output).context("invalid output slot")?;
            if *kind == 0 {
                return Ok(None);
            }
            ensure!(*k == n && *m == len && !gated, "invalid output shape");
            *cache = Some(Box::new(self.attention_state(&op, geometry)?));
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
                && self.weights[op.output].1 == len,
            "stale attention state"
        );
        let out = self.downstream[op.output]
            .as_ref()
            .context("missing output binding")?;
        self.queue
            .write_buffer(&self.x, 0, bytemuck::cast_slice(op.input));
        let params = [
            op.heads as u32,
            op.kv as u32,
            op.dim as u32,
            op.pos as u32,
            op.base.to_bits(),
            op.capacity as u32,
            0,
            0,
        ];
        self.queue
            .write_buffer(&state.params, 0, bytemuck::cast_slice(&params));
        let mut encoder = self.device.create_command_encoder(&Default::default());
        let mut dispatch = |pipe: &wgpu::ComputePipeline,
                            group: &wgpu::BindGroup,
                            count: u32,
                            start: bool,
                            end: bool| {
            let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
                label: None,
                timestamp_writes: self
                    .stats
                    .get()
                    .and(self.timestamps.as_ref())
                    .filter(|_| start || end)
                    .map(|(query_set, _)| wgpu::ComputePassTimestampWrites {
                        query_set,
                        beginning_of_pass_write_index: start.then_some(0),
                        end_of_pass_write_index: end.then_some(1),
                    }),
            });
            pass.set_pipeline(pipe);
            pass.set_bind_group(0, group, &[]);
            pass.dispatch_workgroups(count, 1, 1);
        };
        for (i, (group, count)) in state.projections.iter().enumerate() {
            dispatch(&self.packed, group, *count, i == 0, false);
        }
        dispatch(
            &self.attention.rotate,
            &state.rotate,
            (n + width).div_ceil(128) as u32,
            false,
            false,
        );
        dispatch(
            &self.attention.attend,
            &state.attend,
            op.heads as u32,
            false,
            false,
        );
        dispatch(&self.packed, out, len as u32, false, true);
        let result = if defer && self.stats.get().is_none() {
            self.completion()?.submit(
                self,
                encoder,
                &self.x,
                (len * 4) as u64,
                Some(state.kv.clone()),
            )?
        } else {
            let result = self.finish(encoder, &self.x, (len * 4) as u64, (len * 4 + 32) as u64)?;
            ensure!(
                result.iter().all(|x| x.is_finite()),
                "nonfinite GPU attention"
            );
            Pending::Ready(result)
        };
        state.written = op.pos + 1;
        Ok(Some(result))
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
        let first = submit(dev.as_mut(), &mut a, 1.)?;
        let second = submit(dev.as_mut(), &mut b, 3.)?;
        assert!(matches!(second, Pending::Async(_)));
        assert!(submit(dev.as_mut(), &mut None, 7.).is_err());
        assert_eq!(pollster::block_on(second.complete())?[0], 3.);
        assert_eq!(pollster::block_on(first.complete())?[0], 1.);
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
        assert!(matches!(projection, Pending::Async(_)));
        assert_eq!(pollster::block_on(projection.complete())?, expected);
        Ok(())
    }
}
