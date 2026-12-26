//! Hardware-only Vulkan compute, with explicit host readback.
mod activation;
#[cfg(target_os = "android")]
mod android;
mod attention;
mod pages;
mod pool;
mod reduction;
mod ring;
use anyhow::{Context, Result};
use infer_backend::Pending;
use infer_backend::{Backend, DispatchStats, Projection};
use std::{cell::Cell, time::Instant};
use wgpu::BufferUsages as Usage;

enum Tail<'a> {
    Down(&'a wgpu::BindGroup, u32),
    Greedy(bool),
}
struct Vulkan {
    decoder: Option<activation::Decoder>,
    reduction: Option<reduction::Reduction>,
    completion: std::cell::OnceCell<pool::Completion>,
    kv_pool: pool::Pool,
    banks: pages::Banks,
    batch_params: wgpu::Buffer,
    greedy: wgpu::ComputePipeline,
    read_logits: wgpu::BindGroup,
    attention: attention::Pipelines,
    resident: Vec<wgpu::Buffer>,
    stats: Cell<Option<DispatchStats>>,
    timestamps: Option<(wgpu::QuerySet, wgpu::Buffer)>,
    name: String,
    device: wgpu::Device,
    queue: wgpu::Queue,
    pipeline: wgpu::ComputePipeline,
    packed: wgpu::ComputePipeline,
    x: wgpu::Buffer,
    w: wgpu::Buffer,
    y: wgpu::Buffer,
    shape: wgpu::Buffer,
    read: wgpu::Buffer,
    group: wgpu::BindGroup,
    downstream: Vec<Option<wgpu::BindGroup>>,
    weights: Vec<(usize, usize, u32, bool, wgpu::BindGroup)>,
}

pub fn open(index: usize) -> Result<Box<dyn Backend>> {
    anyhow::ensure!(
        wgpu::Instance::enabled_backend_features().contains(wgpu::Backends::VULKAN),
        "Vulkan unavailable in this build"
    );
    let instance = wgpu::Instance::new(&wgpu::InstanceDescriptor {
        backends: wgpu::Backends::VULKAN,
        ..Default::default()
    });
    let adapter = instance
        .enumerate_adapters(wgpu::Backends::VULKAN)
        .into_iter()
        .filter(|a| {
            matches!(
                a.get_info().device_type,
                wgpu::DeviceType::DiscreteGpu | wgpu::DeviceType::IntegratedGpu
            )
        })
        .nth(index)
        .context("no matching Vulkan GPU")?;
    let desc = wgpu::DeviceDescriptor {
        required_features: adapter.features()
            & (wgpu::Features::TIMESTAMP_QUERY | wgpu::Features::MAPPABLE_PRIMARY_BUFFERS),
        required_limits: wgpu::Limits::downlevel_defaults().using_alignment(adapter.limits()),
        ..Default::default()
    };
    let standard = || pollster::block_on(adapter.request_device(&desc, None));
    #[cfg(target_os = "android")]
    let (device, queue) = android::open(&adapter, &desc).or_else(|_| standard())?;
    #[cfg(not(target_os = "android"))]
    let (device, queue) = standard()?;
    device.push_error_scope(wgpu::ErrorFilter::Validation);
    let module = device.create_shader_module(wgpu::include_wgsl!("project.wgsl"));
    let pipeline = device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
        label: Some("Theta F32 projection"),
        layout: None,
        module: &module,
        entry_point: Some("project"),
        compilation_options: Default::default(),
        cache: None,
    });
    let module = device.create_shader_module(wgpu::include_wgsl!("packed.wgsl"));
    let packed = device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
        label: Some("Theta packed rows"),
        layout: None,
        module: &module,
        entry_point: Some("packed_rows"),
        compilation_options: Default::default(),
        cache: None,
    });
    let attention = attention::Pipelines::new(&device);
    let greedy = device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
        label: Some("Theta greedy projection"),
        layout: None,
        module: &device.create_shader_module(wgpu::include_wgsl!("argmax.wgsl")),
        entry_point: Some("greedy"),
        compilation_options: Default::default(),
        cache: None,
    });
    if let Some(e) = pollster::block_on(device.pop_error_scope()) {
        return Err(e.into());
    }
    // Reuse bounded buffers for every shape admitted by Projection.
    device.push_error_scope(wgpu::ErrorFilter::OutOfMemory);
    device.push_error_scope(wgpu::ErrorFilter::Validation);
    let allocate = |size, usage| {
        device.create_buffer(&wgpu::BufferDescriptor {
            label: None,
            size,
            usage,
            mapped_at_creation: false,
        })
    };
    let x = allocate(
        128 * 512 * 4,
        Usage::STORAGE | Usage::COPY_DST | Usage::COPY_SRC,
    );
    let w = allocate(512 * 512 * 4, Usage::STORAGE | Usage::COPY_DST);
    let y = allocate(128 * 512 * 4, Usage::STORAGE | Usage::COPY_SRC);
    let batch_params = allocate(4 * attention::PARAM_BYTES, Usage::STORAGE | Usage::COPY_DST);
    let shape = allocate(16, Usage::UNIFORM | Usage::COPY_DST);
    let timestamps = device
        .features()
        .contains(wgpu::Features::TIMESTAMP_QUERY)
        .then(|| {
            (
                device.create_query_set(&wgpu::QuerySetDescriptor {
                    label: None,
                    ty: wgpu::QueryType::Timestamp,
                    count: 2,
                }),
                allocate(16, Usage::QUERY_RESOLVE | Usage::COPY_SRC),
            )
        });
    let read = allocate(128 * 512 * 4 + 16, Usage::MAP_READ | Usage::COPY_DST);
    let entries: Vec<_> = [&x, &w, &y, &shape]
        .iter()
        .enumerate()
        .map(|(i, b)| wgpu::BindGroupEntry {
            binding: i as u32,
            resource: b.as_entire_binding(),
        })
        .collect();
    let group = device.create_bind_group(&wgpu::BindGroupDescriptor {
        label: None,
        layout: &pipeline.get_bind_group_layout(0),
        entries: &entries,
    });

    let read_logits = device.create_bind_group(&wgpu::BindGroupDescriptor {
        label: None,
        layout: &greedy.get_bind_group_layout(0),
        entries: &[&y, &x, &shape]
            .iter()
            .enumerate()
            .map(|(i, b)| wgpu::BindGroupEntry {
                binding: i as u32,
                resource: b.as_entire_binding(),
            })
            .collect::<Vec<_>>(),
    });
    let validation = pollster::block_on(device.pop_error_scope());
    let memory = pollster::block_on(device.pop_error_scope());
    if let Some(e) = validation.or(memory) {
        return Err(e.into());
    }
    Ok(Box::new(Vulkan {
        decoder: None,
        reduction: None,
        completion: Default::default(),
        banks: Default::default(),
        batch_params,
        kv_pool: pool::Pool::new(128 << 20),
        greedy,
        read_logits,
        attention,
        resident: Vec::new(),
        stats: Cell::new(None),
        timestamps,
        x,
        w,
        y,
        shape,
        read,
        group,
        downstream: Vec::new(),
        weights: Vec::new(),
        name: format!("vulkan:{index} {}", adapter.get_info().name),
        device,
        queue,
        pipeline,
        packed,
    }))
}

impl Backend for Vulkan {
    fn configure_tensor_chain(&mut self, format: &str) -> Result<bool> {
        self.prepare_tensor(format)
    }
    fn tensor_step(
        &mut self,
        step: infer_backend::TensorStep<'_>,
    ) -> Result<infer_backend::TensorOutput> {
        self.run_tensor(step)
    }
    fn configure_reduction(&mut self, width: usize) -> Result<bool> {
        self.reduction = reduction::Reduction::new(self, width)?;
        Ok(self.reduction.is_some())
    }
    fn reduction_input(&mut self) -> Result<Box<dyn infer_backend::DecoderInput>> {
        self.reduction
            .as_ref()
            .context("missing GPU reduction")?
            .input(self)
    }
    fn submit_reduction(
        &mut self,
        local: infer_backend::ReductionRow,
        remote: Box<dyn infer_backend::DecoderInput>,
        residual: &[f32],
        mirror: Option<&[f32]>,
    ) -> Result<infer_backend::DecoderOutput> {
        self.reduction
            .as_ref()
            .context("missing GPU reduction")?
            .submit(self, local, remote, residual, mirror)
    }
    fn configure_decoder(
        &mut self,
        layers: &[infer_backend::DecoderLayer<'_>],
        heads: usize,
        kv: usize,
        base: f32,
        eps: f32,
        head: Option<(usize, &[f32])>,
    ) -> Result<usize> {
        self.configure_chain(layers, heads, kv, base, eps, head)
    }
    fn decoder_wait(
        &self,
    ) -> Option<std::pin::Pin<Box<dyn std::future::Future<Output = ()> + Send>>> {
        self.decoder.as_ref()?.ring.wait_for_space()
    }
    fn decoder_input(
        &mut self,
        rows: usize,
    ) -> Result<Option<Box<dyn infer_backend::DecoderInput>>> {
        self.acquire_input(rows)
    }
    fn submit_mapped(
        &mut self,
        rows: Vec<infer_backend::DecoderRow<'_>>,
        predict: bool,
        input: Box<dyn infer_backend::DecoderInput>,
    ) -> Result<infer_backend::DecoderOutput> {
        let input: Box<dyn std::any::Any + Send> = input;
        let slot = input
            .downcast::<ring::Slot>()
            .map_err(|_| anyhow::anyhow!("foreign activation slot"))?;
        self.run_chain(rows, predict, Some(*slot))
    }
    fn submit_decoder(
        &mut self,
        rows: Vec<infer_backend::DecoderRow<'_>>,
        predict: bool,
    ) -> Result<infer_backend::DecoderOutput> {
        self.run_chain(rows, predict, None)
    }
    fn attention(
        &mut self,
        op: infer_backend::Attention<'_>,
        cache: &mut Option<infer_backend::DeviceCache>,
    ) -> Result<Option<Vec<f32>>> {
        self.run_attention(op, cache, false)?
            .map(Pending::immediate)
            .transpose()
    }
    fn trim_idle(&mut self) {
        self.kv_pool.trim();
        if let Some(worker) = self.completion.get() {
            worker.trim();
        }
    }
    fn set_kv_context(&mut self, context: usize) {
        self.banks.context = context;
    }
    fn page_stats(&self) -> infer_backend::PageStats {
        self.banks.stats()
    }
    fn set_kv_budget(&mut self, bytes: usize) {
        self.kv_pool = pool::Pool::new(bytes as u64);
    }
    fn submit_attention(
        &mut self,
        op: infer_backend::Attention<'_>,
        cache: &mut Option<infer_backend::DeviceCache>,
    ) -> Result<Option<Pending>> {
        self.run_attention(op, cache, true)
    }
    fn greedy(&mut self, slot: usize, x: &[f32]) -> Result<Option<usize>> {
        Ok(self.best_row(slot, x, false)?.map(|(row, _)| row))
    }
    fn greedy_score(&mut self, slot: usize, x: &[f32]) -> Result<Option<(usize, f32)>> {
        self.best_row(slot, x, true)
    }
    fn trace_dispatch(&mut self, enabled: bool) {
        self.stats.set(enabled.then(DispatchStats::default));
    }
    fn take_dispatch(&mut self) -> Option<DispatchStats> {
        self.stats
            .replace(self.stats.get().map(|_| DispatchStats::default()))
    }
    fn pin_rows(&mut self, w: &[f32], k: usize) -> Result<usize> {
        let n = infer_backend::stripe(w, k)?;
        self.store(bytemuck::cast_slice(w), k, n, 0, false)
    }
    fn pin_quant(&mut self, b: &[u8], k: usize, kind: u32, gated: bool) -> Result<usize> {
        let n = infer_backend::quant_rows(b.len(), k, kind, gated)?;
        self.store(b, k, n, kind, gated)
    }
    fn attention_limit(&self, qkv: &[usize], out: usize, width: usize, dim: usize) -> usize {
        let Some(&(local, output, out_kind, false, _)) = self.weights.get(out) else {
            return 1;
        };
        if out_kind == 0
            || !matches!(dim, 64 | 128)
            || !(1..=65536).contains(&width)
            || !(1..=2048).contains(&self.banks.context)
            || self.banks.context * width * 8
                > self.device.limits().max_storage_buffer_binding_size as usize
        {
            return 1;
        }
        let stride = local + 2 * width;
        let valid = |slot: usize, rows: usize| {
            matches!(self.weights.get(slot), Some(&(k, n, kind, false, _))
                if k == output && n == rows && kind != 0)
        };
        let supported = match qkv {
            [all] => valid(*all, stride),
            [q, k, v] => valid(*q, local) && valid(*k, width) && valid(*v, width),
            _ => false,
        };
        if !supported {
            return 1;
        }
        (65536 / output.max(stride)).min(4)
    }
    fn submit_attention_rows(
        &mut self,
        ops: &[infer_backend::Attention<'_>],
        caches: &mut [&mut Option<infer_backend::DeviceCache>],
    ) -> Result<Pending> {
        self.run_rows(ops, caches, true)?
            .context("unsupported attention batch")
    }
    fn batch_limit(&self, gate: usize, down: usize) -> usize {
        let Some((k, n, _, true, _)) = self.weights.get(gate) else {
            return 1;
        };
        if !matches!(self.downstream.get(down), Some(Some(_))) {
            return 1;
        }
        (65536 / k.max(n)).min(4)
    }
    fn submit_batch(
        &mut self,
        gate: usize,
        down: usize,
        x: &[f32],
        rows: usize,
    ) -> Result<Pending> {
        anyhow::ensure!(
            (2..=self.batch_limit(gate, down)).contains(&rows),
            "unsupported Vulkan batch"
        );
        self.gated(gate, down, x, true, rows)
    }
    fn gated_down(&mut self, gate: usize, down: usize, x: &[f32]) -> Result<Vec<f32>> {
        self.gated(gate, down, x, false, 1)?.immediate()
    }
    fn submit_gated_down(&mut self, gate: usize, down: usize, x: &[f32]) -> Result<Pending> {
        self.gated(gate, down, x, true, 1)
    }
    fn matvec(&mut self, slot: usize, x: &[f32]) -> Result<Vec<f32>> {
        let (k, n, kind, gated, group) = self.weights.get(slot).context("bad Vulkan handle")?;
        anyhow::ensure!(
            x.len() == *k && x.iter().all(|v| v.is_finite()),
            "invalid input"
        );
        self.dispatch(
            x,
            group,
            [
                *n as u32,
                if *kind == 0 {
                    *n as u32
                } else {
                    u32::from(*gated)
                },
                *k as u32,
                *kind,
            ],
        )
    }
    fn name(&self) -> &str {
        &self.name
    }
    fn multiply(&mut self, p: Projection<'_>) -> Result<Vec<f32>> {
        let (m, n, k) = p.shape();
        let (x, w) = p.inputs();
        self.compute(x, w, [(m * n) as u32, n as u32, k as u32, 0])
    }
    fn kernel(&mut self, op: infer_backend::Kernel<'_>) -> Result<Option<Vec<f32>>> {
        let (x, w, args) = op.buffers();
        self.compute(x, w, args).map(Some)
    }
}
impl Vulkan {
    fn compute(&self, x: &[f32], w: &[f32], args: [u32; 4]) -> Result<Vec<f32>> {
        self.device.push_error_scope(wgpu::ErrorFilter::OutOfMemory);
        self.device.push_error_scope(wgpu::ErrorFilter::Validation);
        self.queue.write_buffer(&self.w, 0, bytemuck::cast_slice(w));
        let result = self.dispatch(x, &self.group, args);
        let validation = pollster::block_on(self.device.pop_error_scope());
        let memory = pollster::block_on(self.device.pop_error_scope());
        if let Some(e) = validation.or(memory) {
            return Err(e.into());
        }
        result
    }
}
impl Vulkan {
    fn dispatch(&self, x: &[f32], group: &wgpu::BindGroup, args: [u32; 4]) -> Result<Vec<f32>> {
        self.execute(x, group, args, None, false)?.immediate()
    }
    fn completion(&self) -> Result<&pool::Completion> {
        if self.completion.get().is_none() {
            let _ = self
                .completion
                .set(pool::Completion::new(self.device.clone())?);
        }
        Ok(self.completion.get().unwrap())
    }
    fn best_row(&self, slot: usize, x: &[f32], score: bool) -> Result<Option<(usize, f32)>> {
        let (k, n, kind, gated, group) =
            self.weights.get(slot).context("invalid vocabulary slot")?;
        if *kind == 0 {
            return Ok(None);
        }
        anyhow::ensure!(
            !gated && *k == x.len() && x.iter().all(|v| v.is_finite()),
            "invalid greedy input"
        );
        let result = self
            .execute(
                x,
                group,
                [*n as u32, 0, *k as u32, *kind],
                Some(Tail::Greedy(score)),
                false,
            )?
            .immediate()?;
        let id = result[0];
        anyhow::ensure!(
            id >= 0. && id < *n as f32 && id.fract() == 0.,
            "invalid greedy result"
        );
        let value = result.get(1).copied().unwrap_or_default();
        anyhow::ensure!(value.is_finite(), "invalid greedy score");
        Ok(Some((id as usize, value)))
    }
    fn gated(
        &mut self,
        gate: usize,
        down: usize,
        x: &[f32],
        defer: bool,
        rows: usize,
    ) -> Result<Pending> {
        let (k, n, kind, gated, group) = self.weights.get(gate).context("bad gate")?;
        let (width, out, _, other, _) = self.weights.get(down).context("bad down")?;
        anyhow::ensure!(
            *gated
                && !other
                && k == out
                && n == width
                && *k * rows == x.len()
                && x.iter().all(|v| v.is_finite()),
            "invalid Vulkan FFN"
        );
        if let Some(next) = &self.downstream[down] {
            self.execute(
                x,
                group,
                [*n as u32, 1, *k as u32, *kind],
                Some(Tail::Down(next, rows as u32)),
                defer,
            )
        } else {
            let h = self.matvec(gate, x)?;
            self.matvec(down, &h).map(Pending::Ready)
        }
    }
    fn execute(
        &self,
        x: &[f32],
        group: &wgpu::BindGroup,
        args: [u32; 4],
        next: Option<Tail<'_>>,
        defer: bool,
    ) -> Result<Pending> {
        let batch = if let Some(Tail::Down(_, rows)) = next {
            rows
        } else {
            1
        };
        let size = u64::from(match next {
            Some(Tail::Down(_, rows)) => args[2] * rows,
            Some(Tail::Greedy(score)) => {
                if score {
                    2
                } else {
                    1
                }
            }
            None => args[0],
        }) * 4;
        let d = &self.device;
        self.queue.write_buffer(&self.x, 0, bytemuck::cast_slice(x));

        self.queue
            .write_buffer(&self.shape, 0, bytemuck::cast_slice(&args));
        let timing = self.stats.get().and(self.timestamps.as_ref());
        let pass_desc = |first: bool, last: bool| wgpu::ComputePassDescriptor {
            label: None,
            timestamp_writes: timing.map(|(query_set, _)| wgpu::ComputePassTimestampWrites {
                query_set,
                beginning_of_pass_write_index: first.then_some(0),
                end_of_pass_write_index: last.then_some(1),
            }),
        };
        let mut encoder = d.create_command_encoder(&Default::default());
        {
            let mut pass = encoder.begin_compute_pass(&pass_desc(true, next.is_none()));
            pass.set_pipeline(if args[3] >= 6 {
                &self.packed
            } else {
                &self.pipeline
            });
            pass.set_bind_group(0, group, &[]);
            pass.dispatch_workgroups(
                if args[3] >= 6 {
                    args[0]
                } else {
                    infer_backend::threads(args[0], args[3]).div_ceil(64)
                },
                batch,
                1,
            );
        }
        if let Some(Tail::Greedy(_)) = next {
            let mut pass = encoder.begin_compute_pass(&pass_desc(false, true));
            pass.set_pipeline(&self.greedy);
            pass.set_bind_group(0, &self.read_logits, &[]);
            pass.dispatch_workgroups(1, 1, 1);
        }
        if let Some(Tail::Down(down, _)) = next {
            let mut pass = encoder.begin_compute_pass(&pass_desc(false, true));
            pass.set_pipeline(&self.packed);
            pass.set_bind_group(0, down, &[]);
            pass.dispatch_workgroups(args[2], batch, 1);
        }
        if defer && self.stats.get().is_none() {
            return self
                .completion()?
                .submit(self, encoder, &self.x, size, vec![]);
        }
        self.finish(
            encoder,
            if next.is_some() { &self.x } else { &self.y },
            size,
            std::mem::size_of_val(x) as u64 + 16,
        )
        .map(Pending::Ready)
    }
    fn finish(
        &self,
        mut encoder: wgpu::CommandEncoder,
        output: &wgpu::Buffer,
        size: u64,
        writes: u64,
    ) -> Result<Vec<f32>> {
        let d = &self.device;
        let timing = self.stats.get().and(self.timestamps.as_ref());
        encoder.copy_buffer_to_buffer(output, 0, &self.read, 0, size);
        if let Some((query, buf)) = timing {
            encoder.resolve_query_set(query, 0..2, buf, 0);
            encoder.copy_buffer_to_buffer(buf, 0, &self.read, size, 16);
        }
        let commands = encoder.finish();
        let submit = self.stats.get().map(|_| Instant::now());
        self.queue.submit([commands]);
        let wait = submit.map(|_| Instant::now());
        let slice = self
            .read
            .slice(..size + if timing.is_some() { 16 } else { 0 });
        let (tx, rx) = std::sync::mpsc::channel();
        slice.map_async(wgpu::MapMode::Read, move |r| {
            let _ = tx.send(r);
        });
        d.poll(wgpu::Maintain::Wait);
        rx.recv()??;
        let mapped = slice.get_mapped_range();
        if let (Some(mut stats), Some(start), Some(wait)) = (self.stats.get(), submit, wait) {
            stats.submit_ns += wait.duration_since(start).as_nanos() as u64;
            stats.wait_ns += wait.elapsed().as_nanos() as u64;
            stats.submits += 1;
            stats.writes += writes;
            stats.readback += size;
            if timing.is_some() {
                let ticks = &mapped[size as usize..];
                let a = u64::from_le_bytes(ticks[..8].try_into().unwrap());
                let b = u64::from_le_bytes(ticks[8..].try_into().unwrap());
                if let Some(delta) = b.checked_sub(a) {
                    let ns = delta as f64 * f64::from(self.queue.get_timestamp_period());
                    *stats.kernel_ns.get_or_insert(0) += ns as u64;
                }
            }
            self.stats.set(Some(stats));
        }
        let result = bytemuck::cast_slice(&mapped[..size as usize]).to_vec();
        drop(mapped);
        self.read.unmap();
        Ok(result)
    }
}
impl Vulkan {
    fn store(&mut self, data: &[u8], k: usize, n: usize, kind: u32, gated: bool) -> Result<usize> {
        use wgpu::util::DeviceExt;
        let d = &self.device;
        d.push_error_scope(wgpu::ErrorFilter::OutOfMemory);
        d.push_error_scope(wgpu::ErrorFilter::Validation);
        let buffer = d.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("Theta matrix"),
            contents: data,
            usage: Usage::STORAGE,
        });
        let entries: Vec<_> = [&self.x, &buffer, &self.y, &self.shape]
            .iter()
            .enumerate()
            .map(|(i, b)| wgpu::BindGroupEntry {
                binding: i as u32,
                resource: b.as_entire_binding(),
            })
            .collect();
        let group = d.create_bind_group(&wgpu::BindGroupDescriptor {
            label: None,
            layout: &if kind == 0 {
                &self.pipeline
            } else {
                &self.packed
            }
            .get_bind_group_layout(0),
            entries: &entries,
        });
        let reverse = if kind != 0 && !gated {
            let shape = d.create_buffer_init(&wgpu::util::BufferInitDescriptor {
                label: Some("Theta down shape"),
                contents: bytemuck::cast_slice(&[n as u32, 0, k as u32, kind]),
                usage: Usage::UNIFORM,
            });
            let entries: Vec<_> = [&self.y, &buffer, &self.x, &shape]
                .iter()
                .enumerate()
                .map(|(i, b)| wgpu::BindGroupEntry {
                    binding: i as u32,
                    resource: b.as_entire_binding(),
                })
                .collect();
            Some(d.create_bind_group(&wgpu::BindGroupDescriptor {
                label: None,
                layout: &self.packed.get_bind_group_layout(0),
                entries: &entries,
            }))
        } else {
            None
        };
        let err = pollster::block_on(d.pop_error_scope());
        let oom = pollster::block_on(d.pop_error_scope());
        if let Some(e) = err.or(oom) {
            return Err(e.into());
        }
        self.resident.push(buffer);
        self.downstream.push(reverse);
        self.weights.push((k, n, kind, gated, group));
        Ok(self.weights.len() - 1)
    }
}
