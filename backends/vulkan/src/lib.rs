//! Hardware-only WGSL compute over Vulkan or native Metal.
mod activation;
#[cfg(target_os = "android")]
mod android;
mod attention;
#[cfg(all(target_os = "macos", target_arch = "aarch64"))]
mod metal_memory;
mod pages;
mod pool;
mod profile;
mod reduction;
mod ring;
mod sequence;
mod stripes;
use anyhow::{Context, Result};
use infer_backend::Pending;
use infer_backend::{Backend, DispatchStats, Projection};
use std::{cell::Cell, time::Instant};
use wgpu::BufferUsages as Usage;

enum Tail<'a> {
    Down(&'a wgpu::BindGroup, u32, usize),
    Greedy(bool),
    GreedyPair,
}
struct Vulkan {
    book: std::cell::RefCell<Option<profile::Book>>,
    driver: String,
    decoder: Option<activation::Decoder>,
    shared_rdma: bool,
    reduction: Option<reduction::Reduction>,
    sequence: Option<sequence::Codec>,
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
    dense_gate: wgpu::ComputePipeline,
    packed: wgpu::ComputePipeline,
    pairs: wgpu::ComputePipeline,
    q4: wgpu::ComputePipeline,
    q6: wgpu::ComputePipeline,
    x: wgpu::Buffer,
    w: wgpu::Buffer,
    y: wgpu::Buffer,
    shape: wgpu::Buffer,
    read: wgpu::Buffer,
    group: wgpu::BindGroup,
    output_shapes: Vec<Option<wgpu::Buffer>>,
    downstream: Vec<Option<wgpu::BindGroup>>,
    striped: Vec<stripes::Matrix>,
    weights: Vec<(usize, usize, u32, bool, wgpu::BindGroup)>,
}

pub fn open(index: usize) -> Result<Box<dyn Backend>> {
    open_compute(index, wgpu::Backends::VULKAN, "vulkan")
}

/// Use wgpu's native Metal HAL on Apple Silicon, with the same resident
/// kernels, pages, buffer roles and completion protocol as the Vulkan path.
pub fn open_metal(index: usize) -> Result<Box<dyn Backend>> {
    anyhow::ensure!(
        cfg!(all(target_os = "macos", target_arch = "aarch64")),
        "Metal requires macOS on Apple Silicon"
    );
    open_compute(index, wgpu::Backends::METAL, "metal")
}

fn open_compute(index: usize, backend: wgpu::Backends, kind: &str) -> Result<Box<dyn Backend>> {
    anyhow::ensure!(
        wgpu::Instance::enabled_backend_features().contains(backend),
        "{kind} unavailable in this build"
    );
    let instance = wgpu::Instance::new(&wgpu::InstanceDescriptor {
        backends: backend,
        ..Default::default()
    });
    let adapter = instance
        .enumerate_adapters(backend)
        .into_iter()
        .filter(|a| {
            matches!(
                a.get_info().device_type,
                wgpu::DeviceType::DiscreteGpu | wgpu::DeviceType::IntegratedGpu
            )
        })
        .nth(index)
        .with_context(|| format!("no matching {kind} GPU"))?;
    let limits = adapter.limits();
    let mut required_limits = wgpu::Limits::downlevel_defaults().using_alignment(limits.clone());
    // The sequence codec binds four projection rows plus RX and residual.
    required_limits.max_storage_buffers_per_shader_stage =
        required_limits.max_storage_buffers_per_shader_stage.max(
            limits
                .max_storage_buffers_per_shader_stage
                .min(sequence::STORAGE_BINDINGS),
        );
    if backend == wgpu::Backends::METAL {
        // Apple Silicon shares memory with the CPU. Use the device's binding
        // limits while the stage applies its separate resident memory budget.
        required_limits.max_buffer_size = limits.max_buffer_size;
        required_limits.max_storage_buffer_binding_size = limits.max_storage_buffer_binding_size;
    }
    let desc = wgpu::DeviceDescriptor {
        required_features: adapter.features()
            & (wgpu::Features::TIMESTAMP_QUERY
                | wgpu::Features::TIMESTAMP_QUERY_INSIDE_ENCODERS
                | wgpu::Features::TIMESTAMP_QUERY_INSIDE_PASSES
                | wgpu::Features::MAPPABLE_PRIMARY_BUFFERS),
        required_limits,
        ..Default::default()
    };
    let standard = || pollster::block_on(adapter.request_device(&desc, None));
    #[cfg(target_os = "android")]
    let (device, queue) = android::open(&adapter, &desc).or_else(|_| standard())?;
    #[cfg(not(target_os = "android"))]
    let (device, queue) = standard()?;
    device.push_error_scope(wgpu::ErrorFilter::Validation);
    let module = device.create_shader_module(wgpu::ShaderModuleDescriptor {
        label: Some("Theta packed"),
        source: wgpu::ShaderSource::Wgsl(
            concat!(
                include_str!("packed.wgsl"),
                "\nfn activation_at(i:u32) -> f32 { return x[i]; }\n",
                include_str!("dense_gate.wgsl"),
                "\nfn publish(i:u32,v:f32) { y[i]=v; }"
            )
            .into(),
        ),
    });
    // Both kernels consume exactly the same resident weight bindings.
    // A separate entry keeps single-row register use and dispatch unchanged.
    let bindings = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
        label: Some("matrix projection bindings"),
        entries: &std::array::from_fn::<_, 4, _>(|i| wgpu::BindGroupLayoutEntry {
            binding: i as u32,
            visibility: wgpu::ShaderStages::COMPUTE,
            ty: wgpu::BindingType::Buffer {
                ty: if i == 3 {
                    wgpu::BufferBindingType::Uniform
                } else {
                    wgpu::BufferBindingType::Storage { read_only: i != 2 }
                },
                has_dynamic_offset: false,
                min_binding_size: None,
            },
            count: None,
        }),
    });
    let layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
        label: None,
        bind_group_layouts: &[&bindings],
        push_constant_ranges: &[],
    });
    let projection = |entry| {
        device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
            label: Some(entry),
            layout: Some(&layout),
            module: &module,
            entry_point: Some(entry),
            compilation_options: Default::default(),
            cache: None,
        })
    };
    let packed = projection("packed_rows");
    let pairs = projection("packed_pairs");
    let q4 = projection("packed_q4");
    let q6 = projection("packed_q6");
    let dense_gate = device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
        label: Some("Theta dense SwiGLU"),
        layout: None,
        module: &module,
        entry_point: Some("dense_gate"),
        compilation_options: Default::default(),
        cache: None,
    });
    let pipeline = device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
        label: Some("Theta F32 projection"),
        layout: Some(&layout),
        module: &device.create_shader_module(wgpu::include_wgsl!("project.wgsl")),
        entry_point: Some("project"),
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
        dense_gate,
        decoder: None,
        shared_rdma: false,
        reduction: None,
        sequence: None,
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
        output_shapes: Vec::new(),
        downstream: Vec::new(),
        striped: Vec::new(),
        weights: Vec::new(),
        book: Default::default(),
        driver: format!(
            "{} {}",
            adapter.get_info().driver,
            adapter.get_info().driver_info
        ),
        name: format!("{kind}:{index} {}", adapter.get_info().name),
        device,
        queue,
        pipeline,
        packed,
        pairs,
        q4,
        q6,
    }))
}

impl Backend for Vulkan {
    fn tensor_wait(&self) -> Option<std::pin::Pin<Box<dyn Future<Output = ()> + Send>>> {
        self.decoder.as_ref()?.tensor.as_ref()?.tx.wait_for_space()
    }
    fn configure_tensor_chain(&mut self, format: &str) -> Result<bool> {
        self.prepare_tensor(format)
    }
    fn tensor_step(
        &mut self,
        step: infer_backend::TensorStep<'_>,
    ) -> Result<infer_backend::TensorOutput> {
        self.run_tensor(step)
    }
    fn require_shared_decoder(&mut self) -> Result<()> {
        anyhow::ensure!(
            self.name.starts_with("metal:") && self.decoder.is_none(),
            "direct Thunderbolt requires Metal with uninitialized decoder buffers"
        );
        self.shared_rdma = true;
        Ok(())
    }
    fn configure_reduction(&mut self, width: usize) -> Result<bool> {
        self.reduction = reduction::Reduction::new(self, width)?;
        Ok(self.reduction.is_some())
    }
    fn configure_sequence_int8(&mut self, width: usize) -> Result<bool> {
        self.sequence = sequence::Codec::new(self, width)?;
        Ok(self.sequence.is_some())
    }
    fn sequence_int8_pack(
        &mut self,
        rows: Vec<infer_backend::ReductionRow>,
        owned: std::ops::Range<usize>,
        residual: infer_backend::SequenceResidual<'_>,
    ) -> Result<(
        Box<dyn infer_backend::DecoderInput>,
        infer_backend::SequencePack,
    )> {
        self.sequence
            .as_ref()
            .context("missing sequence codec")?
            .pack(self, rows, owned, residual)
    }
    fn sequence_int8_merge(
        &mut self,
        state: infer_backend::SequenceState,
        remote: Box<dyn infer_backend::DecoderInput>,
        tag: u8,
    ) -> Result<infer_backend::SequenceMerge> {
        self.sequence
            .as_ref()
            .context("missing sequence codec")?
            .merge(self, state, remote, tag)
    }
    fn sequence_export(
        &mut self,
        residual: infer_backend::SequenceState,
    ) -> Result<infer_backend::MappedProjection> {
        self.sequence
            .as_ref()
            .context("missing sequence codec")?
            .export(self, residual)
    }
    fn sequence_normalize(
        &mut self,
        host: &[f32],
        resident: &mut Option<infer_backend::SequenceState>,
        scale: &[f32],
        eps: f32,
        incoming: usize,
    ) -> Result<(
        Box<dyn infer_backend::DecoderInput>,
        infer_backend::MappedProjection,
    )> {
        self.sequence
            .as_ref()
            .context("missing sequence codec")?
            .normalize(self, host, resident, scale, eps, incoming)
    }
    fn sequence_receive_slot(
        &mut self,
        incoming: usize,
    ) -> Result<Box<dyn infer_backend::DecoderInput>> {
        self.sequence
            .as_ref()
            .context("missing sequence codec")?
            .receive_slot(self, incoming)
    }
    fn sequence_gathered(
        &mut self,
        local: Box<dyn infer_backend::DecoderRead>,
        remote: Box<dyn infer_backend::DecoderInput>,
        local_first: bool,
    ) -> Result<infer_backend::SequenceState> {
        let gathered = self
            .sequence
            .as_ref()
            .context("missing sequence codec")?
            .gathered(local, remote, local_first)?;
        Ok(Box::new(gathered))
    }
    fn sequence_attention(
        &mut self,
        op: infer_backend::Attention<'_>,
        cache: &mut Option<infer_backend::DeviceCache>,
        input: &infer_backend::SequenceState,
        row: usize,
    ) -> Result<Pending> {
        let gathered = input
            .downcast_ref::<sequence::Gathered>()
            .context("foreign sequence input")?;
        self.run_rows_from(&[op], &mut [cache], true, Some((gathered, row)))?
            .context("unsupported resident sequence attention")
    }
    fn sequence_ffn(
        &mut self,
        gate: usize,
        down: usize,
        input: &infer_backend::SequenceState,
    ) -> Result<Pending> {
        let gathered = input
            .downcast_ref::<sequence::Gathered>()
            .context("foreign sequence input")?;
        let rows = gathered.rows();
        anyhow::ensure!(
            (2..=self.batch_limit(gate, down)).contains(&rows),
            "invalid resident FFN row count"
        );
        let (k, n, kind, gated, _) = &self.weights[gate];
        let (width, out, _, other, _) = &self.weights[down];
        anyhow::ensure!(
            *gated && !other && k == out && n == width && *k == gathered.width,
            "invalid resident sequence FFN shape"
        );
        let next = self.downstream[down]
            .as_ref()
            .context("missing resident FFN output")?;
        let args = [*n as u32, 1, *k as u32, *kind];
        let (pipeline, group, groups) = self
            .sequence
            .as_ref()
            .context("missing sequence codec")?
            .ffn_input(self, gathered, gate, args);
        self.execute_rows(
            &[],
            &group,
            args,
            Some(Tail::Down(next, rows as u32, down)),
            true,
            Some((pipeline, groups)),
        )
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
        residual: infer_backend::Residual<'_>,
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
    fn greedy_pair(&mut self, slot: usize, x: &[f32]) -> Result<Option<[u32; 2]>> {
        let (k, n, kind, gated, group) =
            self.weights.get(slot).context("invalid vocabulary slot")?;
        if *n > 32768 || *k > 32768 {
            return Ok(None);
        }
        anyhow::ensure!(
            !gated && 2 * k == x.len() && x.iter().all(|v| v.is_finite()),
            "invalid paired head input"
        );
        let result = self
            .execute(
                x,
                group,
                [*n as u32, 0, *k as u32, *kind],
                Some(Tail::GreedyPair),
                false,
            )?
            .immediate()?;
        let ids = [result[0], result[2]];
        anyhow::ensure!(
            ids.iter()
                .all(|&id| id >= 0. && id < *n as f32 && id.fract() == 0.),
            "invalid paired token"
        );
        Ok(Some(ids.map(|id| id as u32)))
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
        let n = infer_backend::stripe_with_row_limit(w, k, self.dense_stripe_rows(k))?;
        self.store(bytemuck::cast_slice(w), k, n, 0, false)
    }
    fn dense_stripe_rows(&self, columns: usize) -> usize {
        if !self.name.starts_with("metal:") {
            return infer_backend::dense_stripe_rows(columns);
        }
        let limits = self.device.limits();
        let bytes = limits
            .max_buffer_size
            .min(limits.max_storage_buffer_binding_size.into());
        (bytes as usize / 4)
            .checked_div(columns)
            .unwrap_or(0)
            .min(65535)
    }
    fn pin_quant(&mut self, b: &[u8], k: usize, kind: u32, gated: bool) -> Result<usize> {
        let n = infer_backend::quant_rows(b.len(), k, kind, gated)?;
        // Move half scales to the end once. Every 208-byte Q6_K payload
        // now starts on a word boundary with no increase in resident size.
        if kind == 14 {
            let mut aligned = vec![0u8; b.len()];
            let (blocks, scales) = aligned.split_at_mut(b.len() / 210 * 208);
            for (i, block) in b.chunks_exact(210).enumerate() {
                blocks[208 * i..208 * (i + 1)].copy_from_slice(&block[..208]);
                scales[2 * i..2 * i + 2].copy_from_slice(&block[208..]);
            }
            return self.store(&aligned, k, n, kind, gated);
        }
        self.store(b, k, n, kind, gated)
    }
    fn attention_matrix(&mut self, slots: &[usize]) -> Result<Option<usize>> {
        Ok(self.register_stripes(slots))
    }
    fn attention_limit(&self, qkv: &[usize], out: usize, width: usize, dim: usize) -> usize {
        let Some((local, output, _, false)) = self.matrix_shape(out) else {
            return 1;
        };
        if !matches!(dim, 64 | 128)
            || !(1..=65536).contains(&width)
            || !(1..=2048).contains(&self.banks.context)
            || self.banks.context * width * 8
                > self.device.limits().max_storage_buffer_binding_size as usize
        {
            return 1;
        }
        let stride = local + 2 * width;
        let valid = |slot: usize, rows: usize| {
            matches!(self.matrix_shape(slot), Some((k, n, _, false))
                if k == output && n == rows)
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
    fn submit_ffn_rows(&mut self, gate: usize, down: usize, rows: &[&[f32]]) -> Result<Pending> {
        anyhow::ensure!(
            (2..=self.batch_limit(gate, down)).contains(&rows.len()),
            "invalid FFN row count"
        );
        let (k, n, kind, gated, group) = &self.weights[gate];
        let (width, out, _, other, _) = &self.weights[down];
        anyhow::ensure!(
            *gated
                && !other
                && k == out
                && n == width
                && rows
                    .iter()
                    .all(|row| row.len() == *k && row.iter().all(|v| v.is_finite())),
            "invalid FFN row"
        );
        let next = self.downstream[down]
            .as_ref()
            .context("missing FFN output")?;
        self.execute_rows(
            rows,
            group,
            [*n as u32, 1, *k as u32, *kind],
            Some(Tail::Down(next, rows.len() as u32, down)),
            true,
            None,
        )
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
    fn driver(&self) -> &str {
        &self.driver
    }
    #[cfg(all(target_os = "macos", target_arch = "aarch64"))]
    fn recommended_working_set_bytes(&self) -> Option<u64> {
        // SAFETY: this only queries an immutable property of the Metal device.
        unsafe {
            self.device.as_hal::<wgpu::hal::api::Metal, _, _>(|hal| {
                hal.map(|metal| metal.raw_device().lock().recommended_max_working_set_size())
                    .filter(|&bytes| bytes != 0)
            })
        }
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
    fn projection_rows(&self, kind: u32, rows: usize) -> (&wgpu::ComputePipeline, usize) {
        if rows == 1 && kind == 14 {
            return (&self.q6, 1);
        }
        if rows == 1 && kind == 12 {
            return (&self.q4, 1);
        }
        if matches!(rows, 2 | 4) && matches!(kind, 12 | 14) {
            (&self.pairs, rows / 2)
        } else {
            (&self.packed, rows)
        }
    }
    fn compute(&self, x: &[f32], w: &[f32], args: [u32; 4]) -> Result<Vec<f32>> {
        self.device.push_error_scope(wgpu::ErrorFilter::OutOfMemory);
        self.device.push_error_scope(wgpu::ErrorFilter::Validation);
        self.upload(&self.w, 0, bytemuck::cast_slice(w));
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
        if *n > 65535 {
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
                Some(Tail::Down(next, rows as u32, down)),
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
        self.execute_rows(&[x], group, args, next, defer, None)
    }
    fn execute_rows(
        &self,
        inputs: &[&[f32]],
        group: &wgpu::BindGroup,
        args: [u32; 4],
        next: Option<Tail<'_>>,
        defer: bool,
        gathered: Option<(&wgpu::ComputePipeline, usize)>,
    ) -> Result<Pending> {
        let batch = match next {
            Some(Tail::Down(_, rows, _)) => rows,
            Some(Tail::GreedyPair) => 2,
            _ => 1,
        };
        let size = u64::from(match next {
            Some(Tail::Down(_, rows, _)) => args[2] * rows,
            Some(Tail::GreedyPair) => 4,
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
        let mut uploaded = 0;
        for row in inputs {
            self.upload(&self.x, uploaded, bytemuck::cast_slice(row));
            uploaded += std::mem::size_of_val(*row) as u64;
        }

        self.upload(&self.shape, 0, bytemuck::cast_slice(&args));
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
            let (pipe, groups) =
                gathered.unwrap_or_else(|| self.projection_rows(args[3], batch as usize));
            let row_kernel = args[3] >= 6 || next.is_some();
            pass.set_pipeline(if row_kernel { pipe } else { &self.pipeline });
            pass.set_bind_group(0, group, &[]);
            let label = match next {
                Some(Tail::Down(..)) => "gate_up",
                Some(_) => "logits",
                None => "projection",
            };
            self.mark(&mut pass, Some((label, args[0] as usize)));
            pass.dispatch_workgroups(
                if row_kernel {
                    args[0]
                } else {
                    infer_backend::threads(args[0], args[3]).div_ceil(64)
                },
                groups as u32,
                1,
            );
            self.mark(&mut pass, None);
        }
        if let Some(Tail::Greedy(_) | Tail::GreedyPair) = next {
            let mut pass = encoder.begin_compute_pass(&pass_desc(false, true));
            pass.set_pipeline(&self.greedy);
            pass.set_bind_group(0, &self.read_logits, &[]);
            self.mark(&mut pass, Some(("argmax", 1)));
            pass.dispatch_workgroups(1, batch, 1);
            self.mark(&mut pass, None);
        }
        let mut output = None;
        if let Some(Tail::Down(down, rows, index)) = next {
            if defer && self.stats.get().is_none() {
                output = self.direct_projection(index, rows as usize, false)?;
            }
            let mut pass = encoder.begin_compute_pass(&pass_desc(false, true));
            if let Some(ref target) = output {
                pass.set_pipeline(target.pipe);
                pass.set_bind_group(0, &target.group, &[]);
            } else {
                pass.set_pipeline(&self.packed);
                pass.set_bind_group(0, down, &[]);
            }
            self.mark(&mut pass, Some(("down", args[2] as usize)));
            pass.dispatch_workgroups(args[2], batch, 1);
            self.mark(&mut pass, None);
        }
        if let Some(target) = output {
            return target.submit(self, encoder, vec![]);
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
            uploaded + 16,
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
        self.copy(&mut encoder, output, &self.read, 0, size);
        infer_backend::profile::count(|s| s.readback_bytes += size);
        if let Some((query, buf)) = timing {
            encoder.resolve_query_set(query, 0..2, buf, 0);
            encoder.copy_buffer_to_buffer(buf, 0, &self.read, size, 16);
        }

        let submit = self.stats.get().map(|_| Instant::now());
        let (_, read) = self.issue(encoder);
        let poll = infer_backend::profile::active().map(|_| Instant::now());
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
        if let Some(t) = poll {
            infer_backend::profile::count(|s| s.poll_ns += t.elapsed().as_nanos() as u64);
        }
        profile::collect(read);
        let mapped = slice.get_mapped_range();
        if let (Some(mut stats), Some(start), Some(wait)) = (self.stats.get(), submit, wait) {
            stats.submit_ns += wait.duration_since(start).as_nanos() as u64;
            stats.wait_ns += wait.elapsed().as_nanos() as u64;
            stats.submits += 1;
            stats.writes += writes;
            stats.readback += size;
            stats.copy_bytes += size;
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
        let result = infer_backend::profile::timed("host_copy", size as usize, || {
            bytemuck::cast_slice(&mapped[..size as usize]).to_vec()
        });
        infer_backend::profile::count(|s| s.host_copy_bytes += size);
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
            layout: &self.packed.get_bind_group_layout(0),
            entries: &entries,
        });
        let mut output_shape = None;
        let reverse = if !gated {
            let shape = d.create_buffer_init(&wgpu::util::BufferInitDescriptor {
                label: Some("Theta down shape"),
                contents: bytemuck::cast_slice(&[n as u32, 0, k as u32, kind]),
                usage: Usage::UNIFORM,
            });
            output_shape = Some(shape.clone());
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
        self.output_shapes.push(output_shape);
        self.downstream.push(reverse);
        self.weights.push((k, n, kind, gated, group));
        Ok(self.weights.len() - 1)
    }
}
