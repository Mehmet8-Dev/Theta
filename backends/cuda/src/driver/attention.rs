//! One device KV arena per model rank. All layers of a sequence share the
//! same page IDs. Only a request's page table crosses the driver at admission.
use super::*;
use anyhow::{Context, Result, ensure};
use cudarc::driver::{CudaSlice, DevicePtr, DevicePtrMut};
use infer_backend::{Attention, AttentionCacheConfig, DeviceCache, PageStats};
use std::{sync::Mutex, time::Instant};

pub(super) struct Kernels {
    rotate: CudaFunction,
    score: CudaFunction,
    softmax: CudaFunction,
    mix: CudaFunction,
}

impl Kernels {
    pub(super) fn new(ctx: &Arc<CudaContext>) -> Result<Self> {
        let module = ctx.load_module(Ptx::from_src(include_str!("../attention.ptx")))?;
        Ok(Self {
            rotate: module.load_function("rotate_store")?,
            score: module.load_function("score_rows")?,
            softmax: module.load_function("normalize_scores")?,
            mix: module.load_function("mix_values")?,
        })
    }
}

struct Pool {
    free_pages: Vec<u32>,
    free_tables: Vec<usize>,
    touched: Vec<bool>,
    stats: PageStats,
}

struct Sequence {
    pool: Arc<Mutex<Pool>>,
    pages: Vec<u32>,
    table: usize,
    layers: usize,
}

impl Drop for Sequence {
    fn drop(&mut self) {
        let mut pool = self.pool.lock().unwrap();
        pool.stats.live -= (self.pages.len() * self.layers) as u64;
        pool.free_pages.extend(self.pages.iter().rev().copied());
        pool.free_tables.push(self.table);
    }
}

struct LayerCache {
    sequence: Arc<Sequence>,
    layer: usize,
    written: usize,
}

pub(super) struct Arena {
    config: AttentionCacheConfig,
    width: usize,
    storage: CudaSlice<f32>,
    tables: CudaSlice<u32>,
    frequencies: CudaSlice<f32>,
    qkv: CudaSlice<f32>,
    scores: CudaSlice<f32>,
    pool: Arc<Mutex<Pool>>,
}

impl Arena {
    pub(super) fn new(stream: &Arc<CudaStream>, config: AttentionCacheConfig) -> Result<Self> {
        ensure!(
            config.context > 0
                && config.context <= 8192
                && (1..=256).contains(&config.layers)
                && (1..=32).contains(&config.max_sequences)
                && config.kv_heads > 0
                && config.heads.is_multiple_of(config.kv_heads)
                && config.dim > 0
                && config.dim.is_multiple_of(2)
                && config.heads * config.dim <= 16384
                && config.base.is_finite()
                && config.base >= 1.,
            "invalid CUDA KV configuration"
        );
        let width = config.kv_heads * config.dim;
        let qkv = config.heads * config.dim + 2 * width;
        let scores = config.context * config.heads;
        let tables = config.context * config.max_sequences;
        let frequencies: Vec<_> = (0..config.dim)
            .step_by(2)
            .map(|j| config.base.powf(-(j as f32) / config.dim as f32))
            .collect();
        ensure!(
            4 * (tables + scores + qkv + frequencies.len()) <= config.workspace_budget,
            "CUDA attention workspace exceeds stage budget"
        );
        Ok(Self {
            storage: stream.alloc_zeros(2 * width * config.context * config.layers)?,
            tables: stream.alloc_zeros(tables)?,
            frequencies: stream.memcpy_stod(&frequencies)?,
            qkv: stream.alloc_zeros(qkv)?,
            scores: stream.alloc_zeros(scores)?,
            pool: Arc::new(Mutex::new(Pool {
                free_pages: (0..config.context as u32).rev().collect(),
                free_tables: (0..config.max_sequences).rev().collect(),
                touched: vec![false; config.context],
                stats: PageStats::default(),
            })),
            config,
            width,
        })
    }

    pub(super) fn reserve(
        &mut self,
        stream: &Arc<CudaStream>,
        capacity: usize,
    ) -> Result<Vec<DeviceCache>> {
        let start = Instant::now();
        let lease = {
            let mut pool = self.pool.lock().unwrap();
            ensure!(
                capacity > 0 && capacity <= pool.free_pages.len(),
                "CUDA KV arena exhausted"
            );
            let table = pool
                .free_tables
                .pop()
                .context("CUDA sequence table exhausted")?;
            let mut pages = Vec::with_capacity(capacity);
            for _ in 0..capacity {
                let id = pool.free_pages.pop().unwrap();
                if std::mem::replace(&mut pool.touched[id as usize], true) {
                    pool.stats.reused += self.config.layers as u64;
                }
                pages.push(id);
            }
            let live = (capacity * self.config.layers) as u64;
            pool.stats.allocations += live;
            pool.stats.live += live;
            pool.stats.peak = pool.stats.peak.max(pool.stats.live);
            Arc::new(Sequence {
                pool: self.pool.clone(),
                pages,
                table,
                layers: self.config.layers,
            })
        };
        let offset = lease.table * self.config.context;
        stream.memcpy_htod(
            &lease.pages,
            &mut self.tables.slice_mut(offset..offset + capacity),
        )?;
        stream.synchronize()?;
        self.pool.lock().unwrap().stats.alloc_ns += start.elapsed().as_nanos() as u64;
        Ok((0..self.config.layers)
            .map(|layer| {
                Box::new(LayerCache {
                    sequence: lease.clone(),
                    layer,
                    written: 0,
                }) as DeviceCache
            })
            .collect())
    }

    pub(super) fn stats(&self) -> PageStats {
        self.pool.lock().unwrap().stats
    }
}

struct Projection<'a> {
    stream: &'a CudaStream,
    dense: &'a CudaFunction,
    packed: &'a CudaFunction,
    weights: &'a [(usize, usize, u32, bool, CudaSlice<f32>)],
    stripes: &'a [Box<[usize]>],
}

impl Projection<'_> {
    fn write(&self, id: usize, source: u64, target: u64, width: usize, rows: usize) -> Result<()> {
        let ids = if id < self.weights.len() {
            std::slice::from_ref(&id)
        } else {
            self.stripes
                .get(usize::MAX - id)
                .context("invalid CUDA matrix")?
        };
        let mut written = 0;
        for &id in ids {
            let (input, n, kind, gated, weights) = self
                .weights
                .get(id)
                .context("invalid CUDA projection stripe")?;
            ensure!(
                *input == width && !gated && *n <= rows - written,
                "CUDA attention projection shape"
            );
            let (weights, _lease) = weights.device_ptr(self.stream);
            Cuda::mapped_launch(
                self.stream,
                if *kind == 0 { self.dense } else { self.packed },
                source,
                weights,
                target + 4 * written as u64,
                [
                    *n as u32,
                    if *kind == 0 { *n as u32 } else { 0 },
                    width as u32,
                    *kind,
                ],
            )?;
            written += *n;
        }
        ensure!(written == rows, "incomplete CUDA attention projection");
        Ok(())
    }
}

impl Cuda {
    pub(super) fn run_attention(
        &mut self,
        op: Attention<'_>,
        cache: &mut Option<DeviceCache>,
        output: &mut [f32],
    ) -> Result<bool> {
        let Some(arena) = &mut self.kv else {
            return Ok(false);
        };
        let state = cache
            .as_mut()
            .and_then(|c| c.downcast_mut::<LayerCache>())
            .context("CUDA attention requires an admitted KV lease")?;
        let config = &arena.config;
        ensure!(
            Arc::ptr_eq(&state.sequence.pool, &arena.pool)
                && op.pos <= state.written
                && op.pos < state.sequence.pages.len()
                && op.capacity == state.sequence.pages.len()
                && op.heads == config.heads
                && op.kv == config.kv_heads
                && op.dim == config.dim
                && op.base.to_bits() == config.base.to_bits()
                && !op.input.is_empty()
                && op.input.len() <= mapped::WIDTH
                && op.input.iter().all(|value| value.is_finite())
                && output.len() == op.input.len(),
            "invalid CUDA attention lease or dimensions"
        );
        let stream = &self.stream;
        stream.context().bind_to_thread()?;
        let wait = profile::active().map(|_| Instant::now());
        let result = (|| -> Result<()> {
            let profile_start = mark(stream)?;
            if let Some(staging) = &mut self.staging {
                staging.input.write(op.input);
            } else {
                stream.memcpy_htod(op.input, &mut self.a.slice_mut(..op.input.len()))?;
            }
            macro_rules! launch {
                ($kernel:expr, $grid:expr, $block:expr, $($param:expr),+ $(,)?) => {{
                    let mut launch = stream.launch_builder($kernel);
                    $(launch.arg($param);)+
                    // SAFETY: validated model dimensions bound every pointer and
                    // the queue owns its scratch until the completion event.
                    unsafe {
                        launch.launch(LaunchConfig { grid_dim: $grid, block_dim: $block, shared_mem_bytes: 0 })?;
                    }
                    profile::count(|s| s.submits += 1);
                }};
            }
            let length = (op.pos + 1) as u32;
            let pos = op.pos as u32;
            let heads = op.heads as u32;
            let dim = op.dim as u32;
            let queries = (op.heads * op.dim) as u32;
            let width = arena.width as u32;
            let fanout = (op.heads / op.kv) as u32;
            let scale = (op.dim as f32).sqrt();
            {
                let (a, _a) = self.a.device_ptr_mut(stream);
                let (merged, _merged) = self.b.device_ptr_mut(stream);
                let (qkv, _qkv) = arena.qkv.device_ptr_mut(stream);
                let (scores, _scores) = arena.scores.device_ptr_mut(stream);
                let (kv, _kv) = arena.storage.device_ptr_mut(stream);
                let (pages, _pages) = arena.tables.device_ptr(stream);
                let (frequency, _frequency) = arena.frequencies.device_ptr(stream);
                let kv = kv + (state.layer * 2 * arena.width * config.context * 4) as u64;
                let pages = pages + (state.sequence.table * config.context * 4) as u64;
                let input = self.staging.as_ref().map_or(a, |s| s.input.device);
                let target = self.staging.as_ref().map_or(a, |s| s.output.device);
                let project = Projection {
                    stream,
                    dense: &self.kernel,
                    packed: &self.packed,
                    weights: &self.weights,
                    stripes: &self.attention_stripes,
                };
                match op.slots {
                    [fused] => project.write(
                        *fused,
                        input,
                        qkv,
                        op.input.len(),
                        (queries + 2 * width) as usize,
                    )?,
                    [q, k, v] => {
                        project.write(*q, input, qkv, op.input.len(), queries as usize)?;
                        project.write(
                            *k,
                            input,
                            qkv + 4 * u64::from(queries),
                            op.input.len(),
                            width as usize,
                        )?;
                        project.write(
                            *v,
                            input,
                            qkv + 4 * u64::from(queries + width),
                            op.input.len(),
                            width as usize,
                        )?;
                    }
                    _ => anyhow::bail!("invalid CUDA QKV plan"),
                }
                let qkv_end = mark(stream)?;
                launch!(
                    &self.attention.rotate,
                    ((queries + width).div_ceil(256), 1, 1),
                    (128, 1, 1),
                    &qkv,
                    &kv,
                    &pages,
                    &frequency,
                    &pos,
                    &queries,
                    &width,
                    &dim
                );
                launch!(
                    &self.attention.score,
                    (length.div_ceil(4), heads, 1),
                    (128, 1, 1),
                    &qkv,
                    &kv,
                    &pages,
                    &scores,
                    &length,
                    &width,
                    &dim,
                    &fanout,
                    &scale
                );
                launch!(
                    &self.attention.softmax,
                    (heads, 1, 1),
                    (128, 1, 1),
                    &scores,
                    &length
                );
                launch!(
                    &self.attention.mix,
                    (dim.div_ceil(128), heads, 1),
                    (128, 1, 1),
                    &scores,
                    &kv,
                    &pages,
                    &merged,
                    &length,
                    &width,
                    &dim,
                    &fanout
                );
                let attention_end = mark(stream)?;
                project.write(op.output, merged, target, queries as usize, output.len())?;
                let projected = mark(stream)?;
                if self.staging.is_none() {
                    drop(_a);
                    stream.memcpy_dtoh(&self.a.slice(..output.len()), output)?;
                }
                self.done.record(stream)?;
                self.done.synchronize()?;
                elapsed(
                    profile_start.as_ref(),
                    qkv_end.as_ref(),
                    "qkv",
                    queries as usize,
                )?;
                elapsed(
                    qkv_end.as_ref(),
                    attention_end.as_ref(),
                    "attention",
                    op.pos + 1,
                )?;
                elapsed(
                    attention_end.as_ref(),
                    projected.as_ref(),
                    "attention_output",
                    output.len(),
                )?;
            }
            if let Some(staging) = &self.staging {
                staging.output.read_into(output);
                profile::count(|s| {
                    s.mapped_in += std::mem::size_of_val(op.input) as u64;
                    s.mapped_out += std::mem::size_of_val(output) as u64;
                    s.host_copy_bytes +=
                        (std::mem::size_of_val(op.input) + std::mem::size_of_val(output)) as u64;
                });
            } else {
                profile::count(|s| {
                    s.write_bytes += std::mem::size_of_val(op.input) as u64;
                    s.readback_bytes += std::mem::size_of_val(output) as u64;
                });
            }
            if let Some(wait) = wait {
                profile::count(|s| s.poll_ns += wait.elapsed().as_nanos() as u64);
            }
            ensure!(
                output.iter().all(|value| value.is_finite()),
                "nonfinite CUDA attention output"
            );
            Ok(())
        })();
        if result.is_err() {
            // Finish possible kernel writes before the caller can release or
            // overwrite its cache and the shared device workspace.
            let _ = stream.synchronize();
        }
        result?;
        state.written = state.written.max(op.pos + 1);
        Ok(true)
    }
}
