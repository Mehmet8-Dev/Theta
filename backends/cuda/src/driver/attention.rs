//! One device KV arena per model rank. All layers of a sequence share the
//! same page IDs. Only a request's page table crosses the driver at admission.
use super::*;
use anyhow::{Context, Result, ensure};
use cudarc::driver::{CudaSlice, DevicePtr, DevicePtrMut};
use infer_backend::{Attention, AttentionCacheConfig, DeviceCache, PageStats};
use std::{sync::Mutex, time::Instant};

pub(super) struct Kernels {
    rotate: Function,
    score: Function,
    softmax: Function,
    mix: Function,
}

impl Kernels {
    pub(super) fn new(ctx: &Arc<CudaContext>) -> Result<Self> {
        let module = Module::load(ctx, include_str!("../attention.ptx"))?;
        Ok(Self {
            rotate: module.function(c"rotate_store")?,
            score: module.function(c"score_rows")?,
            softmax: module.function(c"normalize_scores")?,
            mix: module.function(c"mix_values")?,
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

pub(super) struct LayerCache {
    sequence: Arc<Sequence>,
    pub(super) layer: usize,
    pub(super) written: usize,
}

pub(super) struct Arena {
    pub(super) config: AttentionCacheConfig,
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

    pub(super) fn workspace_bytes(&self) -> usize {
        4 * (self.tables.len() + self.frequencies.len() + self.qkv.len() + self.scores.len())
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

pub(super) struct DeviceAttention<'a> {
    pub slots: &'a [usize],
    pub output: usize,
    pub input: u64,
    pub target: u64,
    pub merged: u64,
    pub width: usize,
    pub pos: usize,
    pub sample: bool,
}

pub(super) struct Timeline {
    start: Option<CudaEvent>,
    qkv: Option<CudaEvent>,
    attention: Option<CudaEvent>,
    output: Option<CudaEvent>,
}

impl Timeline {
    fn report(&self, queries: usize, tokens: usize, width: usize) -> Result<()> {
        elapsed(self.start.as_ref(), self.qkv.as_ref(), "qkv", queries)?;
        elapsed(
            self.qkv.as_ref(),
            self.attention.as_ref(),
            "attention",
            tokens,
        )?;
        elapsed(
            self.attention.as_ref(),
            self.output.as_ref(),
            "attention_output",
            width,
        )
    }
}

impl Arena {
    pub(super) fn cache<'a>(
        &self,
        cache: &'a mut Option<DeviceCache>,
        pos: usize,
        capacity: usize,
    ) -> Result<&'a mut LayerCache> {
        let state = cache
            .as_mut()
            .and_then(|c| c.downcast_mut::<LayerCache>())
            .context("CUDA attention requires an admitted KV lease")?;
        ensure!(
            Arc::ptr_eq(&state.sequence.pool, &self.pool)
                && pos <= state.written
                && pos < state.sequence.pages.len()
                && capacity == state.sequence.pages.len(),
            "invalid CUDA attention lease or position"
        );
        Ok(state)
    }

    pub(super) fn enqueue(
        &mut self,
        project: &Projection<'_>,
        kernels: &Kernels,
        op: DeviceAttention<'_>,
        state: &LayerCache,
    ) -> Result<Timeline> {
        let stream = project.stream;
        let timing = || if op.sample { mark(stream) } else { Ok(None) };
        let start = timing()?;
        let config = &self.config;
        let length = (op.pos + 1) as u32;
        let pos = op.pos as u32;
        let heads = config.heads as u32;
        let dim = config.dim as u32;
        let queries = (config.heads * config.dim) as u32;
        let width = self.width as u32;
        let fanout = (config.heads / config.kv_heads) as u32;
        let scale = (config.dim as f32).sqrt();
        let (qkv, _qkv) = self.qkv.device_ptr_mut(stream);
        let (scores, _scores) = self.scores.device_ptr_mut(stream);
        let (kv, _kv) = self.storage.device_ptr_mut(stream);
        let (pages, _pages) = self.tables.device_ptr(stream);
        let (frequency, _frequency) = self.frequencies.device_ptr(stream);
        let kv = kv + (state.layer * 2 * self.width * config.context * 4) as u64;
        let pages = pages + (state.sequence.table * config.context * 4) as u64;
        match op.slots {
            [fused] => project.write(
                *fused,
                op.input,
                qkv,
                op.width,
                (queries + 2 * width) as usize,
            )?,
            [q, k, v] => {
                project.write(*q, op.input, qkv, op.width, queries as usize)?;
                project.write(
                    *k,
                    op.input,
                    qkv + 4 * u64::from(queries),
                    op.width,
                    width as usize,
                )?;
                project.write(
                    *v,
                    op.input,
                    qkv + 4 * u64::from(queries + width),
                    op.width,
                    width as usize,
                )?;
            }
            _ => anyhow::bail!("invalid CUDA QKV plan"),
        }
        let qkv_end = timing()?;
        macro_rules! launch {
            ($kernel:expr, $grid:expr, $($param:expr),+ $(,)?) => {{
                let mut arguments = [$(parameter($param)),+];
                // SAFETY: model dimensions and the validated sequence lease bound
                // every address. All storage is retained on this stream.
                unsafe {
                    ($kernel).launch(stream, LaunchConfig { grid_dim: $grid, block_dim: (128, 1, 1), shared_mem_bytes: 0 }, &mut arguments)?;
                }
                profile::count(|s| s.submits += 1);
            }};
        }
        launch!(
            &kernels.rotate,
            ((queries + width).div_ceil(256), 1, 1),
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
            &kernels.score,
            (length.div_ceil(4), heads, 1),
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
        launch!(&kernels.softmax, (heads, 1, 1), &scores, &length);
        launch!(
            &kernels.mix,
            (dim.div_ceil(128), heads, 1),
            &scores,
            &kv,
            &pages,
            &op.merged,
            &length,
            &width,
            &dim,
            &fanout
        );
        let attention = timing()?;
        project.write(op.output, op.merged, op.target, queries as usize, op.width)?;
        Ok(Timeline {
            start,
            qkv: qkv_end,
            attention,
            output: timing()?,
        })
    }
}

pub(super) type Weight = (usize, usize, u32, bool, CudaSlice<f32>);

pub(super) struct Projection<'a> {
    pub stream: &'a CudaStream,
    pub dense: &'a Function,
    pub packed: &'a Function,
    pub weights: &'a [Weight],
    pub stripes: &'a [Box<[usize]>],
}

impl Projection<'_> {
    pub(super) fn ids<'a>(&'a self, id: &'a usize) -> Result<&'a [usize]> {
        if *id < self.weights.len() {
            Ok(std::slice::from_ref(id))
        } else {
            self.stripes
                .get(usize::MAX - *id)
                .map(|slots| &**slots)
                .context("invalid CUDA matrix")
        }
    }

    pub(super) fn validate(&self, id: usize, width: usize, rows: usize, gated: bool) -> Result<()> {
        let mut written = 0;
        for &id in self.ids(&id)? {
            let (k, n, kind, pair, _) = self.weights.get(id).context("invalid CUDA stripe")?;
            ensure!(
                *k == width && *pair == gated && (!gated || *kind != 0),
                "invalid CUDA stripe shape"
            );
            written += n;
        }
        ensure!(written == rows, "incomplete CUDA matrix");
        Ok(())
    }

    pub(super) fn write(
        &self,
        id: usize,
        source: u64,
        target: u64,
        width: usize,
        rows: usize,
    ) -> Result<()> {
        let mut written = 0;
        for &id in self.ids(&id)? {
            let (input, n, kind, gated, weights) = self
                .weights
                .get(id)
                .context("invalid CUDA projection stripe")?;
            ensure!(
                *input == width && !gated && *n <= rows - written,
                "CUDA attention projection shape"
            );
            self.launch(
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

    pub(super) fn stripe(&self, id: usize, source: u64, target: u64) -> Result<()> {
        let (k, n, kind, gated, weights) = self.weights.get(id).context("invalid CUDA stripe")?;
        self.launch(
            source,
            weights,
            target,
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

    fn launch(
        &self,
        source: u64,
        weights: &CudaSlice<f32>,
        target: u64,
        args: [u32; 4],
    ) -> Result<()> {
        let (weights, _lease) = weights.device_ptr(self.stream);
        let kernel = if args[3] == 0 {
            self.dense
        } else {
            self.packed
        };
        Cuda::mapped_launch(self.stream, kernel, source, weights, target, args)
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
        let state = arena.cache(cache, op.pos, op.capacity)?;
        let config = &arena.config;
        ensure!(
            op.heads == config.heads
                && op.kv == config.kv_heads
                && op.dim == config.dim
                && op.base.to_bits() == config.base.to_bits()
                && !op.input.is_empty()
                && op.input.len() <= mapped::WIDTH
                && op.input.iter().all(|value| value.is_finite())
                && output.len() == op.input.len(),
            "invalid CUDA attention dimensions"
        );
        let stream = &self.stream;
        stream.context().bind_to_thread()?;
        let wait = profile::active().map(|_| Instant::now());
        let result = (|| -> Result<()> {
            if let Some(staging) = &mut self.staging {
                staging.input.write(op.input);
            } else {
                stream.memcpy_htod(op.input, &mut self.a.slice_mut(..op.input.len()))?;
            }
            let timeline = {
                let (a, _a) = self.a.device_ptr_mut(stream);
                let (merged, _merged) = self.b.device_ptr_mut(stream);
                let project = Projection {
                    stream,
                    dense: &self.kernel,
                    packed: &self.packed,
                    weights: &self.weights,
                    stripes: &self.attention_stripes,
                };
                arena.enqueue(
                    &project,
                    &self.attention,
                    DeviceAttention {
                        slots: op.slots,
                        output: op.output,
                        input: self.staging.as_ref().map_or(a, |s| s.input.device),
                        target: self.staging.as_ref().map_or(a, |s| s.output.device),
                        merged,
                        width: op.input.len(),
                        pos: op.pos,
                        sample: true,
                    },
                    state,
                )?
            };
            if self.staging.is_none() {
                stream.memcpy_dtoh(&self.a.slice(..output.len()), output)?;
            }
            self.done.record(stream)?;
            self.done.synchronize()?;
            timeline.report(op.heads * op.dim, op.pos + 1, output.len())?;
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
            let _ = stream.synchronize();
        }
        result?;
        state.written = state.written.max(op.pos + 1);
        Ok(true)
    }
}
