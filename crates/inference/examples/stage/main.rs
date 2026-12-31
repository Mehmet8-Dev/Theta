//! Persistent Theta decoder. One request uses one fresh cache and authenticated group.
mod affinity;
mod ane;
mod capture;
mod dag;
mod kv_handoff;
mod math;
mod pages;
mod selection;
mod sequence;
mod thermal;
mod trace;
use anyhow::{Context, Result, ensure};
use infer_core::{Epoch, NodeId, RunId, TransferPlan};
use infer_cpu::packed;
use infer_transport::{Channel, MatrixLink, Pool, Route};
use math::{Cache, Plan, Stage, add};
use serde::Deserialize;
use serde_json::json;
use sha2::{Digest, Sha256};
use std::{
    env, fs,
    io::{self, BufRead, Read, Write},
    path::Path,
    time::{Duration, Instant},
};
fn single_window() -> usize {
    1
}

#[derive(Deserialize)]
struct Request {
    epoch: u64,
    handoff: Option<kv_handoff::Transfer>,
    trace_position: Option<usize>,
    profile_position: Option<usize>,

    input: Vec<usize>,
    count: usize,
    window: usize,
    #[serde(default = "single_window")]
    pipeline_depth: usize,
    #[serde(default)]
    paired: bool,
    #[serde(default)]
    scoped: bool,
    #[serde(default)]
    window_ack: bool,
    #[serde(default)]
    prefill_chunk: Option<usize>,
    #[serde(default)]
    batch: Vec<Job>,
    #[serde(default)]
    speculate: bool,
    #[serde(default)]
    live: bool,
}

#[derive(Deserialize)]
struct Job {
    input: Vec<usize>,
    count: usize,
}

struct Prefix {
    tokens: Vec<usize>,
    layers: Vec<Vec<pages::Page>>,
}

impl Prefix {
    fn restore(self, sequence: &mut Sequence, input: &[usize]) {
        // Always compute the final prompt position to obtain its logits
        // from the same path as a cold request.
        let length = input[..input.len() - 1]
            .iter()
            .zip(&self.tokens)
            .take_while(|(a, b)| a == b)
            .count();
        for (cache, mut pages) in sequence.caches.iter_mut().zip(self.layers) {
            pages.truncate(length);
            cache.restore_prefix(pages);
        }
        sequence.pos = length;
    }

    fn capture(input: &[usize], sequence: &Sequence) -> Result<Self> {
        let tokens = input[..input.len() - 1].to_vec();
        let layers = sequence
            .caches
            .iter()
            .map(|cache| cache.share_prefix(tokens.len()))
            .collect::<Result<Vec<_>>>()?;
        Ok(Self { tokens, layers })
    }
}

struct Sequence {
    tokens: Vec<usize>,
    limit: usize,
    reserved: usize,
    receipt: Option<String>,
    pos: usize,
    output: Vec<usize>,
    caches: Vec<Cache>,
    done: bool,
}
impl Sequence {
    fn new(stage: &Stage, input: &[usize], limit: usize) -> Result<Self> {
        let reserved = input.len() + limit;
        let mut tokens = Vec::with_capacity(reserved);
        tokens.extend_from_slice(input);
        let mut caches: Vec<_> = (0..stage.plan.spec.layers)
            .map(|_| Cache::new(reserved))
            .collect();
        stage.admit_attention(&mut caches, reserved)?;
        Ok(Self {
            tokens,
            reserved,
            receipt: None,
            limit,
            pos: 0,
            output: Vec::with_capacity(limit),
            caches,
            done: false,
        })
    }
    // Prompt lookup: propose one continuation of the longest recent repeated suffix.
    fn draft(&self) -> Option<usize> {
        let n = self.tokens.len();
        for len in (2..=5.min(n.saturating_sub(1))).rev() {
            let suffix = &self.tokens[n - len..];
            if let Some(i) = self.tokens[..n - 1].windows(len).rposition(|w| w == suffix) {
                return Some(self.tokens[i + len]);
            }
        }
        None
    }
}

struct Work {
    seq: usize,
    token: usize,
    pos: usize,
    predict: bool,
    draft: bool,
    activation: Vec<f32>,
    selected: Option<u32>,
    mapped: Option<Box<dyn infer_backend::DecoderRead>>,
}
#[derive(Default)]
struct Profile {
    capture: capture::Capture,
    scheduled: u64,
    ack_windows: u64,
    resident_layers: u64,
    resident_nodes: u64,
    resident_readbacks: u64,
    resident_tokens: u64,
    shared_slots: [u64; 4],
    shared_rx: u64,
    rdma_gpu_completion: Option<(infer_transport::SharedSpan, Instant)>,
    rdma_gpu_completions: u64,
    host_rows: Vec<Vec<f32>>,
    pipeline_peak: usize,
    pipeline_rounds: u64,
    pipeline_concurrent: usize,
    shared_tx: u64,
    ahb_windows: u64,
    tcp_owned_tx: u64,
    tcp_borrowed_tx: u64,
    sequence_parallel_rows: u64,
    sequence_parallel_gpu_projections: u64,
    sequence_parallel_ffn_batches: u64,
    sequence_parallel_int8_attention: u64,
    sequence_parallel_gpu_gathers: u64,
    sequence_parallel_dma_exchanges: u64,
    sequence_parallel_gpu_residual_merges: u64,
    sequence_parallel_int8_ffn: u64,
    sequence_parallel_ffn_batched_rows: u64,
    sequence_parallel_ffn_mapped_bytes: u64,
    sequence_parallel_ane_rows: u64,
    gpu_batches: u64,
    attention_batches: u64,
    attention_rows: u64,
    batched_rows: u64,
    cpu_jobs: u64,
    ane_jobs: u64,
    ane_overlap_windows: u64,
    peak_lanes: usize,
    deferred: u64,
    gpu_wait: u128,
    network: u128,
    sync: u128,
    compute: u128,
    steps: u64,
    reduce: u64,
    all_reduce: u64,
    gpu_reductions: u64,
    tensor_layers: u64,
    tensor_rx_early: u64,
    ahb_reductions: u64,
    rx: Option<Vec<f32>>,
}
impl Profile {
    fn verified_rdma_completion(
        &self,
        gpu_produces: bool,
        verbs: infer_transport::RdmaObservation,
    ) -> Result<(infer_transport::SharedSpan, Instant, Instant)> {
        let (span, gpu_at) = self
            .rdma_gpu_completion
            .context("missing Metal completion")?;
        let verbs_at = verbs
            .last_completion
            .context("missing Verbs completion timestamp")?;
        let ordered = if gpu_produces {
            gpu_at <= verbs_at
        } else {
            verbs_at <= gpu_at
        };
        ensure!(
            verbs.completions == self.rdma_gpu_completions
                && verbs.last_shared_span == Some(span)
                && ordered,
            "Metal and Verbs completion evidence disagrees"
        );
        Ok((span, gpu_at, verbs_at))
    }

    async fn exchange_row(
        &mut self,
        link: &MatrixLink,
        trace: &mut trace::Trace,
        step: u32,
        x: &mut [f32],
        previous: Option<Box<dyn infer_backend::DecoderRead>>,
        #[cfg(target_endian = "little")] part: infer_backend::Bytes,
        #[cfg(target_endian = "big")] part: Vec<f32>,
    ) -> Result<()> {
        let start = Instant::now();
        use infer_transport::collective::Call;
        let shape = [1, x.len()];
        let call = Call::new(link.transfer_plan(), step, shape);
        let scratch = self.rx.as_mut().context("tensor receive arena missing")?;
        let capture = trace.start().is_some();
        let bytes = std::mem::size_of_val(x);
        #[cfg(target_endian = "little")]
        let done =
            infer_transport::collective::sum_into(link, call, part, scratch, capture).await?;
        #[cfg(target_endian = "big")]
        let done =
            infer_transport::collective::all_reduce_sum(link, call, part, scratch, capture).await?;
        trace.exchange(start, step, &done, bytes);
        #[cfg(target_endian = "little")]
        let sum = done.sum;
        #[cfg(target_endian = "big")]
        let sum = done.sum.as_slice();
        math::add_residual(x, previous, sum)?;
        #[cfg(target_endian = "little")]
        {
            self.tcp_owned_tx += 1;
        }
        let received = done.received;
        self.network += received.duration_since(start).as_nanos();
        self.compute += received.elapsed().as_nanos();
        trace.record("reduce", received, 0);
        self.all_reduce += 1;
        Ok(())
    }

    async fn exchange_borrowed(
        &mut self,
        link: &MatrixLink,
        trace: &mut trace::Trace,
        step: u32,
        x: &mut [f32],
        previous: Option<Box<dyn infer_backend::DecoderRead>>,
        part: &mut [f32],
    ) -> Result<()> {
        let start = Instant::now();
        let bytes = std::mem::size_of_val(x);
        let call = infer_transport::collective::Call::new(link.transfer_plan(), step, [1, x.len()]);
        let scratch = self.rx.as_mut().context("tensor receive arena missing")?;
        let done = infer_transport::collective::sum_borrowed(
            link,
            call,
            part,
            scratch,
            trace.start().is_some(),
        )
        .await?;
        trace.exchange(start, step, &done, bytes);
        math::add_residual(x, previous, done.sum)?;
        self.tcp_borrowed_tx += 1;
        self.network += done.received.duration_since(start).as_nanos();
        self.compute += done.received.elapsed().as_nanos();
        trace.record("reduce", done.received, 0);
        self.all_reduce += 1;
        Ok(())
    }
}
// The APK owns this private marker. Only gate new cache allocations.
// A running sequence retains all of its pages until completion or cancellation.
async fn wait_for_admission(stage: &mut Stage) -> Result<()> {
    if let Some(path) = env::var_os("THETA_PRESSURE_FILE") {
        if Path::new(&path).try_exists()? {
            stage.trim_idle();
        }
        tokio::time::timeout(Duration::from_secs(22), async {
            while Path::new(&path).try_exists()? {
                tokio::time::sleep(Duration::from_millis(250)).await;
            }
            Ok::<(), std::io::Error>(())
        })
        .await
        .context("persistent Android memory pressure")??;
    }
    Ok(())
}

impl Stage {
    async fn generate(
        &mut self,
        req: &Request,
        manifest: &str,
        source: &mut impl BufRead,
        link: Option<&MatrixLink>,
        monitor: &mut thermal::Monitor,
    ) -> Result<serde_json::Value> {
        use kv_handoff::{Role, Transfer};
        if let Some(transfer) = &req.handoff {
            let role = self
                .plan
                .handoff
                .as_ref()
                .context("KV handoff is disabled")?
                .role;
            ensure!(
                req.batch.is_empty()
                    && !req.live
                    && !req.speculate
                    && req.trace_position.is_none()
                    && req.profile_position.is_none()
                    && match transfer {
                        Transfer::Export { .. } => role == Role::Prefill && req.count == 1,
                        Transfer::Import { .. } => role == Role::Decode,
                    },
                "invalid phase handoff request"
            );
        }
        let thermal_bound = if !self.plan.thermal {
            0
        } else if req.live {
            self.plan.spec.context * 32
        } else {
            req.input.len()
                + req.count
                + req
                    .batch
                    .iter()
                    .map(|j| j.input.len() + j.count)
                    .sum::<usize>()
        };
        monitor.begin(thermal_bound);
        let state_sequences = self.ane_state_sequences;
        ensure!(
            state_sequences == 0
                || (!req.speculate
                    && req.trace_position.is_none()
                    && req.batch.len() < state_sequences),
            "Core ML full layers require untraced, committed positions within the bundle sequence limit"
        );
        self.prepare_compute()?;
        self.workers
            .as_ref()
            .unwrap()
            .set_performance_cores(monitor.performance_cores());
        let kv_before = self.page_stats();
        let host_before = self.host_pool.stats();
        let before = link.map(MatrixLink::tcp_bytes).unwrap_or_default();
        let rdma_before = link.and_then(MatrixLink::rdma_bytes);
        let ane_before = self
            .ane
            .as_ref()
            .map(|engine| engine.lock().unwrap().stats());
        let mut timing = Profile::default();
        if self.plan.tensor {
            timing.rx = Some(vec![0.; self.plan.spec.dim]);
        }
        let layers = self.plan.spec.layers;
        let reserved = req.input.len()
            + req.count
            + req
                .batch
                .iter()
                .map(|j| j.input.len() + j.count)
                .sum::<usize>();
        let mut capacity = self
            .plan
            .spec
            .context
            .checked_sub(reserved)
            .context("request exceeds KV capacity")?;
        ensure!(
            !self.plan.prefix_cache
                || (!req.live && req.trace_position.is_none() && req.profile_position.is_none()),
            "prefix cache is limited to private, untraced batch requests"
        );
        let previous_prefix = self.prefix.take();
        self.prepare_cpu_kv(reserved)?;
        let mut jobs = Vec::with_capacity(if req.live { 32 } else { 1 + req.batch.len() });
        jobs.push(Sequence::new(self, &req.input, req.count)?);
        for job in &req.batch {
            jobs.push(Sequence::new(self, &job.input, job.count)?);
        }
        if let Some(prefix) = previous_prefix {
            prefix.restore(&mut jobs[0], &req.input);
        }
        let mut imported = 0;
        if let Some(Transfer::Import { id, source, layers }) = &req.handoff {
            imported = self.import_kv(id, source, layers, &req.input, &mut jobs[0].caches)?;
            jobs[0].pos = imported;
        }
        let mut exported = Vec::new();
        let prefix_hit = jobs[0].pos;
        let mut next_prefix = None;
        let mut accepted = 0;
        let mut proposed = 0;
        let mut tick = 0usize;
        let rank = self.rank;
        let peers = self.plan.weights.len();
        let direct = self.plan.direct && peers >= 3;
        let dim = self.plan.spec.dim;
        let shape = [1, dim];
        let hybrid = !self.plan.split.is_empty();
        let head_only = self.plan.head_cut.is_some();
        ensure!(
            req.trace_position.is_none()
                || (req.window == 1 && req.batch.is_empty() && !req.live && !hybrid && peers <= 2),
            "trace requires single sequence window 1"
        );
        ensure!(
            req.trace_position.is_none() || req.profile_position.is_none(),
            "choose one trace mode"
        );
        self.trace = trace::Trace::new(req.trace_position);
        self.gpu_ns = 0;
        let begin = Instant::now();
        let mut prefill = None;
        let mut first_selection = None;
        let mut first_sync = None;
        // Single-sequence boundaries only. Never sum intervals across clocks
        // or attribute prefill, live admission or speculative work to decode.
        let track_wait = rank == 0
            && link.is_some()
            && req.batch.is_empty()
            && !req.live
            && !req.speculate
            && req.pipeline_depth == 1
            && self.plan.vocab_shards.is_none();
        let mut sealed = false;
        let mut first_wait = None;
        let mut last_wait = None;
        let window = if hybrid { 1 } else { req.window };
        let admission = window * req.pipeline_depth;
        std::mem::swap(&mut timing.host_rows, &mut self.host_rows);
        if timing.host_rows.len() < admission.max(4) {
            timing.host_rows.resize_with(admission.max(4), Vec::new);
        }
        let mut queue =
            std::collections::VecDeque::with_capacity(if req.live { 32 } else { jobs.len() });
        queue.extend(0..jobs.len());
        let mut micro = Vec::with_capacity(admission.max(2));
        let mut attention = Vec::with_capacity(dim);
        let mut ffn = Vec::with_capacity(dim);
        while !queue.is_empty() {
            while req.live
                && queue.len() < admission
                && (req.scoped || window == 4 || tick % 4 == 0)
                && jobs.len()
                    < if state_sequences == 0 {
                        32
                    } else {
                        state_sequences
                    }
                && capacity >= 2
            {
                let raw = if rank == 0 {
                    println!("{}", json!({"admit":capacity}));
                    let mut buf = Vec::new();
                    source.by_ref().take(131072).read_until(b'\n', &mut buf)?;
                    ensure!(buf.last() == Some(&b'\n'), "truncated admission");
                    let buf = infer_backend::Bytes::from(buf);
                    if let Some(conn) = link {
                        for r in 1..peers {
                            conn.send_control_owned(r, 12, buf.clone()).await?;
                        }
                    }
                    buf
                } else {
                    link.context("missing hub")?.control_bytes(0, 12).await?
                };
                if let Some(j) = serde_json::from_slice::<Option<Job>>(&raw)? {
                    ensure!(
                        j.count > 0
                            && j.count < capacity
                            && !j.input.is_empty()
                            && j.input.len() <= capacity - j.count
                            && j.input.iter().all(|&id| id < self.plan.spec.vocab),
                        "invalid admission"
                    );
                    wait_for_admission(self).await?;
                    capacity -= j.count + j.input.len();
                    self.prepare_cpu_kv(self.plan.spec.context - capacity)?;
                    queue.push_back(jobs.len());
                    jobs.push(Sequence::new(self, &j.input, j.count)?);
                } else {
                    break;
                }
            }
            // Refill free slots at each token boundary. Keep one cache per sequence.
            // Reserve a lane per active sequence first. Fill spare slots with
            // adjacent prefill positions, keeping each KV chain contiguous.
            // Prefer independent windows over extra positions of one sequence.
            // An explicit prefill chunk still takes precedence.
            let chunk = req
                .prefill_chunk
                .unwrap_or(if req.pipeline_depth > 1 && queue.len() > 1 {
                    1
                } else {
                    window
                });
            if req.prefill_chunk.is_some() && queue.len() > admission {
                // Reserve one decode lane when the ready prefix is all prefill.
                if let Some(at) = queue
                    .iter()
                    .position(|&i| jobs[i].pos + 1 == jobs[i].tokens.len())
                {
                    if at >= admission {
                        queue.swap(admission - 1, at);
                    }
                }
            }
            let mut spare = window.saturating_sub(queue.len());
            for &i in queue.iter().take(admission) {
                let job = &jobs[i];
                let extra = spare.min(chunk - 1).min(job.tokens.len() - job.pos - 1);
                spare -= extra;
                for pos in job.pos..=job.pos + extra {
                    micro.push(Work {
                        seq: i,
                        token: job.tokens[pos],
                        pos,
                        predict: pos + 1 == job.tokens.len(),
                        draft: false,
                        activation: vec![],
                        selected: None,
                        mapped: None,
                    });
                }
            }
            if req.speculate && micro.len() == 1 {
                let i = micro[0].seq;
                let job = &jobs[i];
                if job.output.len() + 1 < job.limit {
                    if let Some(token) = job.draft() {
                        proposed += 1;
                        micro.push(Work {
                            seq: i,
                            token,
                            pos: job.pos + 1,
                            predict: true,
                            draft: true,
                            activation: vec![],
                            selected: None,
                            mapped: None,
                        });
                    }
                }
            }
            // Hub relays with 3+ ranks forward one token at a time. Waiting for
            // the next lane at a downstream rank would stall that relay.
            timing.capture.select(req.profile_position, &micro, &jobs);
            let local_start = timing.compute + timing.gpu_wait;
            let scheduled = req.paired && window > 1 && (direct || peers <= 2) && !hybrid;
            // Independent rows can share a resident batch. Adjacent CUDA
            // prefill positions take one ordered decoder node each so TCP
            // sends and returns can still overlap with later positions.
            let mut depth = req.pipeline_depth.min(micro.len());
            let mut resident =
                self.can_schedule_resident(&micro, scheduled, req.trace_position, depth);
            if !resident && self.cuda_chain && scheduled && req.trace_position.is_none() {
                ensure!(micro.len() <= 4, "shared CUDA prefill exceeds window");
                depth = micro.len();
                resident = true;
            }
            ensure!(
                resident || micro.len() <= window,
                "incompatible pipeline window"
            );
            // A single Vulkan tensor lane also needs the deferred projection
            // handles produced by the DAG. Preserve the serial trace reference.
            let sequence_window = self.plan.sequence_parallel
                && micro.len() > 1
                && micro.iter().all(|work| work.pos < req.input.len());
            let serial = if sequence_window {
                let conn = link.context("missing sequence-parallel peer")?;
                self.sequence_prefill(conn, tick, &mut micro, &mut jobs[0].caches, &mut timing)
                    .await?;
                &mut micro[..0]
            } else if head_only && rank == 1 {
                &mut micro[..0]
            } else if self.tensor_chain && micro.len() == 1 && req.trace_position.is_none() {
                self.select_trace(micro[0].pos, begin, false);
                let work = &mut micro[0];
                self.tensor_window(
                    work,
                    &mut jobs[work.seq].caches,
                    tick,
                    link.context("missing tensor peer")?,
                    &mut timing,
                )
                .await?;
                &mut micro[..0]
            } else if state_sequences > 0
                || (scheduled && !self.cuda_chain)
                || resident
                || (self.gpu_reduction && req.trace_position.is_none() && micro.len() == 1)
            {
                self.select_trace(micro[0].pos, begin, false);
                self.run_window(
                    &mut micro,
                    &mut jobs,
                    tick,
                    if head_only { None } else { link },
                    &mut timing,
                    resident.then_some(depth),
                )
                .await?;
                &mut micro[..0]
            } else {
                &mut micro[..]
            };
            for (j, work) in serial.iter_mut().enumerate() {
                let jobs_capacity = jobs[work.seq].reserved;
                let caches = &mut jobs[work.seq].caches;
                let id = work.token;
                let pos = work.pos;
                self.select_trace(pos, begin, req.trace_position == Some(pos));
                let base = ((tick + j) * 16) as u32;
                let t = Instant::now();
                let mut x = std::mem::take(&mut timing.host_rows[j]);
                if !self.cuda_chain && (rank == 0 || self.plan.tensor) {
                    x.resize(dim, 0.);
                    self.embed_into(id, &mut x)?;
                    self.trace.record("embedding", t, 0);
                }
                timing.compute += t.elapsed().as_nanos();
                if self.plan.tensor {
                    let conn = link.context("tensor parallelism requires connected ranks")?;

                    for (l, cache) in caches.iter_mut().enumerate() {
                        self.trace.layer = Some(l);
                        let replicated = self.plan.replicated_attention();
                        let step =
                            1 + (if replicated { 1 } else { 2 }) * ((tick + j) * layers + l) as u32;
                        let t = Instant::now();
                        timing.capture.run("attention", Some(l), j, || {
                            self.attention_part_into(l, &x, cache, pos, &mut attention)
                        })?;
                        timing.compute += t.elapsed().as_nanos();
                        self.trace.record("attention", t, 0);
                        if replicated {
                            add(&mut x, &attention)?;
                        } else {
                            timing
                                .exchange_borrowed(
                                    conn,
                                    &mut self.trace,
                                    step,
                                    &mut x,
                                    None,
                                    &mut attention,
                                )
                                .await?;
                        }
                        let t = Instant::now();
                        timing
                            .capture
                            .run("ffn", Some(l), j, || self.ffn_into(l, &x, &mut ffn))?;
                        timing.compute += t.elapsed().as_nanos();
                        self.trace.record("ffn", t, 0);
                        timing
                            .exchange_borrowed(
                                conn,
                                &mut self.trace,
                                step + u32::from(!replicated),
                                &mut x,
                                None,
                                &mut ffn,
                            )
                            .await?;
                        timing.steps += 1;
                    }
                    work.activation = x;
                    continue;
                }
                if hybrid {
                    let conn = link.as_ref().context("hybrid needs peers")?;
                    if rank == 0 {
                        let t = Instant::now();
                        timing.capture.run("attention", Some(0), j, || {
                            self.attention(0, &mut x, &mut caches[0], pos)
                        })?;
                        timing.compute += t.elapsed().as_nanos();
                    }
                    let t = Instant::now();
                    if rank == 0 {
                        conn.send(base + 1, shape, &x).await?;
                        timing.tcp_borrowed_tx += (peers - 1) as u64;
                    } else {
                        x.resize(dim, 0.);
                        conn.receive_into(0, base + 1, shape, &mut x, None).await?;
                    }
                    timing.network += t.elapsed().as_nanos();
                    let t = Instant::now();
                    timing
                        .capture
                        .run("ffn", Some(0), j, || self.ffn_into(0, &x, &mut ffn))?;
                    timing.compute += t.elapsed().as_nanos();
                    let t = Instant::now();
                    if rank == 0 {
                        add(&mut ffn, &x)?;
                        std::mem::swap(&mut x, &mut ffn);
                        for r in 1..peers {
                            conn.receive_into(r, base + 2, shape, &mut ffn, None)
                                .await?;
                            add(&mut x, &ffn)?;
                        }
                    } else {
                        conn.send_to(0, base + 2, shape, &ffn).await?;
                        timing.tcp_borrowed_tx += 1;
                    }
                    timing.reduce += 1;
                    timing.network += t.elapsed().as_nanos();
                }
                if rank != 0 {
                    let t = Instant::now();
                    x.resize(dim, 0.);
                    x = self
                        .trace
                        .receive_into(
                            link.unwrap(),
                            if direct { rank - 1 } else { 0 },
                            base + 3,
                            shape,
                            x,
                            None,
                        )
                        .await?;
                    timing.network += t.elapsed().as_nanos();
                }
                let t = Instant::now();
                let start = self.plan.cuts[rank].max(usize::from(hybrid));
                let end = self.plan.cuts[rank + 1];
                if self.cuda_chain {
                    work.selected = timing.capture.run("decoder", None, j, || {
                        self.run_cuda_row(id, pos, jobs_capacity, caches, &mut x, work.predict)
                    })?;
                    for cache in &mut caches[start..end] {
                        cache.cursor += 1;
                    }
                    timing.resident_layers += (end - start) as u64;
                    timing.resident_nodes += 1;
                    timing.resident_tokens += u64::from(work.selected.is_some());
                    timing.resident_readbacks +=
                        u64::from(work.selected.is_some() || self.cuda_handoff(work.predict));
                    self.trace.record("cuda_decoder", t, 0);
                } else {
                    for (l, cache) in caches.iter_mut().enumerate().take(end).skip(start) {
                        self.trace.layer = Some(l);
                        let attn = self.trace.start();
                        timing.capture.run("attention", Some(l), j, || {
                            self.attention(l, &mut x, cache, pos)
                        })?;
                        if let Some(t) = attn {
                            self.trace.record("attention", t, 0);
                        }
                        let ffn_start = self.trace.start();
                        timing
                            .capture
                            .run("ffn", Some(l), j, || self.ffn_into(l, &x, &mut ffn))?;
                        add(&mut x, &ffn)?;
                        if let Some(t) = ffn_start {
                            self.trace.record("ffn", t, 0);
                        }
                    }
                }
                timing.steps += (end - start) as u64;
                timing.compute += t.elapsed().as_nanos();
                if let Some(conn) = link.filter(|_| !head_only) {
                    let t = Instant::now();
                    let (peer, step) = if rank == 0 || (direct && rank + 1 < peers) {
                        (rank + 1, base + 3)
                    } else {
                        (0, base + 4)
                    };
                    conn.send_to(peer, step, shape, &x).await?;
                    timing.tcp_borrowed_tx += 1;
                    self.trace.layer = None;
                    self.trace.record("send", t, dim * 4);
                    timing.network += t.elapsed().as_nanos();
                }
                work.activation = x;
            }
            // Resident DAGs receive direct pipeline returns alongside later sends.
            if head_only && micro[0].predict {
                let conn = link.context("missing vocabulary peer")?;
                let start = Instant::now();
                let step = (tick * 16 + 3) as u32;
                let work = &mut micro[0];
                if rank == 0 {
                    if let Some(slot) = &work.mapped {
                        let row = slot.read();
                        conn.send_to(1, step, shape, row.as_ref().as_ref()).await?;
                    } else {
                        conn.send_to(1, step, shape, &work.activation).await?;
                    }
                    timing.tcp_borrowed_tx += 1;
                } else {
                    work.activation = std::mem::take(&mut timing.host_rows[0]);
                    work.activation.resize(dim, 0.);
                    conn.receive_into(0, step, shape, &mut work.activation, None)
                        .await?;
                }
                timing.network += start.elapsed().as_nanos();
            }
            if !head_only && rank == 0 && !self.plan.tensor && !(resident && (direct || peers == 2))
            {
                if let Some(conn) = &link {
                    let t = Instant::now();
                    for (j, work) in micro.iter_mut().enumerate() {
                        let base = ((tick + j) * 16) as u32;
                        for r in (if direct { peers - 1 } else { 1 })..peers {
                            if r + 1 < peers && !conn.compact() && self.trace.start().is_none() {
                                conn.relay_f32(r, r + 1, base + 4, base + 3, shape).await?;
                                timing.tcp_owned_tx += 1;
                                continue;
                            }
                            let mut buffer = std::mem::take(&mut work.activation);
                            if buffer.is_empty() {
                                buffer = std::mem::take(&mut timing.host_rows[j]);
                            }
                            buffer.resize(dim, 0.);
                            work.activation = self
                                .trace
                                .receive_into(conn, r, base + 4, shape, buffer, None)
                                .await?;
                            if r + 1 < peers {
                                conn.send_to(r + 1, base + 3, shape, &work.activation)
                                    .await?;
                                timing.tcp_borrowed_tx += 1;
                            }
                        }
                    }
                    timing.network += t.elapsed().as_nanos();
                }
            }
            if self.plan.thermal && req.trace_position.is_none() {
                let pos = micro.iter().map(|w| w.pos).max().unwrap();
                monitor.observe(
                    micro.len(),
                    pos,
                    micro.iter().all(|w| w.predict && !w.draft),
                    timing.compute + timing.gpu_wait - local_start,
                );
            }
            self.workers
                .as_ref()
                .unwrap()
                .set_performance_cores(monitor.performance_cores());
            // Only the hub needs the returned activation for token selection.
            // Recycle leaf receive rows once every send has completed.
            if !head_only && rank != 0 && !self.plan.tensor {
                for (buf, w) in timing.host_rows.iter_mut().zip(&mut micro) {
                    if !w.activation.is_empty() {
                        *buf = std::mem::take(&mut w.activation);
                    }
                }
            }
            let confirmed =
                if req.window_ack && micro.len() > 1 && micro.iter().all(|w| w.predict && !w.draft)
                {
                    let scope: arrayvec::ArrayVec<_, 16> =
                        micro.iter().map(|w| [w.seq as u32, w.pos as u32]).collect();
                    let start = Instant::now();
                    let choices = if rank == 0 {
                        let sample = timing.capture.sample();
                        let result = infer_backend::profile::scope(sample.as_ref(), || {
                            self.select_window(&micro)
                        })?;
                        if let Some(s) = sample {
                            timing.capture.record(
                                s,
                                "logits_window",
                                None,
                                &(0..micro.len()).collect::<Vec<_>>(),
                                0,
                            );
                        }
                        Some(result)
                    } else {
                        None
                    };
                    timing.compute += start.elapsed().as_nanos();
                    let start = Instant::now();
                    let conn = link.context("missing window link")?;
                    let mut ids = [0; 16];
                    tokio::time::timeout(
                        Duration::from_secs(30),
                        conn.agree_window_into(
                            (tick + 1) as u32,
                            &scope,
                            choices.as_ref().map(|rows| rows.as_slice()),
                            self.plan.spec.vocab as u32,
                            &mut ids[..scope.len()],
                        ),
                    )
                    .await
                    .context("window ACK timeout")??;
                    timing.sync += start.elapsed().as_nanos();
                    timing.ack_windows += 1;
                    Some(ids)
                } else {
                    None
                };
            let mut micro = micro.drain(..).peekable();
            let mut prefetched = None;
            let window_start = tick;
            while let Some(work) = micro.next() {
                let lane = tick - window_start;
                tick += 1;
                let job = &mut jobs[work.seq];
                if work.draft {
                    if job.done || job.tokens.get(work.pos) != Some(&work.token) {
                        // Discard a rejected lookahead on every rank before the next step.
                        for cache in &mut job.caches {
                            cache.truncate(job.pos);
                        }
                        if !work.activation.is_empty() {
                            timing.host_rows[lane] = work.activation;
                        }
                        continue;
                    }
                    accepted += 1;
                }
                job.pos += 1;
                if self.plan.prefix_cache
                    && work.seq == 0
                    && work.pos + 1 == req.input.len()
                    && req.input.len() > 1
                {
                    next_prefix = Some(Prefix::capture(&req.input, job)?);
                }
                if !work.predict {
                    if !work.activation.is_empty() {
                        timing.host_rows[lane] = work.activation;
                    }
                    continue;
                }

                let t = Instant::now();
                let first =
                    work.seq == 0 && job.output.is_empty() && req.batch.is_empty() && !req.live;
                if first {
                    prefill = Some(t.duration_since(begin).as_nanos());
                }
                self.trace.layer = None;
                let shard = self.plan.vocab_shards.as_deref();
                let selects = rank == 0 || shard.is_some();
                let candidate = if confirmed.is_some() {
                    None
                } else if let Some(id) = work.selected {
                    Some((id, 0.))
                } else if let Some((value, ns, elapsed)) = prefetched.take() {
                    self.gpu_ns += ns;
                    timing.compute += elapsed;
                    Some(value)
                } else if selects {
                    Some(timing.capture.run("logits", None, lane, || {
                        if let Some(slot) = &work.mapped {
                            let view = slot.read();
                            self.select_token(view.as_ref().as_ref())
                        } else {
                            self.select_token(&work.activation)
                        }
                    })?)
                } else {
                    None
                };
                if !work.activation.is_empty() {
                    timing.host_rows[lane] = work.activation;
                }
                let scope = [work.seq as u32, work.pos as u32];
                let choice = if head_only {
                    None
                } else if let Some(mode) = self.plan.vocab_shards.as_deref() {
                    selection::choose(
                        link.context("missing tensor peer")?,
                        source,
                        mode,
                        [tick as u32, scope[0], scope[1]],
                        self.plan.spec.vocab as u32,
                        candidate.context("missing candidate")?,
                    )
                    .await?
                } else {
                    candidate.map(|(id, _)| id)
                };
                let selection = t.elapsed().as_nanos();
                if first && rank == 0 {
                    first_selection = Some(selection);
                }
                timing.compute += selection;
                let t = Instant::now();
                let id = if let Some(cut) = self.plan.head_cut {
                    tokio::time::timeout(
                        Duration::from_secs(30),
                        selection::agree_head(
                            link.context("missing head peer")?,
                            [tick as u32, scope[0], scope[1]],
                            self.plan.spec.vocab as u32,
                            cut as u32,
                            candidate.context("missing head candidate")?,
                        ),
                    )
                    .await
                    .context("head ACK timeout")?? as usize
                } else if let Some(ids) = &confirmed {
                    ids[lane] as usize
                } else if let Some(conn) = &link {
                    sealed = req.scoped
                        && !req.live
                        && !req.speculate
                        && req.batch.is_empty()
                        && job.output.len() + 1 == job.limit
                        && micro.peek().is_none();
                    let agreement = tokio::time::timeout(
                        Duration::from_secs(30),
                        conn.agree_and_seal(
                            tick as u32,
                            choice,
                            self.plan.spec.vocab as u32,
                            req.scoped.then_some(scope),
                            sealed,
                        ),
                    );
                    // Only immutable independent logits can pass the ACK barrier.
                    // KV mutation, publication and admission stay behind it.
                    if let Some(next) = micro.peek_mut().filter(|w| {
                        req.scoped
                            && selects
                            && w.seq != work.seq
                            && w.predict
                            && !w.draft
                            && w.selected.is_none()
                    }) {
                        let input = std::mem::take(&mut next.activation);
                        let mapped = next.mapped.take();
                        let sample = timing.capture.sample();
                        let compute =
                            self.workers
                                .as_ref()
                                .unwrap()
                                .select(input, mapped, sample.clone());
                        let (ack, result) = tokio::join!(agreement, compute);
                        let id = ack.context("token ACK timeout")??;
                        let (value, ns, elapsed, input) = result?;
                        if let Some(s) = sample {
                            timing.capture.record(s, "logits", None, &[lane + 1], 0);
                        }
                        next.activation = input;
                        prefetched = Some((value, ns, elapsed));
                        id as usize
                    } else {
                        agreement.await.context("token ACK timeout")?? as usize
                    }
                } else {
                    choice.unwrap() as usize
                };
                if link.is_some() {
                    self.trace.record("token_sync", t, 0);
                }
                let sync = t.elapsed().as_nanos();
                if first {
                    first_sync = Some(if link.is_some() { sync } else { 0 });
                }
                timing.sync += sync;
                if id != self.plan.spec.eos {
                    job.tokens.push(id);
                    job.output.push(id);
                    if rank == 0 {
                        let ns = begin.elapsed().as_nanos();
                        if track_wait {
                            let boundary = (ns, timing.network + timing.sync, timing.all_reduce);
                            first_wait.get_or_insert(boundary);
                            last_wait = Some(boundary);
                        }
                        println!("{{\"token\":{id},\"seq\":{},\"ns\":{ns}}}", work.seq);
                    }
                }
                job.done = id == self.plan.spec.eos || job.output.len() == job.limit;
                if job.done {
                    if let Some(Transfer::Export { id: transfer }) = &req.handoff {
                        if id != self.plan.spec.eos {
                            exported =
                                self.export_kv(transfer, manifest, &req.input, id, &job.caches)?;
                        }
                    }
                    job.caches.clear();
                    if state_sequences > 0 {
                        self.ane
                            .as_ref()
                            .context("missing Core ML engine")?
                            .lock()
                            .unwrap()
                            .release_sequence(work.seq)?;
                    }
                    if req.live && req.scoped {
                        capacity += std::mem::take(&mut job.reserved);
                        // A live epoch may recycle its context many times. Keep the
                        // final control frame bounded independently of token count.
                        let digest = hex::encode(Sha256::digest(serde_json::to_vec(&job.output)?));
                        job.tokens = Vec::new();
                        let count = job.output.len();
                        job.output = Vec::new();
                        job.receipt = Some(digest.clone());
                        if rank == 0 {
                            println!(
                                "{}",
                                json!({"finished":work.seq,"epoch":req.epoch,"count":count,"receipt":digest,"eos":id==self.plan.spec.eos})
                            );
                        }
                    }
                }
            }
            if req.prefill_chunk.is_some() && queue.len() > admission {
                queue.rotate_left(admission);
            }
            queue.retain(|&i| !jobs[i].done);
        }
        self.trace.fit_report()?;
        let mut generated = jobs.into_iter().map(|job| match job.receipt {
            Some(digest) => json!(digest),
            None => json!(job.output),
        });
        let first = generated.next().unwrap();
        let rest = generated.collect::<Vec<_>>();
        let kv = self.page_stats();
        let host = self.host_pool.stats();
        let page_bytes = 8 * self.plan.local_kv(rank) * (dim / self.plan.spec.heads);
        let report = |after: infer_backend::PageStats, before: infer_backend::PageStats| {
            json!({
                "live":after.live,"peak_session":after.peak,"peak_live_bytes":after.peak*page_bytes as u64,
                "allocations":after.allocations-before.allocations,"reused":after.reused-before.reused,
                "alloc_ns":after.alloc_ns-before.alloc_ns,"page_bytes":page_bytes,"tail_waste_bytes":0
            })
        };
        let mut tcp = (0, 0);
        if let Some(conn) = link {
            if !sealed {
                conn.seal().await?;
            }
            tcp = conn.tcp_bytes();
            tcp = (tcp.0 - before.0, tcp.1 - before.1);
        }
        let pipeline = json!({
            "depth": req.pipeline_depth,
            "peak_windows": timing.pipeline_peak,
            "rounds": timing.pipeline_rounds,
            "peak_phases": timing.pipeline_concurrent,
        });
        let mut report = json!({"complete":first,"batch":rest,"proposed":proposed,"accepted":accepted,"epoch":req.epoch,"rank":rank,"forward_ns":timing.compute,
            "thermal":self.plan.thermal.then(||monitor.report()),"effective_window":window,
            "prefill_ns":prefill,"first_selection_ns":first_selection,"first_sync_ns":first_sync,
            "pipeline":pipeline,
            "gpu_ahb_windows":timing.ahb_windows,"tcp_owned_tx":timing.tcp_owned_tx,
            "gpu_shared_slots":timing.shared_slots,"gpu_shared_rx":timing.shared_rx,"gpu_shared_tx":timing.shared_tx,
            "dag_resident_nodes":timing.resident_nodes,
            "gpu_resident_tokens":timing.resident_tokens,"gpu_resident_layers":timing.resident_layers,"gpu_resident_readbacks":timing.resident_readbacks,
            "gpu_attention_batches":timing.attention_batches,"gpu_attention_rows":timing.attention_rows,
            "gpu_ffn_batches":timing.gpu_batches,"gpu_ffn_rows":timing.batched_rows,
            "kv_gpu_pages":report(kv,kv_before),"kv_host_pages":report(host,host_before),
            "cpu_jobs":timing.cpu_jobs,"peak_lanes":timing.peak_lanes,"scheduled":timing.scheduled,"deferred":timing.deferred,"gpu_wait_ns":timing.gpu_wait,
            "trace":self.trace,"gpu_dispatch_ns":self.gpu_ns,"transfer_wait_ns":timing.network,"token_sync_ns":timing.sync,
            "tcp_bytes":tcp,"layers":timing.steps,"reduce":timing.reduce,"all_reduce":timing.all_reduce});
        if let Some(link) = link {
            if let (Some(start), Some(end)) = (rdma_before, link.rdma_bytes()) {
                report["rdma_bytes"] = json!([end[0] - start[0], end[1] - start[1]]);
                report["data_transport"] = json!(link.data_transport());
                if self.plan.rdma_direct && !self.plan.sequence_parallel {
                    let (_, directions) = link
                        .rdma_observations()
                        .next()
                        .context("missing RDMA completion")?;
                    let (span, gpu_at, verbs_at) = timing
                        .verified_rdma_completion(rank == 0, directions[usize::from(rank != 0)])?;
                    report["rdma_gpu"] = json!({
                        "completions": timing.rdma_gpu_completions,
                        "allocation": span.allocation, "offset": span.offset,
                        "bytes": span.bytes, "step": span.step,
                        "gpu_completion_ns": gpu_at.duration_since(begin).as_nanos(),
                        "verbs_completion_ns": verbs_at.duration_since(begin).as_nanos()
                    });
                }
                let edges: Vec<_> = link
                    .rdma_observations()
                    .map(|(peer, observations)| {
                        let [tx, rx] = observations.map(|row| {
                            json!({
                                "completions":row.completions,"host_copy_bytes":row.host_copy_bytes,
                                "last_shared_span":row.last_shared_span.map(|span| json!({
                                    "allocation":span.allocation,"offset":span.offset,
                                    "bytes":span.bytes,"step":span.step
                                }))
                            })
                        });
                        json!({"peer":peer,"tx":tx,"rx":rx})
                    })
                    .collect();
                if edges.len() == 1 {
                    report["rdma_observations"] = edges.into_iter().next().unwrap();
                } else {
                    report["rdma_edges"] = json!(edges);
                }
            }
            let [fp32, fp16, bf16, int8, bytes, raw, int4] = link.activation_stats();
            report["activation_tx"] = json!({"fp32":fp32,"fp16":fp16,"bf16":bf16,"int8":int8,"int4":int4,"bytes":bytes,"fp32_bytes":raw});
        }
        if let (Some((begin, base, rounds)), Some((end, wait, count))) = (first_wait, last_wait) {
            if end > begin && wait >= base && wait - base <= end - begin {
                report["decode_transport"] = json!({"span_ns":end-begin,"coordinator_wait_ns":wait-base,
                    "sum_rounds":count-rounds,"clock":"coordinator"});
            }
        }
        let metal4 = self.plan.metal4_ml_bundle.is_some();
        report["ane_jobs"] = json!(if metal4 { 0 } else { timing.ane_jobs });
        if !metal4 && self.ane.is_some() {
            report["metal_ane_host_overlap_windows"] = json!(timing.ane_overlap_windows);
            report["ane_state_sequences"] = json!(self.ane_state_sequences);
        }
        if metal4 {
            report["metal4_ml_jobs"] = json!(timing.ane_jobs);
        }
        if let (Some(before), Some(engine)) = (ane_before, &self.ane) {
            let after = engine.lock().unwrap().stats();
            report[if metal4 {
                "metal4_ml_bridge"
            } else {
                "ane_bridge"
            }] = json!({
                "rows":after.rows-before.rows,"input_bytes":after.input_bytes-before.input_bytes,
                "output_bytes":after.output_bytes-before.output_bytes,"elapsed_ns":after.bridge_ns-before.bridge_ns,
                "prediction_ns":after.prediction_ns-before.prediction_ns,
                "helper_repacked_bytes":after.repacked_bytes-before.repacked_bytes
            });
        }
        report["sequence_parallel_rows"] = json!(timing.sequence_parallel_rows);
        report["sequence_parallel_gpu_projections"] =
            json!(timing.sequence_parallel_gpu_projections);
        report["sequence_parallel_dma_exchanges"] = json!(timing.sequence_parallel_dma_exchanges);
        report["sequence_parallel_gpu_gathers"] = json!(timing.sequence_parallel_gpu_gathers);
        report["sequence_parallel_gpu_residual_merges"] =
            json!(timing.sequence_parallel_gpu_residual_merges);
        report["sequence_parallel_int8_attention"] = json!(timing.sequence_parallel_int8_attention);
        report["sequence_parallel_int8_ffn"] = json!(timing.sequence_parallel_int8_ffn);
        report["sequence_parallel_ffn_batches"] = json!(timing.sequence_parallel_ffn_batches);
        report["sequence_parallel_ffn_batched_rows"] =
            json!(timing.sequence_parallel_ffn_batched_rows);
        report["sequence_parallel_ffn_mapped_bytes"] =
            json!(timing.sequence_parallel_ffn_mapped_bytes);
        report["sequence_parallel_ane_rows"] = json!(timing.sequence_parallel_ane_rows);
        report["tcp_borrowed_tx"] = json!(timing.tcp_borrowed_tx);
        report["replicated_attention"] = json!(self.plan.replicated_attention());
        report["ack_with_seal"] = json!(sealed);
        report["ack_windows"] = json!(timing.ack_windows);
        report["tensor_rx_early"] = json!(timing.tensor_rx_early);
        report["tensor_resident_layers"] = json!(timing.tensor_layers);
        report["gpu_reductions"] = json!(timing.gpu_reductions);
        report["gpu_ahb_reductions"] = json!(timing.ahb_reductions);
        if let Some(pos) = req.profile_position {
            report["operator_profile"] = timing.capture.report(pos);
        }
        if req.handoff.is_some() {
            report["kv_imported_tokens"] = json!(imported);
            report["kv_exported_layers"] = json!(exported);
        }
        if self.plan.prefix_cache {
            report["prefix_hit_tokens"] = json!(prefix_hit);
            report["prefix_cached_tokens"] =
                json!(next_prefix.as_ref().map_or(0, |p| p.tokens.len()));
            self.prefix = next_prefix;
        }
        std::mem::swap(&mut timing.host_rows, &mut self.host_rows);
        Ok(report)
    }
}
async fn reports(
    link: Option<&MatrixLink>,
    rank: usize,
    tag: u32,
    local: serde_json::Value,
) -> Result<()> {
    let mut rows = vec![local];
    if let Some(conn) = link {
        if rank > 0 {
            return conn
                .send_control_owned(0, tag, serde_json::to_vec(&rows[0])?.into())
                .await;
        }
        for peer in 1..conn.transfer_plan().peers.len() {
            let row: serde_json::Value =
                serde_json::from_slice(&conn.control_bytes(peer, tag).await?)?;
            ensure!(row["rank"] == peer, "wrong stage");
            rows.push(row);
        }
    }
    println!("{}", json!({"stages":rows}));
    Ok(())
}

fn convert() -> Result<()> {
    let mut src = io::stdin().lock();
    let mut out = io::stdout().lock();
    loop {
        let mut b = [0; 12];
        if src.read(&mut b[..1])? == 0 {
            return Ok(());
        }
        src.read_exact(&mut b[1..])?;
        let mut v = b
            .chunks_exact(4)
            .map(|x| u32::from_le_bytes(x.try_into().unwrap()));
        let (from, to, n) = (
            v.next().unwrap(),
            v.next().unwrap(),
            v.next().unwrap() as usize,
        );
        ensure!(
            n > 0 && n <= 4194304 && matches!(from, 0 | 1 | 30),
            "invalid conversion block"
        );
        let mut data = vec![0; packed::stride(from, n)?];
        src.read_exact(&mut data)?;
        let mut floats = vec![0.; n];
        packed::unpack(from, &data, &mut floats)?;
        out.write_all(&packed::pack(to, &floats)?)?;
        out.flush()?;
    }
}

fn probe(backend: &str, dim: usize, kind: u32) -> Result<()> {
    ensure!((1..=16384).contains(&dim), "invalid width");
    let (mut d, _, _) = infer_device::Device::logged(backend)?.into_parts();
    let w = vec![0.001; dim * 256];
    let x = vec![1.; dim];
    let gpu = !d.name().starts_with("cpu:");
    let slot = if gpu {
        if matches!(kind, 8 | 12 | 14) {
            let bytes = packed::pack(kind, &w)?;
            Some(d.pin_quant(&bytes, dim, kind, false)?)
        } else {
            Some(d.pin_rows(&w, dim)?)
        }
    } else {
        None
    };
    let mut times = vec![];
    for _ in 0..9 {
        let t = Instant::now();
        let y = match slot {
            Some(s) => d.matvec(s, &x)?,
            None => w.chunks_exact(dim).map(|r| infer_cpu::dot(r, &x)).collect(),
        };
        std::hint::black_box(y);
        times.push(t.elapsed().as_nanos());
    }
    times.sort();
    println!(
        "{}",
        json!({"ns":times[4],"backend":d.name(),"driver":d.driver()})
    );
    Ok(())
}
#[tokio::main(worker_threads = 2)]
async fn main() -> Result<()> {
    let a: Vec<String> = env::args().skip(1).collect();
    match a.first().map(String::as_str) {
        Some("pack") => return convert(),
        Some("identity") if a.len() == 2 => {
            let (d, _, _) = infer_device::Device::logged(&a[1])?.into_parts();
            println!(
                "{}",
                json!({"backend":d.name(),"driver":d.driver(),
                       "recommended_working_set_bytes":d.recommended_working_set_bytes(),
                       "thunderbolt_compiled":infer_transport::thunderbolt_compiled()})
            );
            return Ok(());
        }
        Some("probe") if (3..=4).contains(&a.len()) => {
            return probe(
                &a[1],
                a[2].parse()?,
                a.get(3).map(|s| s.parse()).transpose()?.unwrap_or(0),
            );
        }
        Some("serve") if a.len() == 6 => {}
        Some("admit-rdma") if a.len() == 4 => {}
        _ => anyhow::bail!(
            "expected serve DIR INDEX SHA BACKEND BUDGET, admit-rdma DIR INDEX SHA, probe or pack"
        ),
    }
    let dir = Path::new(&a[1]);
    let rank: usize = a[2].parse()?;
    let mut raw = vec![];
    fs::File::open(dir.join("plan.json"))?
        .take(4 << 20)
        .read_to_end(&mut raw)?;
    let hash: [u8; 32] = Sha256::digest(&raw).into();
    ensure!(hex::encode(hash) == a[3], "manifest mismatch");
    let plan: Plan = serde_json::from_slice(&raw)?;
    if a[0] == "admit-rdma" {
        plan.check(rank)?;
        let links = plan.rdma_links(rank);
        ensure!(
            !links.is_empty(),
            "no Thunderbolt ports assigned to rank {rank}"
        );
        for (peer, port) in links {
            infer_transport::admit_thunderbolt_port(port, plan.activation_capacity())
                .with_context(|| format!("Thunderbolt rank {rank} to rank {peer} on {port}"))?;
        }
        return Ok(());
    }
    let n = plan.weights.len();
    let mut stage = Stage::load(
        plan,
        rank,
        &a[4],
        fs::File::open(dir.join(format!("{rank}.bin")))?,
        a[5].parse()?,
    )?;
    ensure!(
        !stage.plan.sequence_dma() || stage.sequence_resident_window(2),
        "sequence DMA requires resident Metal attention and FFN on both ranks"
    );
    stage.prepare_compute()?;
    let mut monitor = thermal::Monitor::new(&stage.name(), stage.plan.thermal);
    let pem = if n > 1 {
        fs::read(dir.join(format!("{rank}.pem")))?
    } else {
        vec![]
    };
    let mut link = if n > 1 {
        let run = Sha256::new().chain_update(hash).finalize();
        let tp = TransferPlan {
            run_id: RunId::try_from(&run[..16])?,
            epoch: Epoch::new(1)?,
            rank: rank as u32,
            plan_hash: hash,
            peers: (1..=n)
                .map(|i| NodeId::try_from(&[i as u8; 16][..]))
                .collect::<Result<_, _>>()?,
            payload_bytes: stage.plan.activation_capacity() as u64,
            timeout_ms: 30000,
        };
        let pool = Pool::new(infer_transport::required(&tp)?);
        let paths = &stage.plan.usb_paths;
        let mut hub = stage.plan.hub;
        let mut bind = rank
            .checked_sub(1)
            .and_then(|leaf| stage.plan.mac_ips.get(leaf).copied());
        if !paths.is_empty() {
            ensure!(
                paths.len() == n - 1
                    && hub.ip()
                        == std::net::IpAddr::V4(
                            stage.plan.usb_bridge.map_or(paths[0][0], |pair| pair[1])
                        )
                    && !stage.plan.direct,
                "invalid USB topology"
            );
            let mut seen = std::collections::HashSet::new();
            for ip in paths.iter().chain(stage.plan.usb_bridge.iter()).flatten() {
                ensure!(
                    !ip.is_unspecified() && !ip.is_loopback() && seen.insert(*ip),
                    "ambiguous USB address"
                );
            }
            if rank > 0 {
                hub.set_ip(paths[rank - 1][0].into());
                bind = Some(paths[rank - 1][1]);
            }
        }
        let mut channel = Channel::prepare_bound(
            tp,
            Route {
                hub,
                pins: stage
                    .plan
                    .pins
                    .iter()
                    .map(hex::decode)
                    .collect::<Result<_, _>>()?,
                rounds: 1,
            },
            &pem,
            &pool,
            bind,
        )?;
        if rank == 0 && stage.plan.usb_bridge.is_none() {
            for path in paths.iter().skip(1) {
                channel.add_tether(path[0])?;
            }
        }
        Some(tokio::time::timeout(Duration::from_secs(120), channel.matrix_link()).await??)
    } else {
        None
    };
    for (idx, [host, phone]) in stage.plan.usb_paths.iter().enumerate() {
        let (peer, local, remote) = if rank == 0 {
            if let Some([pc, coordinator]) = &stage.plan.usb_bridge {
                (idx + 1, coordinator, pc)
            } else {
                (idx + 1, host, phone)
            }
        } else if rank == idx + 1 {
            (0, phone, host)
        } else {
            continue;
        };
        let path = link.as_ref().context("missing USB link")?.peer_path(peer)?;
        ensure!(
            path.local == Some((*local).into())
                && path.remote.ip() == std::net::IpAddr::V4(*remote),
            "unexpected USB socket route"
        );
    }
    for (idx, leaf) in stage.plan.mac_ips.iter().enumerate() {
        let peer = idx + 1;
        let (peer, local, remote) = if rank == 0 {
            (peer, stage.plan.hub.ip(), (*leaf).into())
        } else if rank == peer {
            (0, (*leaf).into(), stage.plan.hub.ip())
        } else {
            continue;
        };
        let path = link
            .as_ref()
            .context("missing Mac TCP control link")?
            .peer_path(peer)?;
        ensure!(
            path.local == Some(local) && path.remote.ip() == remote,
            "TCP path does not match the authorized Mac plan"
        );
    }
    if let Some(mode) = &stage.plan.activation {
        ensure!(stage.plan.split.is_empty(), "compact hybrid unsupported");
        link.as_mut()
            .context("missing activation link")?
            .set_activation_mode(mode)?;
    }
    if let Some(bytes) = stage.plan.reduce_block {
        link.as_mut()
            .context("missing reduction link")?
            .set_reduction_block(bytes)?;
    }
    if stage.plan.direct && n >= 3 {
        let link = link.as_mut().context("missing pipeline")?;
        tokio::time::timeout(Duration::from_secs(20), link.pipeline(&pem)).await??;
        if let Some(local) = rank.checked_sub(1).and_then(|i| stage.plan.mac_ips.get(i)) {
            for peer in [rank.checked_sub(1), rank.checked_add(1)]
                .into_iter()
                .flatten()
            {
                if let Some(remote) = peer.checked_sub(1).and_then(|i| stage.plan.mac_ips.get(i)) {
                    let path = link.peer_path(peer)?;
                    ensure!(
                        path.local == Some((*local).into())
                            && path.remote.ip() == std::net::IpAddr::V4(*remote),
                        "TCP pipeline edge does not match the authorized Mac plan"
                    );
                }
            }
        }
    }
    let mut collective = "direct";
    if let Some(algorithm) = stage.plan.collective_algorithm() {
        let connection = link.as_mut().context("missing TCP collective")?;
        tokio::time::timeout(
            Duration::from_secs(20),
            connection.configure_sum(algorithm, &pem),
        )
        .await??;
        collective = connection
            .sum_algorithm()
            .context("missing configured collective")?
            .name();
    }
    let rdma_links = stage.plan.rdma_links(rank);
    if !rdma_links.is_empty() {
        let link = link.as_mut().context("missing Thunderbolt control link")?;
        tokio::time::timeout(Duration::from_secs(30), async {
            for (peer, port) in rdma_links {
                if stage.plan.sequence_dma() {
                    link.enable_sequence_dma(peer, port).await?;
                } else {
                    link.enable_thunderbolt(peer, port, stage.plan.rdma_direct)
                        .await?;
                }
            }
            Ok::<_, anyhow::Error>(())
        })
        .await??;
    }
    tokio::time::timeout(
        Duration::from_secs(30),
        reports(
            link.as_ref(),
            rank,
            1,
            json!({"manifest":a[3],"weights":stage.plan.hashes[rank],"thermal":1,"coord":1,"window_ack":true,"dag_window":4,"pipeline_rows":stage.resident_limit,"paired":true,"profile_version":1,"driver":stage.driver(),"ready":stage.name(),"tensor_chain":stage.tensor_chain,"usb_bound":!stage.plan.usb_paths.is_empty(),"data_transport":link.as_ref().map_or("local", MatrixLink::data_transport),"ane_plan_admitted":stage.ane.is_some() && stage.plan.metal4_ml_bundle.is_none(),"metal4_ml_admitted":stage.ane.is_some() && stage.plan.metal4_ml_bundle.is_some(),"ane_admission_error":stage.ane_admission_error,"activation":stage.plan.activation,"tensor":stage.plan.tensor,"sequence_parallel":stage.plan.sequence_parallel,"collective":collective,"prefix_cache":stage.plan.prefix_cache,"kv_handoff":stage.plan.handoff.is_some(),"rank":rank,"resident_bytes":stage.uploads,"direct":stage.plan.direct && n>=3}),
        ),
    )
    .await??;
    let mut epoch = 0;
    let mut source = io::stdin().lock();
    loop {
        let raw = if rank == 0 {
            let mut buf = vec![];
            if source.by_ref().take(131072).read_until(b'\n', &mut buf)? == 0 {
                if let Some(conn) = link.as_ref() {
                    for peer in 1..n {
                        conn.send_control(peer, 2, &[]).await?;
                    }
                }
                break;
            }
            ensure!(buf.last() == Some(&b'\n'), "truncated request");
            let buf = infer_backend::Bytes::from(buf);
            if let Some(conn) = link.as_ref() {
                for peer in 1..n {
                    conn.send_control_owned(peer, 2, buf.clone()).await?;
                }
            }
            buf
        } else {
            let buf = link.as_ref().unwrap().control_bytes(0, 2).await?;
            if buf.is_empty() {
                break;
            }
            buf
        };
        let req: Request = serde_json::from_slice(&raw)?;
        let spec = &stage.plan.spec;
        ensure!(
            req.epoch == epoch + 1
                && req.count > 0
                && req.count <= spec.context
                && !req.input.is_empty()
                && req.batch.len() < 32
                && req.batch.iter().all(|j| j.count > 0
                    && j.count <= spec.context
                    && !j.input.is_empty()
                    && j.input.iter().all(|&id| id < spec.vocab))
                && req.input.len()
                    + req.count
                    + req
                        .batch
                        .iter()
                        .map(|j| j.input.len() + j.count)
                        .sum::<usize>()
                    <= spec.context
                && req.prefill_chunk.is_none_or(|c| req.scoped
                    && !req.speculate
                    && stage.plan.split.is_empty()
                    && req.window > 1
                    && (1..=req.window).contains(&c))
                && (!req.window_ack
                    || (req.scoped
                        && n >= 2
                        && !stage.plan.tensor
                        && stage.plan.split.is_empty()
                        && !req.speculate
                        && req.trace_position.is_none()))
                && (stage.plan.head_cut.is_none()
                    || (req.window == 1
                        && req.pipeline_depth == 1
                        && !req.speculate
                        && !req.window_ack))
                && (stage.plan.vocab_shards.is_none() || req.scoped)
                && (!req.speculate || (req.window > 1 && stage.plan.split.is_empty()))
                && req.input.iter().all(|&i| i < spec.vocab)
                && (req.pipeline_depth == 1
                    || ((2..=4).contains(&req.pipeline_depth)
                        && req.scoped
                        && req.paired
                        && !req.speculate
                        && req.trace_position.is_none()
                        && req.window > 1
                        && req.window <= stage.resident_limit
                        && !stage.plan.tensor
                        && stage.plan.split.is_empty()
                        && (n == 2 || (n >= 3 && stage.plan.direct))))
                && matches!(req.window, 1 | 2 | 4)
                && (req.window != 4
                    || (req.paired
                        && stage.plan.split.is_empty()
                        && (n <= 2 || stage.plan.direct))),
            "invalid stage request"
        );
        ensure!(
            !stage.plan.rdma_direct
                || stage.plan.sequence_dma()
                || (req.window == 1
                    && req.pipeline_depth == 1
                    && req.batch.is_empty()
                    && !req.live
                    && !req.speculate
                    && req.trace_position.is_none()),
            "direct RDMA requires one untraced sequence and window 1"
        );
        ensure!(
            !stage.plan.sequence_dma()
                || (req.window > 1 && req.prefill_chunk != Some(1) && req.input.len() > 1),
            "sequence DMA requires a prefill window with at least two prompt tokens"
        );
        ensure!(
            stage.plan.collective.is_none() || req.window == 1,
            "alternate collective requires window 1"
        );
        ensure!(
            !stage.plan.sequence_parallel
                || (req.batch.is_empty()
                    && !req.live
                    && !req.speculate
                    && req.trace_position.is_none()
                    && req.profile_position.is_none()),
            "sequence parallel prefill requires one committed, untraced sequence"
        );
        epoch = req.epoch;
        if let Some(conn) = link.as_mut() {
            conn.advance(epoch + 1)?;
        }
        tokio::time::timeout(
            Duration::from_secs(if stage.plan.tensor { 1200 } else { 300 }),
            async {
                wait_for_admission(&mut stage).await?;
                let row = stage
                    .generate(&req, &a[3], &mut source, link.as_ref(), &mut monitor)
                    .await?;
                reports(link.as_ref(), rank, 3, row).await
            },
        )
        .await??;
    }
    if let Some(conn) = link {
        conn.seal().await?;
        conn.verified().await?;
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use infer_transport::{RdmaObservation, SharedSpan};

    #[test]
    fn rejects_wrong_rdma_buffer_range_or_completion_order() {
        let gpu_at = Instant::now();
        let span = SharedSpan {
            allocation: 1,
            offset: 0,
            bytes: 256,
            step: 3,
        };
        let profile = Profile {
            rdma_gpu_completion: Some((span, gpu_at)),
            rdma_gpu_completions: 1,
            ..Profile::default()
        };
        let mut verbs = RdmaObservation {
            completions: 1,
            last_shared_span: Some(span),
            last_completion: Some(gpu_at + Duration::from_millis(1)),
            ..RdmaObservation::default()
        };
        assert!(profile.verified_rdma_completion(true, verbs).is_ok());
        assert!(profile.verified_rdma_completion(false, verbs).is_err());
        verbs.last_shared_span = Some(SharedSpan { offset: 4, ..span });
        assert!(profile.verified_rdma_completion(true, verbs).is_err());
    }
}
