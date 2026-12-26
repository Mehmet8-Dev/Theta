//! Persistent Theta decoder. One request uses one fresh cache and authenticated group.
mod dag;
mod math;
mod pages;
mod selection;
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
    trace_position: Option<usize>,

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
    fn new(input: &[usize], limit: usize, layers: usize) -> Self {
        Self {
            tokens: input.to_vec(),
            reserved: input.len() + limit,
            receipt: None,
            limit,
            pos: 0,
            output: vec![],
            caches: (0..layers)
                .map(|_| Cache::new(input.len() + limit))
                .collect(),
            done: false,
        }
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
}
#[derive(Default)]
struct Profile {
    scheduled: u64,
    resident_layers: u64,
    resident_nodes: u64,
    resident_readbacks: u64,
    resident_tokens: u64,
    shared_slots: [u64; 4],
    shared_rx: u64,
    host_rows: Vec<Vec<f32>>,
    pipeline_peak: usize,
    pipeline_rounds: u64,
    pipeline_concurrent: usize,
    shared_tx: u64,
    ahb_windows: u64,
    quinn_owned_tx: u64,
    gpu_batches: u64,
    attention_batches: u64,
    attention_rows: u64,
    batched_rows: u64,
    cpu_jobs: u64,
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
    ahb_reductions: u64,
    rx: Option<infer_tensor::Arena>,
}
impl Profile {
    // Both ranks send their local contribution before reading the other half.
    // Sum the projections first so the replicated residual is added exactly once.
    async fn exchange(
        &mut self,
        link: &MatrixLink,
        trace: &mut trace::Trace,
        step: u32,
        x: &mut [f32],
        mut part: Vec<f32>,
    ) -> Result<()> {
        let start = Instant::now();
        let peer = 1 - link.transfer_plan().rank as usize;
        let shape = [1, x.len()];
        let bytes = std::mem::size_of_val(x);
        link.send_contribution(peer, step, shape, &mut part).await?;
        trace.record("send", start, bytes);
        let arena = self.rx.as_mut().context("tensor receive arena missing")?;
        let handle = arena.reserve(infer_tensor::Layout::contiguous(&shape)?, 64)?;
        let verified = trace
            .receive_into(
                link,
                peer,
                step,
                shape,
                arena.writer(handle)?,
                link.incremental().then_some(&mut part[..]),
            )
            .await?
            .publish();
        self.network += start.elapsed().as_nanos();
        let start = Instant::now();
        if !link.incremental() {
            add(&mut part, arena.read(verified)?)?;
        }
        arena.release(verified)?;
        add(x, &part)?;
        self.compute += start.elapsed().as_nanos();
        trace.record("reduce", start, 0);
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
        source: &mut impl BufRead,
        link: Option<&MatrixLink>,
        monitor: &mut thermal::Monitor,
    ) -> Result<serde_json::Value> {
        monitor.begin();
        let kv_before = self.page_stats();
        let host_before = self.host_pool.stats();
        let before = link.map(MatrixLink::udp_bytes).unwrap_or_default();
        let mut timing = Profile::default();
        if self.plan.tensor {
            // One outstanding exchange per rank. Allow 15 floats of alignment slack.
            let elements = self.plan.spec.dim + 15;
            timing.rx = Some(infer_tensor::Arena::new(
                &infer_tensor::Pool::new(elements * 4),
                elements,
            )?);
        }
        let layers = self.plan.spec.layers;
        let mut jobs = vec![Sequence::new(&req.input, req.count, layers)];
        jobs.extend(
            req.batch
                .iter()
                .map(|j| Sequence::new(&j.input, j.count, layers)),
        );
        let mut accepted = 0;
        let mut proposed = 0;
        let mut tick = 0usize;
        let rank = self.rank;
        let peers = self.plan.weights.len();
        let direct = self.plan.direct && peers >= 3;
        let dim = self.plan.spec.dim;
        let shape = [1, dim];
        let hybrid = !self.plan.split.is_empty();
        ensure!(
            req.trace_position.is_none()
                || (req.window == 1 && req.batch.is_empty() && !req.live && !hybrid && peers <= 2),
            "trace requires single sequence window 1"
        );
        self.trace = trace::Trace::new(req.trace_position);
        self.gpu_ns = 0;
        let begin = Instant::now();
        let mut prefill = None;
        let mut first_selection = None;
        let mut first_sync = None;
        let window = if hybrid { 1 } else { req.window };
        let admission = window * req.pipeline_depth;
        timing.host_rows.resize_with(admission.max(4), Vec::new);
        let mut queue: std::collections::VecDeque<_> = (0..jobs.len()).collect();
        let mut capacity =
            self.plan.spec.context - jobs.iter().map(|j| j.tokens.len() + j.limit).sum::<usize>();
        while !queue.is_empty() {
            while req.live
                && queue.len() < admission
                && (req.scoped || window == 4 || tick % 4 == 0)
                && jobs.len() < 32
                && capacity >= 2
            {
                let raw = if rank == 0 {
                    println!("{}", json!({"admit":capacity}));
                    let mut buf = Vec::new();
                    source.by_ref().take(131072).read_until(b'\n', &mut buf)?;
                    ensure!(buf.last() == Some(&b'\n'), "truncated admission");
                    if let Some(conn) = link {
                        for r in 1..peers {
                            conn.send_control(r, 12, &buf).await?;
                        }
                    }
                    buf
                } else {
                    link.context("missing hub")?.control(0, 12).await?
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
                    queue.push_back(jobs.len());
                    jobs.push(Sequence::new(&j.input, j.count, layers));
                } else {
                    break;
                }
            }
            // Refill free slots at each token boundary. Keep one cache per sequence.
            let mut micro = Vec::new();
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
                        });
                    }
                }
            }
            // Hub relays with 3+ ranks forward one token at a time. Waiting for
            // the next lane at a downstream rank would stall that relay.
            let local_start = timing.compute + timing.gpu_wait;
            let scheduled = req.paired && window > 1 && (direct || peers <= 2) && !hybrid;
            // Adjacent prefill positions still share a KV cursor and execute
            // on the original graph. Extra windows admit distinct sequences only.
            let depth = req.pipeline_depth.min(micro.len());
            let resident = self.can_schedule_resident(&micro, scheduled, req.trace_position, depth);
            ensure!(
                resident || micro.len() <= window,
                "incompatible pipeline window"
            );
            // A single Vulkan tensor lane also needs the deferred projection
            // handles produced by the DAG. Preserve the serial trace reference.
            let serial = if self.tensor_chain && micro.len() == 1 && req.trace_position.is_none() {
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
            } else if scheduled
                || resident
                || (self.gpu_reduction && req.trace_position.is_none() && micro.len() == 1)
            {
                self.select_trace(micro[0].pos, begin, false);
                self.run_window(
                    &mut micro,
                    &mut jobs,
                    tick,
                    link,
                    &mut timing,
                    resident.then_some(depth),
                )
                .await?;
                &mut micro[..0]
            } else {
                &mut micro[..]
            };
            for (j, work) in serial.iter_mut().enumerate() {
                let caches = &mut jobs[work.seq].caches;
                let id = work.token;
                let pos = work.pos;
                self.select_trace(pos, begin, req.trace_position == Some(pos));
                let base = ((tick + j) * 16) as u32;
                let t = Instant::now();
                let mut x = if rank == 0 || self.plan.tensor {
                    self.embedding(id)?
                } else {
                    vec![]
                };
                timing.compute += t.elapsed().as_nanos();
                if rank == 0 || self.plan.tensor {
                    self.trace.record("embedding", t, 0);
                }
                if self.plan.tensor {
                    let conn = link.context("tensor parallelism requires two ranks")?;

                    for (l, cache) in caches.iter_mut().enumerate() {
                        self.trace.layer = Some(l);
                        let replicated = self.plan.replicated_attention();
                        let step =
                            1 + (if replicated { 1 } else { 2 }) * ((tick + j) * layers + l) as u32;
                        let t = Instant::now();
                        let part = self.attention_part(l, &x, cache, pos)?;
                        timing.compute += t.elapsed().as_nanos();
                        self.trace.record("attention", t, 0);
                        if replicated {
                            add(&mut x, &part)?;
                        } else {
                            timing
                                .exchange(conn, &mut self.trace, step, &mut x, part)
                                .await?;
                        }
                        let t = Instant::now();
                        let part = self.ffn(l, &x)?;
                        timing.compute += t.elapsed().as_nanos();
                        self.trace.record("ffn", t, 0);
                        timing
                            .exchange(
                                conn,
                                &mut self.trace,
                                step + u32::from(!replicated),
                                &mut x,
                                part,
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
                        self.attention(0, &mut x, &mut caches[0], pos)?;
                        timing.compute += t.elapsed().as_nanos();
                    }
                    let t = Instant::now();
                    if rank == 0 {
                        conn.send(base + 1, shape, &x).await?
                    } else {
                        x = conn.receive_from(0, base + 1, shape).await?
                    }
                    timing.network += t.elapsed().as_nanos();
                    let t = Instant::now();
                    let part = self.ffn(0, &x)?;
                    timing.compute += t.elapsed().as_nanos();
                    let t = Instant::now();
                    if rank == 0 {
                        add(&mut x, &part)?;
                        for r in 1..peers {
                            add(&mut x, &conn.receive_from(r, base + 2, shape).await?)?;
                        }
                    } else {
                        conn.send_to(0, base + 2, shape, &part).await?
                    }
                    timing.reduce += 1;
                    timing.network += t.elapsed().as_nanos();
                }
                if rank != 0 {
                    let t = Instant::now();
                    let mut row = std::mem::take(&mut timing.host_rows[j]);
                    row.resize(dim, 0.);
                    x = self
                        .trace
                        .receive_into(
                            link.unwrap(),
                            if direct { rank - 1 } else { 0 },
                            base + 3,
                            shape,
                            row,
                            None,
                        )
                        .await?;
                    timing.network += t.elapsed().as_nanos();
                }
                let t = Instant::now();
                let start = self.plan.cuts[rank].max(usize::from(hybrid));
                let end = self.plan.cuts[rank + 1];
                for (l, cache) in caches.iter_mut().enumerate().take(end).skip(start) {
                    self.trace.layer = Some(l);
                    let attn = self.trace.start();
                    self.attention(l, &mut x, cache, pos)?;
                    if let Some(t) = attn {
                        self.trace.record("attention", t, 0);
                    }
                    let ffn = self.trace.start();
                    let part = self.ffn(l, &x)?;
                    add(&mut x, &part)?;
                    if let Some(t) = ffn {
                        self.trace.record("ffn", t, 0);
                    }
                }
                timing.steps += (end - start) as u64;
                timing.compute += t.elapsed().as_nanos();
                if let Some(conn) = &link {
                    let t = Instant::now();
                    if rank == 0 {
                        conn.send_to(1, base + 3, shape, &x).await?
                    } else if direct && rank + 1 < peers {
                        conn.send_to(rank + 1, base + 3, shape, &x).await?
                    } else {
                        conn.send_to(0, base + 4, shape, &x).await?
                    }
                    self.trace.layer = None;
                    self.trace.record("send", t, dim * 4);
                    timing.network += t.elapsed().as_nanos();
                }
                work.activation = x;
            }
            // Resident DAGs receive direct pipeline returns alongside later sends.
            if rank == 0 && !self.plan.tensor && !(resident && (direct || peers == 2)) {
                if let Some(conn) = &link {
                    let t = Instant::now();
                    for (j, work) in micro.iter_mut().enumerate() {
                        let base = ((tick + j) * 16) as u32;
                        for r in (if direct { peers - 1 } else { 1 })..peers {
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
            // Only the hub needs the returned activation for token selection.
            // Recycle leaf receive rows once every send has completed.
            if rank != 0 && !self.plan.tensor {
                for (buf, w) in timing.host_rows.iter_mut().zip(&mut micro) {
                    if !w.activation.is_empty() {
                        *buf = std::mem::take(&mut w.activation);
                    }
                }
            }
            let mut micro = micro.into_iter().peekable();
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
                        continue;
                    }
                    accepted += 1;
                }
                job.pos += 1;
                if !work.predict {
                    if rank == 0 && link.is_some() && !self.plan.tensor {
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
                let candidate = if let Some(id) = work.selected {
                    Some((id, 0.))
                } else if let Some((value, ns, elapsed)) = prefetched.take() {
                    self.gpu_ns += ns;
                    timing.compute += elapsed;
                    Some(value)
                } else if selects {
                    Some(self.select_token(&work.activation)?)
                } else {
                    None
                };
                if rank == 0 && link.is_some() && !self.plan.tensor && !work.activation.is_empty() {
                    timing.host_rows[lane] = work.activation;
                }
                let scope = [work.seq as u32, work.pos as u32];
                let choice = if let Some(mode) = self.plan.vocab_shards.as_deref() {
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
                let id = if let Some(conn) = &link {
                    let agreement = tokio::time::timeout(
                        Duration::from_secs(30),
                        conn.agree_scoped(
                            tick as u32,
                            choice,
                            self.plan.spec.vocab as u32,
                            req.scoped.then_some(scope),
                        ),
                    );
                    // Only immutable independent logits can pass the ACK barrier.
                    // KV mutation, publication and admission stay behind it.
                    if let Some(next) = micro.peek_mut().filter(|w| {
                        req.scoped && selects && w.seq != work.seq && w.predict && !w.draft
                    }) {
                        let mut worker = self.worker();
                        let input = std::mem::take(&mut next.activation);
                        let compute = tokio::task::spawn_blocking(move || {
                            let start = Instant::now();
                            let value = worker.select_token(&input)?;
                            Ok::<_, anyhow::Error>((
                                value,
                                worker.gpu_ns,
                                start.elapsed().as_nanos(),
                                input,
                            ))
                        });
                        let (ack, result) = tokio::join!(agreement, compute);
                        let id = ack.context("token ACK timeout")??;
                        let (value, ns, elapsed, input) = result??;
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
                        println!(
                            "{}",
                            json!({"token":id,"seq":work.seq,"ns":begin.elapsed().as_nanos()})
                        );
                    }
                }
                job.done = id == self.plan.spec.eos || job.output.len() == job.limit;
                if job.done {
                    job.caches.clear();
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
        let mut udp = (0, 0);
        if let Some(conn) = link {
            conn.seal().await?;
            udp = conn.udp_bytes();
            udp = (udp.0 - before.0, udp.1 - before.1);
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
            "gpu_ahb_windows":timing.ahb_windows,"quinn_owned_tx":timing.quinn_owned_tx,
            "gpu_shared_slots":timing.shared_slots,"gpu_shared_rx":timing.shared_rx,"gpu_shared_tx":timing.shared_tx,
            "dag_resident_nodes":timing.resident_nodes,
            "gpu_resident_tokens":timing.resident_tokens,"gpu_resident_layers":timing.resident_layers,"gpu_resident_readbacks":timing.resident_readbacks,
            "gpu_attention_batches":timing.attention_batches,"gpu_attention_rows":timing.attention_rows,
            "gpu_ffn_batches":timing.gpu_batches,"gpu_ffn_rows":timing.batched_rows,
            "kv_gpu_pages":report(kv,kv_before),"kv_host_pages":report(host,host_before),
            "cpu_jobs":timing.cpu_jobs,"peak_lanes":timing.peak_lanes,"scheduled":timing.scheduled,"deferred":timing.deferred,"gpu_wait_ns":timing.gpu_wait,
            "trace":self.trace,"gpu_dispatch_ns":self.gpu_ns,"transfer_wait_ns":timing.network,"token_sync_ns":timing.sync,
            "udp_bytes":udp,"layers":timing.steps,"reduce":timing.reduce,"all_reduce":timing.all_reduce});
        if let Some(link) = link {
            let [fp32, fp16, bf16, int8, bytes, raw] = link.activation_stats();
            report["activation_tx"] = json!({"fp32":fp32,"fp16":fp16,"bf16":bf16,"int8":int8,"bytes":bytes,"fp32_bytes":raw});
        }
        report["replicated_attention"] = json!(self.plan.replicated_attention());
        report["tensor_resident_layers"] = json!(timing.tensor_layers);
        report["gpu_reductions"] = json!(timing.gpu_reductions);
        report["gpu_ahb_reductions"] = json!(timing.ahb_reductions);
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
                .send_control(0, tag, &serde_json::to_vec(&rows[0])?)
                .await;
        }
        for peer in 1..conn.transfer_plan().peers.len() {
            let row: serde_json::Value = serde_json::from_slice(&conn.control(peer, tag).await?)?;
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
    println!("{}", json!({"ns":times[4],"backend":d.name()}));
    Ok(())
}
#[tokio::main(worker_threads = 2)]
async fn main() -> Result<()> {
    let a: Vec<String> = env::args().skip(1).collect();
    match a.first().map(String::as_str) {
        Some("pack") => return convert(),
        Some("probe") if (3..=4).contains(&a.len()) => {
            return probe(
                &a[1],
                a[2].parse()?,
                a.get(3).map(|s| s.parse()).transpose()?.unwrap_or(0),
            );
        }
        Some("serve") if a.len() == 6 => {}
        _ => anyhow::bail!("expected serve DIR INDEX SHA BACKEND BUDGET, probe or pack"),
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
    let n = plan.weights.len();
    let mut stage = Stage::load(
        plan,
        rank,
        &a[4],
        fs::File::open(dir.join(format!("{rank}.bin")))?,
        a[5].parse()?,
    )?;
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
            payload_bytes: (stage.plan.spec.dim * 4) as u64,
            timeout_ms: 30000,
        };
        let pool = Pool::new(infer_transport::required(&tp)?);
        let channel = Channel::prepare_bound(
            tp,
            Route {
                hub: stage.plan.hub,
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
            stage.plan.usb_peer,
        )?;
        Some(tokio::time::timeout(Duration::from_secs(120), channel.matrix_link()).await??)
    } else {
        None
    };
    if let Some(phone) = stage.plan.usb_peer {
        ensure!(
            n == 2 && !phone.is_unspecified() && !phone.is_loopback(),
            "invalid USB route"
        );
        let expected = if rank == 0 {
            phone.into()
        } else {
            stage.plan.hub.ip()
        };
        link.as_ref()
            .context("missing USB link")?
            .check_peer(1 - rank, expected)?;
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
        tokio::time::timeout(
            Duration::from_secs(20),
            link.as_mut().context("missing pipeline")?.pipeline(&pem),
        )
        .await??;
    }
    tokio::time::timeout(
        Duration::from_secs(30),
        reports(
            link.as_ref(),
            rank,
            1,
            json!({"thermal":1,"coord":1,"dag_window":4,"pipeline_rows":stage.resident_limit,"paired":true,"ready":stage.name(),"tensor_chain":stage.tensor_chain,"usb_bound":stage.plan.usb_peer.is_some(),"activation":stage.plan.activation,"tensor":stage.plan.tensor,"rank":rank,"resident_bytes":stage.uploads,"direct":stage.plan.direct && n>=3}),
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
            if let Some(conn) = link.as_ref() {
                for peer in 1..n {
                    conn.send_control(peer, 2, &buf).await?;
                }
            }
            buf
        } else {
            let buf = link.as_ref().unwrap().control(0, 2).await?;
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
        epoch = req.epoch;
        if let Some(conn) = link.as_mut() {
            conn.advance(epoch + 1)?;
        }
        tokio::time::timeout(
            Duration::from_secs(if stage.plan.tensor { 1200 } else { 300 }),
            async {
                wait_for_admission(&mut stage).await?;
                let row = stage
                    .generate(&req, &mut source, link.as_ref(), &mut monitor)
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
