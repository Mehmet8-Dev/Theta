//! Stage-local dependencies are compiled once. Only counters, the ready queue
//! and owned lane values belong to a window. Wire order is a dependency too.
use super::{
    Cache, MatrixLink, Plan, Profile, Sequence, Stage, Work, add, math::Phase, trace::Trace,
};
use anyhow::{Context, Result, ensure};
use futures_util::{StreamExt, stream::FuturesUnordered};
use infer_backend::Pending;
use std::{
    collections::VecDeque,
    sync::{Arc, Mutex, mpsc},
    thread,
    time::Instant,
};
use tokio::sync::oneshot;

#[derive(Clone, Copy)]
enum Op {
    ResidentInput,
    Decoder,
    Return,
    Embed,
    Receive,
    Norm(Phase),
    Project(Phase),
    Residual,
    Exchange(usize),
    Send,
}
struct Node {
    lane: usize,
    op: Op,
    parents: usize,
    children: Vec<usize>,
    // KV ordering is required only for positions of the same sequence.
    kv_next: Option<usize>,
}
#[derive(Default)]
pub struct Graph {
    nodes: Vec<Node>,
    phases: usize,
}
impl Graph {
    fn push(&mut self, lane: usize, op: Op, dependencies: &[Option<usize>]) -> usize {
        let id = self.nodes.len();
        let mut parents = 0;
        for &prev in dependencies.iter().flatten() {
            self.nodes[prev].children.push(id);
            parents += 1;
        }
        self.nodes.push(Node {
            lane,
            op,
            parents,
            children: vec![],
            kv_next: None,
        });
        id
    }
    pub fn resident(rank: usize, peers: usize, direct: bool, width: usize, depth: usize) -> Self {
        let mut graph = Self::default();
        // One ordered chain per resource. RX(i+1) waits for RX(i), never
        // for its GPU or TX. Serialize decoder use of shared GPU scratch.
        let (mut input, mut decoder, mut tx, mut rx) = (None, None, None, None);
        let span = width.div_ceil(depth);
        for first in (0..width).step_by(span) {
            input = Some(graph.push(first, Op::ResidentInput, &[input]));
            decoder = Some(graph.push(first, Op::Decoder, &[input, decoder]));
            if peers > 1 {
                for lane in first..width.min(first + span) {
                    tx = Some(graph.push(lane, Op::Send, &[decoder, tx]));
                    if rank == 0 && (direct || peers == 2) {
                        rx = Some(graph.push(lane, Op::Return, &[tx, rx]));
                    }
                }
            }
        }
        graph
    }

    pub fn compile(plan: &Plan, rank: usize, width: usize) -> Self {
        let mut graph = Self::default();
        let pipeline = !plan.tensor && plan.weights.len() > 1;
        let mut tail = vec![None; width];
        let mut wire = None;
        for (lane, last) in tail.iter_mut().enumerate() {
            if pipeline && rank != 0 {
                wire = Some(graph.push(lane, Op::Receive, &[wire]));
                *last = wire;
            } else {
                *last = Some(graph.push(lane, Op::Embed, &[]));
            }
        }
        wire = None;
        let layers = if plan.tensor {
            0..plan.spec.layers
        } else {
            plan.cuts[rank]..plan.cuts[rank + 1]
        };
        for phase in layers.flat_map(|l| [Phase::Attention(l), Phase::Ffn(l)]) {
            let exchange =
                plan.tensor && (!plan.replicated_attention() || matches!(phase, Phase::Ffn(_)));
            let mut previous: Option<usize> = None;
            for (lane, last) in tail.iter_mut().enumerate() {
                let norm = graph.push(lane, Op::Norm(phase), &[*last]);
                let project = graph.push(lane, Op::Project(phase), &[Some(norm)]);
                if matches!(phase, Phase::Attention(_)) {
                    if let Some(prev) = previous {
                        graph.nodes[prev].kv_next = Some(project);
                    }
                    previous = Some(project);
                }
                *last = Some(if exchange {
                    let id = graph.push(lane, Op::Exchange(graph.phases), &[Some(project), wire]);
                    wire = Some(id);
                    id
                } else {
                    graph.push(lane, Op::Residual, &[Some(project)])
                });
            }
            graph.phases += usize::from(exchange);
        }
        if pipeline {
            for (lane, last) in tail.into_iter().enumerate() {
                wire = Some(graph.push(lane, Op::Send, &[last, wire]));
            }
        }
        graph
    }
}

struct Run<'a> {
    graph: &'a Graph,
    pending: Vec<usize>,
    ready: VecDeque<usize>,
    shared: [bool; 4],
    left: usize,
}
impl<'a> Run<'a> {
    fn new(graph: &'a Graph, shared: [bool; 4]) -> Self {
        let mut pending: Vec<_> = graph.nodes.iter().map(|n| n.parents).collect();
        for node in &graph.nodes {
            if let Some(next) = node.kv_next {
                if shared[node.lane] {
                    pending[next] += 1;
                }
            }
        }
        let ready = pending
            .iter()
            .enumerate()
            .filter_map(|(i, &n)| (n == 0).then_some(i))
            .collect();
        Self {
            graph,
            pending,
            ready,
            shared,
            left: graph.nodes.len(),
        }
    }
    fn take(&mut self) -> Option<usize> {
        let id = self.ready.pop_front()?;
        self.pending[id] = usize::MAX;
        Some(id)
    }
    fn finish(&mut self, id: usize) -> Result<()> {
        ensure!(
            self.pending.get(id) == Some(&usize::MAX),
            "stale DAG completion"
        );
        self.pending[id] = usize::MAX - 1;
        self.left -= 1;
        let node = &self.graph.nodes[id];
        let kv = node.kv_next.filter(|_| self.shared[node.lane]);
        for next in node.children.iter().copied().chain(kv) {
            self.pending[next] -= 1;
            if self.pending[next] == 0 {
                self.ready.push_back(next);
            }
        }
        Ok(())
    }
}

// Each lane owns at most one queued or running job. CPU workers share
// immutable matrices. The single GPU submitter preserves queue write order.
type Job = Box<dyn FnOnce(&mut Stage) + Send>;
struct Queue {
    sender: Option<mpsc::SyncSender<Job>>,
    threads: Vec<thread::JoinHandle<()>>,
}
impl Queue {
    fn new(stage: &Stage, name: &str, count: usize) -> Result<Self> {
        let (tx, rx) = mpsc::sync_channel::<Job>(4);
        let rx = Arc::new(Mutex::new(rx));
        let mut queue = Self {
            sender: Some(tx),
            threads: vec![],
        };
        for i in 0..count {
            let rx = rx.clone();
            let mut worker = stage.worker();
            queue.threads.push(
                thread::Builder::new()
                    .name(format!("theta-{name}-{i}"))
                    .spawn(move || {
                        loop {
                            let job = rx.lock().unwrap().recv();
                            let Ok(job) = job else { break };
                            job(&mut worker);
                        }
                    })?,
            );
        }
        Ok(queue)
    }
    fn submit<T: Send + 'static>(
        &self,
        job: impl FnOnce(&mut Stage) -> Result<T> + Send + 'static,
    ) -> Result<oneshot::Receiver<Result<T>>> {
        let (tx, rx) = oneshot::channel();
        self.sender
            .as_ref()
            .unwrap()
            .try_send(Box::new(move |stage| {
                if !tx.is_closed() {
                    let _ = tx.send(job(stage));
                }
            }))
            .map_err(|_| anyhow::anyhow!("stage queue unavailable"))?;
        Ok(rx)
    }
}
impl Drop for Queue {
    fn drop(&mut self) {
        self.sender.take();
        for worker in self.threads.drain(..) {
            let _ = worker.join();
        }
    }
}
pub struct Workers {
    cpu: Queue,
    gpu: Option<Queue>,
}
impl Workers {
    fn new(stage: &Stage) -> Result<Self> {
        Ok(Self {
            cpu: Queue::new(stage, "cpu", 2)?,
            gpu: stage
                .gpu
                .then(|| Queue::new(stage, "submit", 1))
                .transpose()?,
        })
    }
}
// A resident node takes ownership of each sequence's cache vector, never its
// contents by copy. Only successful completion publishes the new cursors.
pub(super) struct ResidentRow {
    token: usize,
    pub(super) pos: usize,
    pub(super) capacity: usize,
    pub(super) x: Vec<f32>,
    pub(super) caches: Vec<Cache>,
}
struct Resident {
    rows: Vec<ResidentRow>,
    input: Option<Box<dyn infer_backend::DecoderInput>>,
    predict: bool,
    pending: Option<infer_backend::DecoderOutput>,
    result: Option<infer_backend::DecoderResult>,
}

impl Resident {
    fn embed(&mut self, stage: &Stage) -> Result<()> {
        let dim = stage.plan.spec.dim;
        if let Some(slot) = &mut self.input {
            let mut mapping = slot.write();
            let data = mapping.as_mut().as_mut();
            ensure!(data.len() == self.rows.len() * dim, "invalid mapped window");
            for (row, dst) in self.rows.iter().zip(data.chunks_exact_mut(dim)) {
                stage.embed_into(row.token, dst)?;
            }
        } else {
            for row in &mut self.rows {
                row.x = stage.embedding(row.token)?;
            }
        }
        Ok(())
    }

    async fn receive(
        &mut self,
        window: &Window<'_>,
        first: usize,
        timing: &mut Profile,
    ) -> Result<()> {
        let dim = window.dim;
        let conn = window.link.context("missing pipeline")?;
        let peer = if window.direct { window.rank - 1 } else { 0 };
        let mut mapping = self.input.as_mut().map(|slot| slot.write());
        for (lane, row) in self.rows.iter_mut().enumerate() {
            let dst = if let Some(view) = &mut mapping {
                timing.shared_rx += 1;
                view.as_mut()
                    .as_mut()
                    .get_mut(lane * dim..(lane + 1) * dim)
                    .context("invalid mapped window")?
            } else {
                row.x.resize(dim, 0.);
                row.x.as_mut_slice()
            };
            conn.receive_into(
                peer,
                ((window.tick + first + lane) * 16 + 3) as u32,
                [1, dim],
                dst,
                None,
            )
            .await?;
        }
        Ok(())
    }

    fn publish(
        mut self,
        window: &Window<'_>,
        micro: &mut [Work],
        jobs: &mut [Sequence],
        lanes: &mut [Lane],
        timing: &mut Profile,
        layers: std::ops::Range<usize>,
    ) -> Result<()> {
        use infer_backend::DecoderResult;
        let width = micro.len();
        let dim = window.dim;
        match self.result.take().context("missing resident completion")? {
            DecoderResult::Mapped(slot) => {
                #[cfg(target_endian = "little")]
                if window.link.is_some() {
                    let bytes = slot.into_bytes();
                    let stride = dim * 4;
                    ensure!(bytes.len() == width * stride, "invalid mapped batch");
                    for (i, lane) in lanes.iter_mut().take(width).enumerate() {
                        lane.owned = Some(bytes.slice(i * stride..(i + 1) * stride));
                    }
                } else {
                    Self::read_mapped(&*slot, dim, micro, lanes, false)?;
                }
                #[cfg(target_endian = "big")]
                {
                    Self::read_mapped(&*slot, dim, micro, lanes, window.link.is_some())?;
                }
            }
            DecoderResult::Activations(rows) => {
                ensure!(rows.len() == width, "incomplete resident window");
                for (lane, x) in lanes.iter_mut().zip(rows) {
                    lane.x = x;
                }
            }
            DecoderResult::Tokens(ids) => {
                ensure!(
                    window.link.is_none() && ids.len() == width,
                    "unexpected resident tokens"
                );
                timing.resident_tokens += width as u64;
                for (work, id) in micro.iter_mut().zip(ids) {
                    work.selected = Some(id);
                }
            }
        }
        let steps = (layers.len() * width) as u64;
        timing.steps += steps;
        timing.resident_layers += steps;
        timing.resident_readbacks += 1;
        timing.peak_lanes = timing.peak_lanes.max(width);
        timing.scheduled += 2 * steps;
        timing.deferred += 2 * steps;
        if width > 1 {
            timing.attention_batches += layers.len() as u64;
            timing.attention_rows += steps;
            timing.gpu_batches += layers.len() as u64;
            timing.batched_rows += steps;
        }
        for (work, mut row) in micro.iter().zip(self.rows) {
            for cache in &mut row.caches[layers.clone()] {
                cache.cursor += 1;
            }
            jobs[work.seq].caches = row.caches;
        }
        Ok(())
    }

    fn read_mapped(
        slot: &dyn infer_backend::DecoderRead,
        dim: usize,
        micro: &[Work],
        lanes: &mut [Lane],
        send: bool,
    ) -> Result<()> {
        let view = slot.read();
        let data = view.as_ref().as_ref();
        ensure!(
            data.len() == micro.len() * dim && data.iter().all(|v| v.is_finite()),
            "invalid mapped output"
        );
        for ((work, lane), row) in micro.iter().zip(lanes).zip(data.chunks_exact(dim)) {
            if send || work.predict {
                lane.x.extend_from_slice(row);
            }
        }
        Ok(())
    }
}

#[derive(Default)]
struct Lane {
    local: Option<infer_backend::ReductionRow>,
    #[cfg(target_endian = "little")]
    owned: Option<infer_backend::Bytes>,
    x: Vec<f32>,
    part: Vec<f32>,
    cache: Option<Cache>,
}
#[derive(Default)]
struct Output {
    resident: Option<Box<Resident>>,
    lane: Lane,
    batch: Vec<(usize, Lane)>,
    projection: Option<Pending>,
    timing: Profile,
    gpu_ns: u128,
}
impl Output {
    fn compute(mut self, stage: &mut Stage, op: Op, token: usize, pos: usize) -> Result<Self> {
        let start = Instant::now();
        let data = &mut self.lane;
        stage.gpu_ns = 0;
        match op {
            Op::ResidentInput => self
                .resident
                .as_mut()
                .context("missing input")?
                .embed(stage)?,
            Op::Decoder => {
                let batch = self.resident.as_mut().context("missing batch")?;
                batch.pending = Some(stage.submit_resident(
                    &mut batch.rows,
                    batch.predict,
                    batch.input.take(),
                )?);
                stage.gpu_ns = start.elapsed().as_nanos();
            }
            Op::Embed => data.x = stage.embedding(token)?,
            Op::Norm(phase) => data.part = stage.normalize(phase, &data.x)?,
            Op::Project(phase) => {
                let rows = self.batch.len() + 1;
                self.projection = Some(match phase {
                    Phase::Attention(l) if rows > 1 => {
                        self.timing.attention_batches = 1;
                        self.timing.attention_rows = rows as u64;
                        let inputs = std::iter::once(data)
                            .chain(self.batch.iter_mut().map(|(_, lane)| lane))
                            .map(|lane| {
                                Ok((
                                    lane.part.as_slice(),
                                    lane.cache.as_mut().context("missing batch KV")?,
                                ))
                            })
                            .collect::<Result<Vec<_>>>()?;
                        stage.attention_batch(l, inputs)?
                    }
                    Phase::Attention(l) => stage.attention_projection(
                        l,
                        &data.part,
                        data.cache.as_mut().context("missing KV")?,
                        pos,
                        true,
                    )?,
                    Phase::Ffn(l) => {
                        if rows > 1 {
                            for (_, other) in &self.batch {
                                data.part.extend_from_slice(&other.part);
                            }
                            self.timing.gpu_batches = 1;
                            self.timing.batched_rows = rows as u64;
                        }
                        stage.ffn_projection(l, &data.part, true)?
                    }
                });
                self.timing.scheduled = rows as u64;
                self.timing.steps = rows as u64 * u64::from(matches!(phase, Phase::Ffn(_)));
            }
            Op::Residual => {
                data.local = None;
                add(&mut data.x, &data.part)?;
            }
            _ => anyhow::bail!("network operation on compute queue"),
        }
        self.gpu_ns = stage.gpu_ns;
        self.timing.compute = start.elapsed().as_nanos();
        Ok(self)
    }
}

struct Window<'a> {
    workers: &'a Workers,
    link: Option<&'a MatrixLink>,
    rank: usize,
    peers: usize,
    direct: bool,
    dim: usize,
    tick: usize,
    phases: usize,
}
impl Window<'_> {
    async fn reduce(
        &self,
        step: u32,
        local: infer_backend::ReductionRow,
        out: &mut Output,
    ) -> Result<()> {
        let link = self.link.context("missing tensor peer")?;
        ensure!(
            !link.incremental() && self.peers == 2,
            "incompatible reduction"
        );
        let queue = self.workers.gpu.as_ref().context("missing submit queue")?;
        let peer = 1 - self.rank;
        let shape = [1, self.dim];
        let start = Instant::now();
        // Reserve on a worker. Mapping can block, so keep the network executor free.
        let admission = self.workers.cpu.submit(|stage| stage.reduction_input())?;
        let rounded = link
            .send_contribution(peer, step, shape, &mut out.lane.part)
            .await?;
        let mirror = rounded.then(|| std::mem::take(&mut out.lane.part));
        let mut remote = admission.await.context("RX worker stopped")??;
        let hardware = remote.hardware_buffer();
        {
            let mut view = remote.write();
            // receive_into checks step, epoch, chunk order, finite values and FIN.
            // On any error the private lease drops without publishing a residual.
            link.receive_into(peer, step, shape, view.as_mut().as_mut(), None)
                .await?;
        }
        out.timing.network += start.elapsed().as_nanos();
        let residual = std::mem::take(&mut out.lane.x);
        let (mut residual, pending, elapsed) = queue
            .submit(move |stage| {
                let start = Instant::now();
                let pending =
                    stage.submit_reduction(local, remote, &residual, mirror.as_deref())?;
                Ok((residual, pending, start.elapsed().as_nanos()))
            })?
            .await
            .context("reduction submitter stopped")??;
        out.gpu_ns += elapsed;
        out.timing.compute += elapsed;
        let wait = Instant::now();
        let infer_backend::DecoderResult::Mapped(result) = pending.await? else {
            anyhow::bail!("expected mapped reduction result");
        };
        out.timing.gpu_wait += wait.elapsed().as_nanos();
        let view = result.read();
        let values = view.as_ref().as_ref();
        ensure!(
            values.len() == residual.len() && values.iter().all(|v| v.is_finite()),
            "invalid GPU reduction"
        );
        residual.copy_from_slice(values);
        out.lane.x = residual;
        out.timing.all_reduce = 1;
        out.timing.gpu_reductions = 1;
        out.timing.ahb_reductions = u64::from(hardware);
        Ok(())
    }

    async fn execute(
        &self,
        id: usize,
        node: &Node,
        mut out: Output,
        token: usize,
        pos: usize,
    ) -> Result<(usize, Output)> {
        let op = node.op;
        let index = self.tick + node.lane;
        let base = (index * 16) as u32;
        let shape = [1, self.dim];
        if matches!(op, Op::ResidentInput) {
            // Backpressure is an event, not a scheduler-wide wait. In particular
            // a pending send can still release the slot that this input needs.
            let batch = out.resident.as_mut().context("missing resident batch")?;
            let rows = batch.rows.len();
            batch.input = tokio::time::timeout(std::time::Duration::from_secs(30), async {
                use super::math::Activation;
                loop {
                    let admission = self
                        .workers
                        .cpu
                        .submit(move |stage| stage.activation_input(rows))?
                        .await
                        .context("activation worker stopped")??;
                    match admission {
                        Activation::Ready(slot) => return Ok::<_, anyhow::Error>(slot),
                        Activation::Wait(notification) => notification.await,
                    }
                }
            })
            .await
            .context("activation admission timed out")??;
            if let Some(slot) = &batch.input {
                out.timing.shared_slots[slot.index()] += 1;
                out.timing.ahb_windows += u64::from(slot.hardware_buffer());
            }
        }
        let start = Instant::now();
        match op {
            Op::ResidentInput if self.rank != 0 => {
                out.resident
                    .as_mut()
                    .context("missing input")?
                    .receive(self, node.lane, &mut out.timing)
                    .await?;
                out.timing.network = start.elapsed().as_nanos();
            }
            Op::Receive | Op::Return => {
                let (peer, step) = match op {
                    Op::Return => (self.peers - 1, base + 4),
                    _ => (if self.direct { self.rank - 1 } else { 0 }, base + 3),
                };
                out.lane.x.resize(self.dim, 0.);
                self.link
                    .context("missing pipeline")?
                    .receive_into(peer, step, shape, &mut out.lane.x, None)
                    .await?;
                out.timing.network = start.elapsed().as_nanos();
            }
            Op::Send => {
                let (peer, step) = if self.rank == 0 || (self.direct && self.rank + 1 < self.peers)
                {
                    (self.rank + 1, base + 3)
                } else {
                    (0, base + 4)
                };
                let conn = self.link.context("missing pipeline")?;
                #[cfg(target_endian = "little")]
                if let Some(bytes) = out.lane.owned.take() {
                    conn.send_owned(peer, step, shape, bytes).await?;
                    out.timing.shared_tx = 1;
                    out.timing.quinn_owned_tx = 1;
                } else {
                    conn.send_to(peer, step, shape, &out.lane.x).await?;
                }
                #[cfg(target_endian = "big")]
                conn.send_to(peer, step, shape, &out.lane.x).await?;
                out.timing.network = start.elapsed().as_nanos();
            }
            Op::Exchange(phase) => {
                let step = 1 + (index * self.phases + phase) as u32;
                if let Some(local) = out.lane.local.take() {
                    self.reduce(step, local, &mut out).await?;
                } else {
                    out.timing
                        .exchange(
                            self.link.context("missing reduction")?,
                            &mut Trace::default(),
                            step,
                            &mut out.lane.x,
                            std::mem::take(&mut out.lane.part),
                        )
                        .await?;
                }
            }
            _ => {
                let gpu = matches!(op, Op::Project(_) | Op::Decoder) && self.workers.gpu.is_some();
                let queue = if gpu {
                    self.workers.gpu.as_ref().unwrap()
                } else {
                    &self.workers.cpu
                };
                out = queue
                    .submit(move |stage| out.compute(stage, op, token, pos))?
                    .await
                    .context("stage worker stopped")??;
                out.timing.cpu_jobs = u64::from(!gpu);
                if let Some(batch) = out.resident.as_mut() {
                    if let Some(pending) = batch.pending.take() {
                        let wait = Instant::now();
                        batch.result = Some(pending.await?);
                        out.timing.gpu_wait = wait.elapsed().as_nanos();
                    }
                }
                if let Some(result) = out.projection.take() {
                    let deferred = !matches!(result, Pending::Ready(_));
                    let wait = Instant::now();
                    let result = if let Pending::Tensor(ready) = result {
                        let (values, rows) = ready.await?;
                        ensure!(
                            rows.len() == 1 + out.batch.len(),
                            "wrong reduction row count"
                        );
                        let lanes = std::iter::once(&mut out.lane)
                            .chain(out.batch.iter_mut().map(|(_, lane)| lane));
                        for (lane, row) in lanes.zip(rows) {
                            lane.local = Some(row);
                        }
                        values
                    } else {
                        result.complete().await?
                    };
                    ensure!(
                        result.len() == self.dim * (1 + out.batch.len()),
                        "invalid projection width"
                    );
                    if out.batch.is_empty() {
                        out.lane.part = result;
                    } else {
                        out.lane.part.truncate(self.dim);
                        out.lane.part.copy_from_slice(&result[..self.dim]);
                        for ((_, lane), values) in out
                            .batch
                            .iter_mut()
                            .zip(result[self.dim..].chunks_exact(self.dim))
                        {
                            lane.part.copy_from_slice(values);
                        }
                    }
                    if deferred {
                        out.timing.gpu_wait = wait.elapsed().as_nanos();
                        out.timing.deferred = out.timing.scheduled;
                    }
                }
            }
        }
        Ok((id, out))
    }
}

impl Stage {
    pub(super) fn can_schedule_resident(
        &self,
        micro: &[Work],
        scheduled: bool,
        trace: Option<usize>,
        depth: usize,
    ) -> bool {
        depth > 0
            && micro.len().div_ceil(depth) <= self.resident_limit
            && trace.is_none()
            && (scheduled || micro.len() == 1)
            && micro
                .iter()
                .enumerate()
                .all(|(i, w)| micro[..i].iter().all(|prev| prev.seq != w.seq))
    }

    // Single-lane specialization of the DAG. Merge the previous verified
    // exchange into the next decoder submission, without mapping the residual.
    pub(super) async fn tensor_window(
        &mut self,
        work: &mut Work,
        caches: &mut [Cache],
        tick: usize,
        link: &MatrixLink,
        timing: &mut Profile,
    ) -> Result<()> {
        use infer_backend::{TensorInput, TensorResult};
        let peer = 1 - self.rank;
        let width = self.plan.spec.dim;
        let layers = self.plan.spec.layers;
        ensure!(caches.len() == layers, "invalid tensor cache count");
        let mut input = TensorInput::Start(self.embedding(work.token)?);
        timing.peak_lanes = timing.peak_lanes.max(1);
        for layer in 0..=layers {
            let start = Instant::now();
            let pending =
                self.tensor_step(layer, work.pos, &mut caches[layer.min(layers - 1)], input)?;
            let elapsed = start.elapsed().as_nanos();
            timing.compute += elapsed;
            self.gpu_ns += elapsed;
            let wait = Instant::now();
            let result = pending.await?;
            timing.gpu_wait += wait.elapsed().as_nanos();
            match result {
                TensorResult::Complete(x) => {
                    ensure!(
                        layer == layers && x.len() == width,
                        "incomplete tensor sequence"
                    );
                    for cache in caches {
                        cache.cursor += 1;
                    }
                    work.activation = x;
                    timing.resident_readbacks += 1;
                    return Ok(());
                }
                TensorResult::Contribution { state, tag, data } => {
                    ensure!(layer < layers, "extra tensor contribution");
                    let step = 1 + (tick * layers + layer) as u32;
                    let start = Instant::now();
                    link.send_encoded(peer, step, width, tag, data).await?;
                    let mut rx = self.reduction_input()?;
                    let tag = {
                        let mut view = rx.write();
                        link.receive_encoded(peer, step, view.as_mut().as_mut())
                            .await?
                    };
                    timing.network += start.elapsed().as_nanos();
                    timing.ahb_reductions += u64::from(rx.hardware_buffer());
                    timing.gpu_reductions += 1;
                    timing.all_reduce += 1;
                    timing.tensor_layers += 1;
                    timing.steps += 1;
                    timing.resident_layers += 1;
                    timing.resident_nodes += 1;
                    timing.scheduled += 2;
                    timing.deferred += 2;
                    input = TensorInput::Continue {
                        state,
                        peer: rx,
                        tag,
                    };
                }
            }
        }
        anyhow::bail!("missing tensor output")
    }

    pub(super) async fn run_window(
        &mut self,
        micro: &mut [Work],
        jobs: &mut [Sequence],
        tick: usize,
        link: Option<&MatrixLink>,
        timing: &mut Profile,
        resident_depth: Option<usize>,
    ) -> Result<()> {
        let width = micro.len();
        let resident = resident_depth.is_some();
        let depth = resident_depth.unwrap_or(1);
        ensure!(
            (1..=4).contains(&depth) && (1..=4 * depth).contains(&width),
            "invalid DAG width"
        );
        if self.workers.is_none() {
            self.workers = Some(Workers::new(self)?);
        }
        let graph = if resident {
            self.resident_graphs[depth - 1]
                .get(width - 1)
                .context("unsupported resident width")?
        } else {
            &self.graphs[width - 1]
        };
        let span = width.div_ceil(depth);
        let mut batches: [Option<Box<Resident>>; 4] = Default::default();
        if resident {
            if width > span {
                timing.pipeline_rounds += 1;
            }
            for (index, chunk) in micro.chunks(span).enumerate() {
                let rows = chunk
                    .iter()
                    .enumerate()
                    .map(|(lane, work)| {
                        let job = &mut jobs[work.seq];
                        ResidentRow {
                            token: work.token,
                            pos: work.pos,
                            capacity: job.reserved,
                            caches: std::mem::take(&mut job.caches),
                            x: if self.rank != 0 {
                                std::mem::take(&mut timing.host_rows[index * span + lane])
                            } else {
                                Vec::new()
                            },
                        }
                    })
                    .collect();
                batches[index] = Some(Box::new(Resident {
                    rows,
                    input: None,
                    predict: chunk.iter().all(|w| w.predict),
                    pending: None,
                    result: None,
                }));
            }
        }
        let window = Window {
            workers: self.workers.as_ref().unwrap(),
            link,
            rank: self.rank,
            peers: self.plan.weights.len(),
            direct: self.plan.direct && self.plan.weights.len() >= 3,
            dim: self.plan.spec.dim,
            tick,
            phases: graph.phases,
        };
        let mut shared = [false; 4];
        if !resident {
            for (i, pair) in micro.windows(2).enumerate() {
                shared[i] = pair[0].seq == pair[1].seq;
            }
        }
        let mut run = Run::new(graph, shared);
        let mut lanes: Vec<Lane> = (0..width).map(|_| Lane::default()).collect();
        let mut active_windows = 0usize;
        if !resident && self.rank != 0 && !self.plan.tensor {
            for (lane, buf) in lanes.iter_mut().zip(&mut timing.host_rows).take(width) {
                lane.x = std::mem::take(buf);
            }
        }
        let mut events = FuturesUnordered::new();
        // A join spans the entire window. Never wait on a later token
        // that depends on this phase's own KV write.
        let independent = !shared.iter().any(|&v| v);
        let mut waiting = Vec::with_capacity(width);
        let mut waiting_layer = None;
        while run.left != 0 {
            while let Some(id) = run.take() {
                let node = &graph.nodes[id];
                let work = &micro[node.lane];
                let mut out = Output {
                    lane: std::mem::take(&mut lanes[node.lane]),
                    ..Default::default()
                };
                match node.op {
                    Op::ResidentInput | Op::Decoder => {
                        if matches!(node.op, Op::ResidentInput) {
                            active_windows += 1;
                            timing.pipeline_peak = timing.pipeline_peak.max(active_windows);
                        }
                        out.resident = batches[node.lane / span].take();
                    }
                    Op::Return if out.lane.x.is_empty() => {
                        out.lane.x = std::mem::take(&mut timing.host_rows[node.lane])
                    }
                    Op::Project(phase) => {
                        let limit = match phase {
                            Phase::Attention(l) => {
                                let cache = std::mem::take(&mut jobs[work.seq].caches[l]);
                                ensure!(cache.cursor == work.pos, "stale attention lane");
                                out.lane.cache = Some(cache);
                                if independent {
                                    self.batch_limits[l].0
                                } else {
                                    1
                                }
                            }
                            Phase::Ffn(l) => self.batch_limits[l].1,
                        };
                        if width > 1 && limit >= width {
                            ensure!(
                                *waiting_layer.get_or_insert(phase) == phase,
                                "incompatible projection phases"
                            );
                            if waiting.len() + 1 < width {
                                waiting.push((id, out.lane));
                                continue;
                            }
                            out.batch = std::mem::take(&mut waiting);
                            waiting_layer = None;
                        }
                    }
                    Op::Exchange(_) => out.timing.rx = timing.rx.take(),
                    _ => {}
                }
                events.push(window.execute(id, node, out, work.token, work.pos));
            }
            timing.peak_lanes = timing.peak_lanes.max(events.len());
            if resident && width > span {
                timing.pipeline_concurrent = timing.pipeline_concurrent.max(events.len());
            }
            let (id, mut out) = events.next().await.context("cyclic stage dependencies")??;
            let node = &graph.nodes[id];
            if resident
                && ((node.lane + 1) % span == 0 || node.lane + 1 == width)
                && (matches!(node.op, Op::Return)
                    || (self.rank != 0 && matches!(node.op, Op::Send)))
            {
                active_windows -= 1;
            }
            if let Some(done) = out.resident.take() {
                if matches!(node.op, Op::Decoder) {
                    let range = node.lane..node.lane + done.rows.len();
                    done.publish(
                        &window,
                        &mut micro[range.clone()],
                        jobs,
                        &mut lanes[range],
                        timing,
                        self.plan.cuts[self.rank]..self.plan.cuts[self.rank + 1],
                    )?;
                    timing.resident_nodes += 1;
                    // The decoder produced all lanes, including the node's own.
                    out.lane = std::mem::take(&mut lanes[node.lane]);
                } else {
                    batches[node.lane / span] = Some(done);
                }
            }
            if let Op::Project(Phase::Attention(l)) = node.op {
                jobs[micro[node.lane].seq].caches[l] =
                    out.lane.cache.take().context("lost KV state")?;
            }
            for (other, mut lane) in out.batch {
                let target = &graph.nodes[other];
                if let Op::Project(Phase::Attention(l)) = target.op {
                    jobs[micro[target.lane].seq].caches[l] =
                        lane.cache.take().context("lost batch KV")?;
                }
                lanes[target.lane] = lane;
                run.finish(other)?;
            }
            lanes[node.lane] = out.lane;
            let t = out.timing;
            if t.rx.is_some() {
                timing.rx = t.rx;
            }
            timing.network += t.network;
            for (total, used) in timing.shared_slots.iter_mut().zip(t.shared_slots) {
                *total += used;
            }
            timing.ahb_windows += t.ahb_windows;
            timing.shared_rx += t.shared_rx;
            timing.shared_tx += t.shared_tx;
            timing.quinn_owned_tx += t.quinn_owned_tx;
            timing.all_reduce += t.all_reduce;
            timing.gpu_reductions += t.gpu_reductions;
            timing.ahb_reductions += t.ahb_reductions;
            timing.steps += t.steps;
            timing.compute += t.compute;
            timing.cpu_jobs += t.cpu_jobs;
            timing.attention_batches += t.attention_batches;
            timing.attention_rows += t.attention_rows;
            timing.gpu_batches += t.gpu_batches;
            timing.batched_rows += t.batched_rows;
            timing.scheduled += t.scheduled;
            timing.deferred += t.deferred;
            timing.gpu_wait += t.gpu_wait;
            self.gpu_ns += out.gpu_ns;
            run.finish(id)?;
        }
        for (work, lane) in micro.iter_mut().zip(lanes) {
            work.activation = lane.x;
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn stalled_tx_does_not_block_next_decoder_or_input() -> Result<()> {
        // Downstream rank, four windows, two lanes per window. Hold TX0
        // pending while RX2 and GPU1 complete independently.
        let graph = Graph::resident(1, 2, false, 8, 4);
        let mut run = Run::new(&graph, [false; 4]);
        let first = run.take().unwrap();
        run.finish(first)?;
        let decoder0 = run.take().unwrap();
        let rx1 = run.take().unwrap();
        assert!(matches!(graph.nodes[decoder0].op, Op::Decoder));
        assert!(matches!(graph.nodes[rx1].op, Op::ResidentInput));
        run.finish(decoder0)?;
        run.finish(rx1)?;
        let tx0 = run.take().unwrap();
        let decoder1 = run.take().unwrap();
        let rx2 = run.take().unwrap();
        assert!(matches!(graph.nodes[tx0].op, Op::Send));
        assert!(matches!(graph.nodes[decoder1].op, Op::Decoder));
        assert!(matches!(graph.nodes[rx2].op, Op::ResidentInput));
        assert_eq!(
            [tx0, decoder1, rx2].map(|id| graph.nodes[id].lane),
            [0, 2, 4]
        );
        run.finish(rx2)?;
        run.finish(decoder1)?;
        while let Some(id) = run.take() {
            assert!(!matches!(graph.nodes[id].op, Op::Send));
            run.finish(id)?;
        }
        run.finish(tx0)?;
        for lane in 1..8 {
            let id = run.take().unwrap();
            assert!(matches!(graph.nodes[id].op, Op::Send));
            assert_eq!(graph.nodes[id].lane, lane);
            run.finish(id)?;
        }
        assert_eq!(run.left, 0);
        Ok(())
    }

    #[test]
    fn resident_returns_can_wait_while_later_sends_progress() -> Result<()> {
        let graph = Graph::resident(0, 2, false, 4, 1);
        let mut run = Run::new(&graph, [false; 4]);
        let input = run.take().unwrap();
        assert!(matches!(graph.nodes[input].op, Op::ResidentInput));
        assert_eq!(run.take(), None);
        run.finish(input)?;
        let decoder = run.take().unwrap();
        assert!(matches!(graph.nodes[decoder].op, Op::Decoder));
        assert_eq!(run.take(), None);
        run.finish(decoder)?;
        let mut waiting = None;
        for lane in 0..4 {
            let tx = run.take().unwrap();
            assert!(matches!(graph.nodes[tx].op, Op::Send));
            assert_eq!(graph.nodes[tx].lane, lane);
            assert_eq!(run.take(), None);
            run.finish(tx)?;
            if lane == 0 {
                waiting = run.take();
            }
        }
        for lane in 0..4 {
            let rx = waiting.take().or_else(|| run.take()).unwrap();
            assert!(matches!(graph.nodes[rx].op, Op::Return));
            assert_eq!(graph.nodes[rx].lane, lane);
            assert_eq!(run.take(), None);
            run.finish(rx)?;
        }
        assert_eq!(run.left, 0);
        Ok(())
    }

    #[test]
    fn resident_graph_keeps_hub_relay_and_leaf_returns_outside_the_receive_queue() {
        for (rank, peers, direct, returns) in [
            (0, 1, false, 0),
            (0, 3, false, 0),
            (0, 3, true, 4),
            (1, 3, true, 0),
            (1, 2, false, 0),
        ] {
            let graph = Graph::resident(rank, peers, direct, 4, 1);
            assert_eq!(
                graph
                    .nodes
                    .iter()
                    .filter(|n| matches!(n.op, Op::Return))
                    .count(),
                returns
            );
        }
    }

    #[test]
    fn fan_in_waits_for_every_parent_in_any_completion_order() -> Result<()> {
        let mut graph = Graph::default();
        let root = graph.push(0, Op::Embed, &[]);
        let branches: [usize; 4] =
            std::array::from_fn(|i| graph.push(i, Op::Residual, &[Some(root)]));
        let joined = graph.push(0, Op::Send, &branches.map(Some));
        for mut order in 0..24 {
            let mut run = Run::new(&graph, [false; 4]);
            assert_eq!(run.take(), Some(root));
            assert!(run.finish(joined).is_err());
            run.finish(root)?;
            let mut active: Vec<_> = std::iter::from_fn(|| run.take()).collect();
            assert_eq!(active, branches);
            while !active.is_empty() {
                let next = order % active.len();
                order /= active.len();
                let id = active.swap_remove(next);
                run.finish(id)?;
                assert!(run.finish(id).is_err());
                if !active.is_empty() {
                    assert!(run.take().is_none());
                }
            }
            assert_eq!(run.take(), Some(joined));
            run.finish(joined)?;
            assert_eq!(run.left, 0);
        }
        Ok(())
    }

    #[test]
    fn kv_edges_constrain_only_shared_sequences() -> Result<()> {
        let mut graph = Graph::default();
        let ids: [usize; 4] =
            std::array::from_fn(|i| graph.push(i, Op::Project(Phase::Attention(0)), &[]));
        for i in 0..3 {
            graph.nodes[i].kv_next = Some(i + 1);
        }
        let mut run = Run::new(&graph, [true, false, true, false]);
        assert_eq!(run.take(), Some(ids[0]));
        assert_eq!(run.take(), Some(ids[2]));
        run.finish(ids[2])?;
        assert_eq!(run.take(), Some(ids[3]));
        run.finish(ids[3])?;
        assert!(run.take().is_none());
        run.finish(ids[0])?;
        assert_eq!(run.take(), Some(ids[1]));
        run.finish(ids[1])?;
        assert_eq!(run.left, 0);
        Ok(())
    }
}
