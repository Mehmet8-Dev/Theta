//! Stage-local dependencies are compiled once. Only counters, the ready queue
//! and owned lane values belong to a window. Wire order is a dependency too.
use super::{Cache, MatrixLink, Plan, Profile, Sequence, Stage, Work, math::Phase, trace::Trace};
use anyhow::{Context, Result, ensure};
use arrayvec::ArrayVec;
use futures_util::task::AtomicWaker;
use infer_backend::{
    Pending,
    profile::{Sample, scope},
};
use std::{
    collections::VecDeque,
    future::{Future, poll_fn},
    pin::{Pin, pin},
    sync::{
        Arc, Mutex,
        atomic::{AtomicBool, AtomicUsize, Ordering},
        mpsc,
    },
    task::Poll,
    thread,
    time::Instant,
};
#[cfg(test)]
use tokio::sync::oneshot;

// Time both branches from the same submission. Neither a failed exchange
// nor a cancelled one may publish partial timing or a reduction input.
async fn join_tensor_exchange<T>(
    local: impl std::future::Future<Output = Result<(T, u128)>>,
    remote: impl std::future::Future<Output = Result<(u8, u128)>>,
    wait: Instant,
    timing: &mut Profile,
) -> Result<(T, u8)> {
    let ((state, ready), (tag, received)) = tokio::try_join!(local, remote)?;
    timing.gpu_wait += ready;
    timing.network += wait.elapsed().as_nanos() - ready;
    timing.tensor_rx_early += u64::from(received < ready);
    Ok((state, tag))
}

#[derive(Clone, Copy)]
enum Op {
    ResidentInput,
    Decoder,
    Return,
    Embed,
    Receive,
    Norm(Phase),
    Project(Phase),
    AneLayer(usize),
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

    pub fn compile(plan: &Plan, rank: usize, width: usize, full_layers: &[bool; 256]) -> Self {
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
        for layer in layers {
            if full_layers[layer] {
                let mut previous: Option<usize> = None;
                for (lane, last) in tail.iter_mut().enumerate() {
                    let id = graph.push(lane, Op::AneLayer(layer), &[*last]);
                    if let Some(prev) = previous {
                        graph.nodes[prev].kv_next = Some(id);
                    }
                    previous = Some(id);
                    *last = Some(id);
                }
                continue;
            }
            for phase in [Phase::Attention(layer), Phase::Ffn(layer)] {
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
                        let id =
                            graph.push(lane, Op::Exchange(graph.phases), &[Some(project), wire]);
                        wire = Some(id);
                        id
                    } else {
                        graph.push(lane, Op::Residual, &[Some(project)])
                    });
                }
                graph.phases += usize::from(exchange);
            }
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
    scratch: &'a mut ScheduleScratch,
    shared: [bool; 4],
    left: usize,
}
#[derive(Default)]
pub(super) struct ScheduleScratch {
    pending: Vec<usize>,
    ready: VecDeque<usize>,
}

impl<'a> Run<'a> {
    fn new(graph: &'a Graph, shared: [bool; 4], scratch: &'a mut ScheduleScratch) -> Self {
        scratch.pending.clear();
        scratch
            .pending
            .extend(graph.nodes.iter().map(|n| n.parents));
        for node in &graph.nodes {
            if let Some(next) = node.kv_next {
                if shared[node.lane] {
                    scratch.pending[next] += 1;
                }
            }
        }
        scratch.ready.clear();
        scratch.ready.extend(
            scratch
                .pending
                .iter()
                .enumerate()
                .filter_map(|(i, &n)| (n == 0).then_some(i)),
        );
        Self {
            graph,
            scratch,
            shared,
            left: graph.nodes.len(),
        }
    }
    fn take(&mut self) -> Option<usize> {
        let id = self.scratch.ready.pop_front()?;
        self.scratch.pending[id] = usize::MAX;
        Some(id)
    }
    fn finish(&mut self, id: usize) -> Result<()> {
        ensure!(
            self.scratch.pending.get(id) == Some(&usize::MAX),
            "stale DAG completion"
        );
        self.scratch.pending[id] = usize::MAX - 1;
        self.left -= 1;
        let node = &self.graph.nodes[id];
        let kv = node.kv_next.filter(|_| self.shared[node.lane]);
        for next in node.children.iter().copied().chain(kv) {
            self.scratch.pending[next] -= 1;
            if self.scratch.pending[next] == 0 {
                self.scratch.ready.push_back(next);
            }
        }
        Ok(())
    }
}

// Each logical lane has at most one event in flight. Poll in round-robin
// order so a repeatedly ready lane cannot keep another completion pending.
struct Events<F> {
    slots: [Option<F>; 16],
    cursor: usize,
    live: usize,
}

impl<F: Future> Events<F> {
    fn new() -> Self {
        Self {
            slots: std::array::from_fn(|_| None),
            cursor: 0,
            live: 0,
        }
    }

    fn push(self: Pin<&mut Self>, lane: usize, future: F) -> Result<()> {
        // SAFETY: do not move any existing futures. The array itself is pinned.
        let this = unsafe { self.get_unchecked_mut() };
        let slot = &mut this.slots[lane];
        ensure!(slot.is_none(), "stage lane already owns an event");
        *slot = Some(future);
        this.live += 1;
        Ok(())
    }

    async fn next(mut self: Pin<&mut Self>) -> Option<F::Output> {
        poll_fn(|cx| {
            // SAFETY: project the pin to one slot. A completed future is
            // dropped in place via Pin::set before its storage is reused.
            let this = unsafe { self.as_mut().get_unchecked_mut() };
            if this.live == 0 {
                return Poll::Ready(None);
            }
            for offset in 0..this.slots.len() {
                let index = (this.cursor + offset) % this.slots.len();
                let mut slot = unsafe { Pin::new_unchecked(&mut this.slots[index]) };
                if let Some(future) = slot.as_mut().as_pin_mut() {
                    if let Poll::Ready(result) = future.poll(cx) {
                        slot.set(None);
                        this.live -= 1;
                        this.cursor = (index + 1) % this.slots.len();
                        return Poll::Ready(Some(result));
                    }
                }
            }
            Poll::Pending
        })
        .await
    }
}

// Each lane owns at most one queued or running job. CPU workers share
// immutable matrices. The single GPU submitter preserves queue write order.
#[allow(clippy::large_enum_variant)] // Slots reserve the payload inline.
enum Job {
    Admission(usize),
    ReductionInput(bool),
    Select(
        Vec<f32>,
        Option<Box<dyn infer_backend::DecoderRead>>,
        Option<Sample>,
    ),
    Reduction {
        local: infer_backend::ReductionRow,
        remote: Box<dyn infer_backend::DecoderInput>,
        previous: Option<Box<dyn infer_backend::DecoderRead>>,
        residual: Vec<f32>,
        mirror: Option<Vec<f32>>,
        sample: Option<Sample>,
    },
    Compute {
        out: Output,
        op: Op,
        token: usize,
        pos: usize,
        sequence: usize,
    },
}

#[allow(clippy::large_enum_variant)] // Completion returns ownership of the same payload.
enum Reply {
    Admission(super::math::Activation),
    ReductionInput(Box<dyn infer_backend::DecoderInput>, Option<u64>),
    Select((u32, f32), u128, u128, Vec<f32>),
    Reduction(Vec<f32>, infer_backend::DecoderOutput, u128),
    Compute(Output),
}

impl Job {
    fn run(self, stage: &mut Stage) -> Result<Reply> {
        match self {
            Self::Admission(rows) => stage.activation_input(rows).map(Reply::Admission),
            Self::Select(input, mapped, sample) => {
                stage.gpu_ns = 0;
                let start = Instant::now();
                let value = scope(sample.as_ref(), || {
                    if let Some(slot) = mapped {
                        let row = slot.read();
                        stage.select_token(row.as_ref().as_ref())
                    } else {
                        stage.select_token(&input)
                    }
                })?;
                Ok(Reply::Select(
                    value,
                    stage.gpu_ns,
                    start.elapsed().as_nanos(),
                    input,
                ))
            }
            Self::ReductionInput(measure) => {
                let start = measure.then(Instant::now);
                let input = stage.reduction_input()?;
                Ok(Reply::ReductionInput(
                    input,
                    start.map(|t| t.elapsed().as_nanos() as u64),
                ))
            }
            Self::Reduction {
                local,
                remote,
                previous,
                residual,
                mirror,
                sample,
            } => {
                let start = Instant::now();
                let pending = scope(sample.as_ref(), || {
                    let input = match previous {
                        Some(slot) => infer_backend::Residual::Mapped(slot),
                        None => infer_backend::Residual::Host(&residual),
                    };
                    stage.submit_reduction(local, remote, input, mirror.as_deref())
                })?;
                Ok(Reply::Reduction(
                    residual,
                    pending,
                    start.elapsed().as_nanos(),
                ))
            }
            Self::Compute {
                out,
                op,
                token,
                pos,
                sequence,
            } => {
                let sample = out.sample.clone();
                scope(sample.as_ref(), || {
                    out.compute(stage, op, token, pos, sequence)
                })
                .map(Reply::Compute)
            }
        }
    }
}

#[allow(clippy::large_enum_variant)] // No allocation for a submission or result.
enum SlotState {
    Free,
    Queued(Job),
    Running,
    Ready(Result<Reply>),
    Abandoned,
}

struct Slot {
    state: Mutex<SlotState>,
    wake: AtomicWaker,
}

struct Ticket<'a> {
    slot: &'a Slot,
    armed: bool,
}

impl Ticket<'_> {
    async fn complete(mut self) -> Result<Reply> {
        std::future::poll_fn(|cx| {
            self.slot.wake.register(cx.waker());
            let mut state = self.slot.state.lock().unwrap();
            if matches!(*state, SlotState::Ready(_)) {
                let SlotState::Ready(result) = std::mem::replace(&mut *state, SlotState::Free)
                else {
                    unreachable!()
                };
                self.slot.wake.take();
                self.armed = false;
                return std::task::Poll::Ready(result);
            }
            std::task::Poll::Pending
        })
        .await
    }
}

impl Drop for Ticket<'_> {
    fn drop(&mut self) {
        if !self.armed {
            return;
        }
        let mut state = self.slot.state.lock().unwrap();
        self.slot.wake.take();
        match *state {
            SlotState::Running | SlotState::Queued(_) => *state = SlotState::Abandoned,
            SlotState::Ready(_) => *state = SlotState::Free,
            _ => {}
        }
    }
}

const JOB_SLOTS: usize = 8;

struct Worker {
    sender: Option<mpsc::SyncSender<usize>>,
    active: Arc<AtomicUsize>,
    thread: thread::JoinHandle<()>,
}

struct Queue {
    slots: Arc<[Slot; JOB_SLOTS]>,
    workers: Vec<Worker>,
    performance_cores: Arc<AtomicBool>,
}

impl Queue {
    fn new(stage: &Stage, name: &str, count: usize, priority: usize) -> Result<Self> {
        let mut queue = Self {
            slots: Arc::new(std::array::from_fn(|_| Slot {
                state: Mutex::new(SlotState::Free),
                wake: AtomicWaker::new(),
            })),
            workers: Vec::with_capacity(count),
            performance_cores: Arc::default(),
        };
        for i in 0..count {
            let (tx, rx) = mpsc::sync_channel::<usize>(JOB_SLOTS);
            let active = Arc::new(AtomicUsize::new(0));
            let worker_active = active.clone();
            let slots = queue.slots.clone();
            let mut worker = stage.worker();
            let performance_cores = queue.performance_cores.clone();
            let spin = !cfg!(target_os = "android")
                && thread::available_parallelism().is_ok_and(|n| n.get() >= 4);
            let thread = thread::Builder::new()
                .name(format!("theta-{name}-{i}"))
                .spawn(move || {
                    let mut affinity = super::affinity::worker(priority + i);
                    let mut burst = false;
                    loop {
                        let early = if spin && burst {
                            (0..32).find_map(|_| match rx.try_recv() {
                                Err(mpsc::TryRecvError::Empty) => {
                                    std::hint::spin_loop();
                                    None
                                }
                                result => Some(result),
                            })
                        } else {
                            rx.try_recv().ok().map(Ok)
                        };
                        burst = early.is_some();
                        let next = early.unwrap_or_else(|| {
                            rx.recv().map_err(|_| mpsc::TryRecvError::Disconnected)
                        });
                        let Ok(id) = next else { break };
                        let slot = &slots[id];
                        let job = {
                            let mut state = slot.state.lock().unwrap();
                            match std::mem::replace(&mut *state, SlotState::Running) {
                                SlotState::Queued(job) => job,
                                SlotState::Abandoned => {
                                    *state = SlotState::Free;
                                    worker_active.fetch_sub(1, Ordering::Relaxed);
                                    continue;
                                }
                                _ => unreachable!("slot has one consumer"),
                            }
                        };
                        affinity(performance_cores.load(Ordering::Relaxed));
                        let result = job.run(&mut worker);
                        worker_active.fetch_sub(1, Ordering::Relaxed);
                        let mut state = slot.state.lock().unwrap();
                        if matches!(*state, SlotState::Abandoned) {
                            *state = SlotState::Free;
                        } else {
                            *state = SlotState::Ready(result);
                            drop(state);
                            slot.wake.wake();
                        }
                    }
                })?;
            queue.workers.push(Worker {
                sender: Some(tx),
                active,
                thread,
            });
        }
        Ok(queue)
    }

    fn submit(&self, job: Job) -> Result<Ticket<'_>> {
        for (id, slot) in self.slots.iter().enumerate() {
            let mut state = slot.state.lock().unwrap();
            if matches!(*state, SlotState::Free) {
                *state = SlotState::Queued(job);
                let worker = self
                    .workers
                    .iter()
                    .min_by_key(|w| w.active.load(Ordering::Relaxed))
                    .context("no compute workers")?;
                worker.active.fetch_add(1, Ordering::Relaxed);
                if worker.sender.as_ref().unwrap().try_send(id).is_err() {
                    worker.active.fetch_sub(1, Ordering::Relaxed);
                    *state = SlotState::Free;
                    anyhow::bail!("stage worker stopped");
                }
                return Ok(Ticket { slot, armed: true });
            }
        }
        anyhow::bail!("stage queue unavailable")
    }
}

impl Drop for Queue {
    fn drop(&mut self) {
        for worker in &mut self.workers {
            worker.sender.take();
        }
        for worker in self.workers.drain(..) {
            let _ = worker.thread.join();
        }
    }
}
pub struct Workers {
    cpu: Queue,
    gpu: Option<Queue>,
    ane: Option<Queue>,
    ane_layers: [bool; 256],
}
impl Workers {
    fn new(stage: &Stage) -> Result<Self> {
        Ok(Self {
            ane: if stage.ane.is_some() {
                Some(Queue::new(stage, "ane", 1, 0)?)
            } else {
                None
            },
            ane_layers: stage.ane_layers,
            cpu: Queue::new(stage, "cpu", 2, usize::from(stage.gpu))?,
            gpu: stage
                .gpu
                .then(|| Queue::new(stage, "submit", 1, 0))
                .transpose()?,
        })
    }
}
// A resident node takes ownership of each sequence's cache vector, never its
// contents by copy. Only successful completion publishes the new cursors.
pub(super) struct ResidentRow {
    token: usize,
    predict: bool,
    pub(super) pos: usize,
    pub(super) capacity: usize,
    pub(super) x: Vec<f32>,
    pub(super) caches: Vec<Cache>,
}
struct Resident {
    rows: ArrayVec<ResidentRow, 4>,
    input: Option<Box<dyn infer_backend::DecoderInput>>,
    rdma_input: Option<u64>,
    predict: bool,
    pending: Option<infer_backend::DecoderOutput>,
    result: Option<infer_backend::DecoderResult>,
    cuda_tokens: Option<ArrayVec<Option<u32>, 4>>,
}

impl Resident {
    fn embed(&mut self, stage: &Stage) -> Result<()> {
        if stage.cuda_chain {
            return Ok(());
        }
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
                row.x.resize(dim, 0.);
                stage.embed_into(row.token, &mut row.x)?;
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
        if window.rdma_direct {
            self.rdma_input = self.input.as_ref().and_then(|slot| slot.metal_allocation());
            ensure!(
                self.rdma_input.is_some(),
                "RDMA receive requires a Metal allocation"
            );
        }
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
        let cuda = self.cuda_tokens.is_some();
        if let Some(tokens) = self.cuda_tokens.take() {
            ensure!(tokens.len() == width, "incomplete CUDA resident window");
            for (((id, work), lane), row) in tokens
                .into_iter()
                .zip(&mut *micro)
                .zip(&mut *lanes)
                .zip(&mut self.rows)
            {
                if id.is_some() {
                    work.selected = id;
                    timing.resident_tokens += 1;
                    timing.resident_readbacks += 1;
                } else if window.link.is_some() || (window.head_only && work.predict) {
                    lane.x = std::mem::take(&mut row.x);
                    timing.resident_readbacks += 1;
                }
            }
        } else {
            let result = self.result.take().context("missing resident completion")?;
            if window.rdma_direct {
                let DecoderResult::Mapped(slot) = &result else {
                    anyhow::bail!("rdma-direct requires a completed Metal buffer");
                };
                let allocation = slot
                    .metal_allocation()
                    .context("missing Metal completion allocation")?;
                ensure!(
                    width == 1 && (window.rank == 0 || self.rdma_input == Some(allocation)),
                    "Metal decoder did not consume its RDMA input allocation"
                );
                timing.rdma_gpu_completions += 1;
                timing.rdma_gpu_completion = Some((
                    infer_transport::SharedSpan {
                        allocation,
                        offset: 0,
                        bytes: dim * 4,
                        step: (window.tick * 16 + 3) as u32,
                    },
                    Instant::now(),
                ));
            }
            match result {
                DecoderResult::Mapped(slot) => {
                    #[cfg(target_endian = "little")]
                    {
                        let bytes = slot.into_bytes();
                        let stride = dim * 4;
                        ensure!(bytes.len() == width * stride, "invalid mapped batch");
                        for (i, lane) in lanes.iter_mut().take(width).enumerate() {
                            let row = bytes.slice(i * stride..(i + 1) * stride);
                            if window.link.is_some() {
                                lane.owned = Some(row);
                            } else if micro[i].predict {
                                ensure!(
                                    MatrixLink::values(&row)?.iter().all(|v| v.is_finite()),
                                    "nonfinite mapped result"
                                );
                                lane.mapped = Some(Box::new(ResidentView(row)));
                            }
                        }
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
            timing.resident_readbacks += 1;
        }
        let steps = (layers.len() * width) as u64;
        timing.steps += steps;
        timing.resident_layers += steps;
        timing.peak_lanes = timing.peak_lanes.max(width);
        timing.scheduled += 2 * steps;
        if !cuda {
            timing.deferred += 2 * steps;
        }
        if width > 1 && !cuda {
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

    #[cfg(target_endian = "big")]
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

#[cfg(target_endian = "little")]
pub(super) struct ResidentView(pub(super) infer_backend::Bytes);
#[cfg(target_endian = "little")]
impl infer_backend::DecoderRead for ResidentView {
    fn into_bytes(self: Box<Self>) -> infer_backend::Bytes {
        self.0
    }
    fn read(&self) -> Box<dyn AsRef<[f32]> + '_> {
        Box::new(MatrixLink::values(&self.0).expect("validated mapped alignment"))
    }
}

#[derive(Default)]
struct Lane {
    mapped: Option<Box<dyn infer_backend::DecoderRead>>,
    local: Option<infer_backend::ReductionRow>,
    #[cfg(target_endian = "little")]
    owned: Option<infer_backend::Bytes>,
    x: Vec<f32>,
    part: Vec<f32>,
    projected: Vec<f32>,
    host_projection: bool,
    cache: Option<Cache>,
}
#[derive(Default)]
struct Output {
    sample: Option<Sample>,
    resident: Option<Resident>,
    lane: Lane,
    batch: ArrayVec<(usize, Lane), 3>,
    projection: Option<Pending>,
    timing: Profile,
    gpu_ns: u128,
    execution: Option<(Instant, Instant, bool)>,
    started: Option<Instant>,
}
impl Output {
    fn compute(
        mut self,
        stage: &mut Stage,
        op: Op,
        token: usize,
        pos: usize,
        sequence: usize,
    ) -> Result<Self> {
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
                if stage.cuda_chain {
                    let mut tokens = ArrayVec::new();
                    for row in &mut batch.rows {
                        tokens.push(stage.run_cuda_row(
                            row.token,
                            row.pos,
                            row.capacity,
                            &mut row.caches,
                            &mut row.x,
                            row.predict,
                        )?);
                    }
                    batch.cuda_tokens = Some(tokens);
                } else {
                    batch.pending = Some(stage.submit_resident(
                        &mut batch.rows,
                        batch.predict,
                        batch.input.take(),
                    )?);
                    stage.gpu_ns = start.elapsed().as_nanos();
                }
            }
            Op::Embed => {
                data.x.resize(stage.plan.spec.dim, 0.);
                stage.embed_into(token, &mut data.x)?;
            }
            Op::AneLayer(layer) => {
                let engine = stage.ane.as_ref().context("missing Core ML layer engine")?;
                data.projected.resize(stage.plan.spec.dim, 0.);
                engine
                    .lock()
                    .unwrap()
                    .layer(layer, sequence, pos, &data.x, &mut data.projected)?;
                std::mem::swap(&mut data.x, &mut data.projected);
                self.timing.steps = 1;
                self.timing.scheduled = 1;
            }
            Op::Norm(phase) => {
                if let Some(slot) = &data.mapped {
                    let v = slot.read();
                    stage.normalize_into(phase, v.as_ref().as_ref(), &mut data.part)?;
                } else {
                    stage.normalize_into(phase, &data.x, &mut data.part)?;
                }
            }
            Op::Project(phase) => {
                let rows = self.batch.len() + 1;
                data.host_projection = false;
                self.projection = match phase {
                    Phase::Attention(l) if rows > 1 => {
                        self.timing.attention_batches = 1;
                        self.timing.attention_rows = rows as u64;
                        let mut inputs = std::iter::once(data)
                            .chain(self.batch.iter_mut().map(|(_, lane)| lane))
                            .map(|lane| {
                                Ok((
                                    lane.part.as_slice(),
                                    lane.cache.as_mut().context("missing batch KV")?,
                                ))
                            })
                            .collect::<Result<ArrayVec<_, 4>>>()?;
                        Some(stage.attention_batch(l, &mut inputs)?)
                    }
                    Phase::Attention(l) => {
                        let result = stage.attention_projection_into(
                            l,
                            &data.part,
                            data.cache.as_mut().context("missing KV")?,
                            pos,
                            true,
                            &mut data.projected,
                        )?;
                        data.host_projection = result.is_none();
                        result
                    }
                    Phase::Ffn(l) => {
                        if rows > 1 {
                            self.timing.gpu_batches = 1;
                            self.timing.batched_rows = rows as u64;
                        }
                        let mut inputs: [&[f32]; 4] = [&[]; 4];
                        inputs[0] = &data.part;
                        for (slot, (_, lane)) in inputs[1..].iter_mut().zip(&self.batch) {
                            *slot = &lane.part;
                        }
                        let result =
                            stage.ffn_rows_into(l, &inputs[..rows], true, &mut data.projected)?;
                        data.host_projection = result.is_none();
                        result
                    }
                };
                self.timing.scheduled = rows as u64;
                self.timing.steps = rows as u64 * u64::from(matches!(phase, Phase::Ffn(_)));
            }
            Op::Residual => {
                data.local = None;
                if data.host_projection {
                    data.host_projection = false;
                    super::math::add_residual(&mut data.x, data.mapped.take(), &data.projected)?;
                } else {
                    #[cfg(target_endian = "little")]
                    let owner = data.owned.take().context("missing residual projection")?;
                    #[cfg(target_endian = "little")]
                    let part = MatrixLink::values(&owner)?;
                    #[cfg(target_endian = "big")]
                    let part = data.part.as_slice();
                    super::math::add_residual(&mut data.x, data.mapped.take(), part)?;
                }
            }
            _ => anyhow::bail!("network operation on compute queue"),
        }
        self.gpu_ns = stage.gpu_ns;
        self.timing.compute = start.elapsed().as_nanos();
        self.started = Some(start);
        Ok(self)
    }
}

struct Window<'a> {
    workers: &'a Workers,
    link: Option<&'a MatrixLink>,
    cuda_chain: bool,
    head_only: bool,
    rank: usize,
    peers: usize,
    direct: bool,
    rdma_direct: bool,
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
        let measure = out.sample.is_some();
        let admission = self.workers.cpu.submit(Job::ReductionInput(measure))?;
        let tx = async {
            #[cfg(target_endian = "big")]
            {
                let rounded = link
                    .send_contribution(peer, step, shape, &mut out.lane.part)
                    .await?;
                Ok::<_, anyhow::Error>(rounded.then(|| std::mem::take(&mut out.lane.part)))
            }
            #[cfg(target_endian = "little")]
            {
                let bytes = out.lane.owned.take().context("missing tensor payload")?;
                link.send_shared(peer, step, shape, bytes, true).await
            }
        };
        let rx = async {
            let Reply::ReductionInput(mut remote, admission_ns) = admission.complete().await?
            else {
                unreachable!("reduction input returned a different reply");
            };
            {
                let mut view = remote.write();
                // A partially validated frame stays in its private lease.
                link.receive_into(peer, step, shape, view.as_mut().as_mut(), None)
                    .await?;
            }
            Ok::<_, anyhow::Error>((remote, admission_ns))
        };
        let (mirror, (remote, admission_ns)) = tokio::try_join!(tx, rx)?;
        #[cfg(target_endian = "little")]
        {
            out.timing.tcp_owned_tx += 1;
        }
        let hardware = remote.hardware_buffer();
        out.timing.network += start.elapsed().as_nanos();
        let residual = std::mem::take(&mut out.lane.x);
        let previous = out.lane.mapped.take();
        if let Some(ns) = admission_ns {
            let sample = Sample::start();
            sample.update(|s| s.admission_ns = ns);
            out.sample = Some(sample);
        }
        let sample = out.sample.clone();
        let Reply::Reduction(residual, pending, elapsed) = queue
            .submit(Job::Reduction {
                local,
                remote,
                previous,
                residual,
                mirror,
                sample,
            })?
            .complete()
            .await?
        else {
            unreachable!("reduction returned a different reply");
        };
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
        drop(view);
        out.lane.mapped = Some(result);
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
        (token, pos, sequence): (usize, usize, usize),
    ) -> Result<(usize, Output)> {
        let op = node.op;
        let index = self.tick + node.lane;
        let base = (index * 16) as u32;
        let shape = [1, self.dim];
        if matches!(op, Op::ResidentInput) && !self.cuda_chain {
            let admission = out.sample.as_ref().map(|_| Instant::now());
            // Backpressure is an event, not a scheduler-wide wait. In particular
            // a pending send can still release the slot that this input needs.
            let batch = out.resident.as_mut().context("missing resident batch")?;
            let rows = batch.rows.len();
            batch.input = tokio::time::timeout(std::time::Duration::from_secs(30), async {
                use super::math::Activation;
                loop {
                    let Reply::Admission(admission) = self
                        .workers
                        .cpu
                        .submit(Job::Admission(rows))?
                        .complete()
                        .await?
                    else {
                        unreachable!("admission request returned compute");
                    };
                    match admission {
                        Activation::Ready(slot) => return Ok::<_, anyhow::Error>(slot),
                        Activation::Wait(notification) => notification.await,
                    }
                }
            })
            .await
            .context("activation admission timed out")??;
            if let (Some(s), Some(t)) = (&out.sample, admission) {
                s.update(|v| v.admission_ns = t.elapsed().as_nanos() as u64);
            }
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
                    out.timing.tcp_owned_tx = 1;
                } else {
                    conn.send_to(peer, step, shape, &out.lane.x).await?;
                    out.timing.tcp_borrowed_tx = 1;
                }
                #[cfg(target_endian = "big")]
                {
                    conn.send_to(peer, step, shape, &out.lane.x).await?;
                    out.timing.tcp_borrowed_tx = 1;
                }
                out.timing.network = start.elapsed().as_nanos();
            }
            Op::Exchange(phase) => {
                let step = 1 + (index * self.phases + phase) as u32;
                if out.lane.host_projection {
                    out.lane.host_projection = false;
                    out.timing
                        .exchange_borrowed(
                            self.link.context("missing reduction")?,
                            &mut Trace::default(),
                            step,
                            &mut out.lane.x,
                            out.lane.mapped.take(),
                            &mut out.lane.projected,
                        )
                        .await?;
                } else if let Some(local) = out.lane.local.take() {
                    self.reduce(step, local, &mut out).await?;
                } else {
                    out.timing
                        .exchange_row(
                            self.link.context("missing reduction")?,
                            &mut Trace::default(),
                            step,
                            &mut out.lane.x,
                            out.lane.mapped.take(),
                            #[cfg(target_endian = "little")]
                            out.lane
                                .owned
                                .take()
                                .context("missing local contribution")?,
                            #[cfg(target_endian = "big")]
                            std::mem::take(&mut out.lane.part),
                        )
                        .await?;
                }
            }
            _ => {
                let ane = matches!(op, Op::AneLayer(_))
                    || matches!(op, Op::Project(Phase::Ffn(layer)) if self.workers.ane_layers[layer]);
                let gpu = !ane
                    && matches!(op, Op::Project(_) | Op::Decoder)
                    && self.workers.gpu.is_some();
                let queue = if ane {
                    self.workers.ane.as_ref().context("missing ANE queue")?
                } else if gpu {
                    self.workers.gpu.as_ref().unwrap()
                } else {
                    &self.workers.cpu
                };
                let Reply::Compute(computed) = queue
                    .submit(Job::Compute {
                        out,
                        op,
                        token,
                        pos,
                        sequence,
                    })?
                    .complete()
                    .await?
                else {
                    unreachable!("compute request returned admission");
                };
                out = computed;
                out.timing.cpu_jobs = u64::from(!gpu && !ane);
                out.timing.ane_jobs = u64::from(ane);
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
                    } else if let Pending::Mapped(mapped) = result {
                        infer_backend::ProjectionValues::Mapped(mapped.await?)
                    } else {
                        infer_backend::ProjectionValues::Host(result.complete().await?)
                    };
                    if deferred {
                        out.timing.gpu_wait = wait.elapsed().as_nanos();
                        out.timing.deferred = out.timing.scheduled;
                    }
                    #[cfg(target_endian = "little")]
                    {
                        let bytes = match result {
                            infer_backend::ProjectionValues::Host(v) => MatrixLink::owned_f32(v),
                            infer_backend::ProjectionValues::Mapped(slot) => slot.into_bytes(),
                        };
                        let stride = self.dim * 4;
                        ensure!(
                            bytes.len() == stride * (1 + out.batch.len()),
                            "invalid TX batch"
                        );
                        for (i, lane) in std::iter::once(&mut out.lane)
                            .chain(out.batch.iter_mut().map(|(_, lane)| lane))
                            .enumerate()
                        {
                            lane.owned = Some(bytes.slice(i * stride..(i + 1) * stride));
                        }
                    }
                    #[cfg(target_endian = "big")]
                    {
                        let result = result.into_host();
                        ensure!(
                            result.len() == self.dim * (1 + out.batch.len()),
                            "invalid projection width"
                        );
                        if out.batch.is_empty() {
                            out.lane.part = result;
                        } else {
                            let copy = out.sample.as_ref().map(|_| Instant::now());
                            out.lane.part.truncate(self.dim);
                            out.lane.part.copy_from_slice(&result[..self.dim]);
                            for ((_, lane), values) in out
                                .batch
                                .iter_mut()
                                .zip(result[self.dim..].chunks_exact(self.dim))
                            {
                                lane.part.copy_from_slice(values);
                            }
                            if let (Some(s), Some(t)) = (&out.sample, copy) {
                                s.update(|v| {
                                    v.host_copy_bytes += (result.len() * 4) as u64;
                                    v.operators.push((
                                        "host_copy",
                                        result.len() * 4,
                                        t.elapsed().as_nanos() as u64,
                                    ));
                                });
                            }
                        }
                    }
                }
                if self.workers.ane.is_some() && (ane || gpu) {
                    out.execution = out.started.map(|start| (start, Instant::now(), ane));
                }
            }
        }
        Ok((id, out))
    }
}

pub(super) type Selection = ((u32, f32), u128, u128, Vec<f32>);

impl Workers {
    pub(super) fn set_performance_cores(&self, enabled: bool) {
        self.cpu.performance_cores.store(enabled, Ordering::Relaxed);
        if let Some(gpu) = &self.gpu {
            gpu.performance_cores.store(enabled, Ordering::Relaxed);
        }
    }

    pub(super) async fn select(
        &self,
        input: Vec<f32>,
        mapped: Option<Box<dyn infer_backend::DecoderRead>>,
        sample: Option<Sample>,
    ) -> Result<Selection> {
        let queue = self.gpu.as_ref().unwrap_or(&self.cpu);
        let Reply::Select(value, gpu, elapsed, input) = queue
            .submit(Job::Select(input, mapped, sample))?
            .complete()
            .await?
        else {
            unreachable!("selection returned a different reply");
        };
        Ok((value, gpu, elapsed, input))
    }
}

fn overlaps_engines(a: (Instant, Instant, bool), b: (Instant, Instant, bool)) -> bool {
    a.2 != b.2 && a.0 < b.1 && b.0 < a.1
}

impl Stage {
    pub(super) fn prepare_compute(&mut self) -> Result<()> {
        if self.workers.is_none() {
            let max_nodes = self
                .graphs
                .iter()
                .chain(self.resident_graphs.iter().flatten())
                .map(|g| g.nodes.len())
                .max()
                .unwrap_or(0);
            self.schedule.pending.reserve(max_nodes);
            self.schedule.ready.reserve(16);
            self.projection_rows[..4]
                .iter_mut()
                .for_each(|row| row.reserve(self.plan.spec.dim));
            self.norm_rows[..4]
                .iter_mut()
                .for_each(|r| r.reserve(self.plan.spec.dim));
            self.workers = Some(Workers::new(self)?);
        }
        Ok(())
    }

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
        let super::math::Activation::Ready(Some(mut slot)) = self.activation_input(1)? else {
            anyhow::bail!("tensor input unavailable")
        };
        self.embed_into(work.token, slot.write().as_mut().as_mut())?;
        let mut input = TensorInput::Mapped(slot);
        timing.peak_lanes = timing.peak_lanes.max(1);
        for layer in 0..=layers {
            if layer < layers {
                self.tensor_credit().await?;
            }
            let start = Instant::now();
            let sample = timing.capture.sample();
            let pending = scope(sample.as_ref(), || {
                self.tensor_step(layer, work.pos, &mut caches[layer.min(layers - 1)], input)
            })?;
            let elapsed = start.elapsed().as_nanos();
            timing.compute += elapsed;
            self.gpu_ns += elapsed;
            let wait = Instant::now();
            if layer == layers {
                let TensorResult::Complete(x) = pending.await? else {
                    anyhow::bail!("extra tensor contribution")
                };
                let waited = wait.elapsed().as_nanos();
                timing.gpu_wait += waited;
                if let Some(s) = sample {
                    timing
                        .capture
                        .record(s, "tensor_final", Some(layer - 1), &[0], waited);
                }
                ensure!(
                    x.read().as_ref().as_ref().len() == width,
                    "incomplete tensor sequence"
                );
                for cache in caches {
                    cache.cursor += 1;
                }
                work.mapped = Some(x);
                timing.resident_readbacks += 1;
                return Ok(());
            }

            // The incoming contribution depends only on the peer's GPU.
            // Start polling its stream without waiting for local readback or
            // TX credit. Keep exactly one reader for this step and epoch.
            let step = 1 + (tick * layers + layer) as u32;
            let admission = sample.as_ref().map(|_| Instant::now());
            let mut rx = self.reduction_input()?;
            if let (Some(s), Some(t)) = (&sample, admission) {
                s.update(|v| v.admission_ns = t.elapsed().as_nanos() as u64);
            }
            let local = async {
                let polled = sample.as_ref().map(|_| Instant::now());
                let TensorResult::Contribution { state, tag, data } = pending.await? else {
                    anyhow::bail!("incomplete tensor sequence")
                };
                let ready = wait.elapsed().as_nanos();
                let exposed = polled.map_or(0, |t| t.elapsed().as_nanos());
                link.send_encoded(peer, step, width, tag, data).await?;
                Ok::<_, anyhow::Error>(((state, exposed), ready))
            };
            let remote = async {
                let mut view = rx.write();
                let tag = link
                    .receive_encoded(peer, step, view.as_mut().as_mut())
                    .await?;
                Ok::<_, anyhow::Error>((tag, wait.elapsed().as_nanos()))
            };
            let ((state, exposed), tag) = join_tensor_exchange(local, remote, wait, timing).await?;
            if let Some(s) = sample {
                timing
                    .capture
                    .record(s, "tensor_layer", Some(layer), &[0], exposed);
            }
            timing.ahb_reductions += u64::from(rx.hardware_buffer());
            timing.gpu_reductions += 1;
            timing.all_reduce += 1;
            timing.tcp_owned_tx += 1;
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
        self.prepare_compute()?;
        let graph = if resident {
            self.resident_graphs[depth - 1]
                .get(width - 1)
                .context("unsupported resident width")?
        } else {
            &self.graphs[width - 1]
        };
        let span = width.div_ceil(depth);
        let mut batches: [Option<Resident>; 4] = Default::default();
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
                            predict: work.predict,
                            pos: work.pos,
                            capacity: job.reserved,
                            caches: Vec::new(),
                            x: if self.rank != 0 || self.cuda_chain {
                                std::mem::take(&mut timing.host_rows[index * span + lane])
                            } else {
                                Vec::new()
                            },
                        }
                    })
                    .collect();
                batches[index] = Some(Resident {
                    rows,
                    input: None,
                    rdma_input: None,
                    predict: chunk.iter().all(|w| w.predict),
                    pending: None,
                    result: None,
                    cuda_tokens: None,
                });
            }
        }
        let window = Window {
            workers: self.workers.as_ref().unwrap(),
            link,
            cuda_chain: self.cuda_chain,
            head_only: self.plan.head_cut.is_some(),
            rank: self.rank,
            peers: self.plan.weights.len(),
            direct: self.plan.direct && self.plan.weights.len() >= 3,
            rdma_direct: self.plan.rdma_direct && !self.plan.sequence_dma(),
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
        let mut run = Run::new(graph, shared, &mut self.schedule);
        let mut lane_storage: [Lane; 16] = Default::default();
        let lanes = &mut lane_storage[..width];
        for (lane, row) in lanes.iter_mut().zip(&mut self.norm_rows) {
            lane.part = std::mem::take(row);
        }
        for (lane, row) in lanes.iter_mut().zip(&mut self.projection_rows) {
            lane.projected = std::mem::take(row);
        }
        let mut active_windows = 0usize;
        if !resident {
            for (lane, buf) in lanes.iter_mut().zip(&mut timing.host_rows).take(width) {
                lane.x = std::mem::take(buf);
            }
        }
        let mut events = pin!(Events::new());
        // A join spans the entire window. Never wait on a later token
        // that depends on this phase's own KV write.
        let independent = !shared.iter().any(|&v| v);
        let mut waiting = ArrayVec::<_, 3>::new();
        let mut waiting_layer = None;
        let mut spans = Vec::new();
        let mut overlaps = false;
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
                        if matches!(node.op, Op::Decoder) {
                            let batch = out.resident.as_mut().context("missing decoder batch")?;
                            for (row, work) in batch.rows.iter_mut().zip(&micro[node.lane..]) {
                                // A preceding decoder node has already published its
                                // KV cursor. Input staging and RX need no KV lease.
                                row.caches = std::mem::take(&mut jobs[work.seq].caches);
                            }
                        }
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
                        if window.workers.ane.is_none() && width > 1 && limit >= width {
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
                if matches!(
                    node.op,
                    Op::ResidentInput | Op::Decoder | Op::Project(_) | Op::AneLayer(_)
                ) || (matches!(node.op, Op::Exchange(_)) && out.lane.local.is_some())
                {
                    out.sample = timing.capture.sample();
                }
                events.as_mut().push(
                    node.lane,
                    window.execute(id, node, out, (work.token, work.pos, work.seq)),
                )?;
            }
            timing.peak_lanes = timing.peak_lanes.max(events.live);
            if resident && width > span {
                timing.pipeline_concurrent = timing.pipeline_concurrent.max(events.live);
            }
            let (id, mut out) = events
                .as_mut()
                .next()
                .await
                .context("cyclic stage dependencies")??;
            let node = &graph.nodes[id];
            if resident
                && ((node.lane + 1) % span == 0 || node.lane + 1 == width)
                && (matches!(node.op, Op::Return)
                    || (self.rank != 0 && matches!(node.op, Op::Send)))
            {
                active_windows -= 1;
            }
            let measurement = out.sample.take().map(|s| {
                let (op, layer) = match node.op {
                    Op::ResidentInput => ("admission", None),
                    Op::Decoder => ("decoder", None),
                    Op::Project(Phase::Attention(l)) => ("attention", Some(l)),
                    Op::Project(Phase::Ffn(l)) => ("ffn", Some(l)),
                    Op::AneLayer(l) => ("ane_layer", Some(l)),
                    Op::Exchange(i) => (
                        "reduce",
                        Some(if self.plan.replicated_attention() {
                            i
                        } else {
                            i / 2
                        }),
                    ),
                    _ => unreachable!(),
                };
                let indices: ArrayVec<_, 4> = if let Some(batch) = &out.resident {
                    (node.lane..node.lane + batch.rows.len()).collect()
                } else {
                    std::iter::once(node.lane)
                        .chain(out.batch.iter().map(|(n, _)| graph.nodes[*n].lane))
                        .collect()
                };
                (s, op, layer, indices)
            });
            if let Some(done) = out.resident.take() {
                if matches!(node.op, Op::Decoder) {
                    let range = node.lane..node.lane + done.rows.len();
                    let copy = measurement.as_ref().and_then(|(s, _, _, _)| {
                        if matches!(done.result, Some(infer_backend::DecoderResult::Mapped(_)))
                            && cfg!(target_endian = "big")
                        {
                            let n = micro[range.clone()]
                                .iter()
                                .filter(|w| w.predict || window.link.is_some())
                                .count();
                            Some((s, n * window.dim * 4, Instant::now()))
                        } else {
                            None
                        }
                    });
                    done.publish(
                        &window,
                        &mut micro[range.clone()],
                        jobs,
                        &mut lanes[range],
                        timing,
                        self.plan.cuts[self.rank]..self.plan.cuts[self.rank + 1],
                    )?;
                    if let Some((s, n, t)) = copy {
                        s.update(|v| {
                            v.host_copy_bytes += n as u64;
                            v.operators
                                .push(("publish", n, t.elapsed().as_nanos() as u64));
                        });
                    }
                    timing.resident_nodes += 1;
                    // The decoder produced all lanes, including the node's own.
                    out.lane = std::mem::take(&mut lanes[node.lane]);
                } else {
                    batches[node.lane / span] = Some(done);
                }
            }
            if let Some((s, op, layer, indices)) = measurement {
                timing
                    .capture
                    .record(s, op, layer, &indices, out.timing.gpu_wait);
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
            if let Some(span) = out.execution.take().filter(|_| !overlaps) {
                overlaps = spans.iter().any(|other| overlaps_engines(span, *other));
                spans.push(span);
            }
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
            timing.tcp_owned_tx += t.tcp_owned_tx;
            timing.tcp_borrowed_tx += t.tcp_borrowed_tx;
            timing.all_reduce += t.all_reduce;
            timing.gpu_reductions += t.gpu_reductions;
            timing.ahb_reductions += t.ahb_reductions;
            timing.steps += t.steps;
            timing.compute += t.compute;
            timing.cpu_jobs += t.cpu_jobs;
            timing.ane_jobs += t.ane_jobs;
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
        timing.ane_overlap_windows += u64::from(overlaps);
        for (i, (work, lane)) in micro.iter_mut().zip(lanes).enumerate() {
            self.norm_rows[i] = std::mem::take(&mut lane.part);
            self.projection_rows[i] = std::mem::take(&mut lane.projected);
            work.activation = std::mem::take(&mut lane.x);
            work.mapped = lane.mapped.take();
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn cancelled_worker_ticket_cannot_reuse_running_slot() {
        let slot = Slot {
            state: Mutex::new(SlotState::Running),
            wake: AtomicWaker::new(),
        };
        drop(Ticket {
            slot: &slot,
            armed: true,
        });
        assert!(matches!(*slot.state.lock().unwrap(), SlotState::Abandoned));
    }

    #[test]
    fn stateful_layers_serialize_a_sequence_without_blocking_an_independent_lane() -> Result<()> {
        let plan: Plan = serde_json::from_value(serde_json::json!({
            "hub": "127.0.0.1:9000",
            "spec": {"dim":64, "heads":4, "kv":2, "ffn":96, "vocab":5, "layers":2,
                     "context":8, "eps":0.00001, "base":10000.0, "eos":2, "tied":true},
            "cuts":[0,2], "split":[], "weights":[[]], "hashes":[], "pins":[]
        }))?;
        let mut layers = [false; 256];
        layers[0] = true;
        let graph = Graph::compile(&plan, 0, 3, &layers);
        let mut scratch = ScheduleScratch::default();
        // Lanes 0 and 1 are successive positions, lane 2 belongs to another sequence.
        let mut run = Run::new(&graph, [true, false, false, false], &mut scratch);
        for id in 0..3 {
            assert_eq!(run.take(), Some(id));
            run.finish(id)?;
        }
        let first = run.take().context("missing first state update")?;
        let independent = run.take().context("independent state update was blocked")?;
        assert!(matches!(graph.nodes[first].op, Op::AneLayer(0)));
        assert_eq!(graph.nodes[first].lane, 0);
        assert_eq!(graph.nodes[independent].lane, 2);
        assert_eq!(run.take(), None);
        run.finish(independent)?;
        let metal = run.take().context("independent Metal layer was blocked")?;
        assert!(matches!(
            graph.nodes[metal].op,
            Op::Norm(Phase::Attention(1))
        ));
        assert_eq!(graph.nodes[metal].lane, 2);
        run.finish(metal)?;
        let projection = run
            .take()
            .context("independent Metal projection was blocked")?;
        assert!(matches!(
            graph.nodes[projection].op,
            Op::Project(Phase::Attention(1))
        ));
        assert_eq!(graph.nodes[projection].lane, 2);
        assert_eq!(run.take(), None);
        run.finish(first)?;
        let ready = [run.take().unwrap(), run.take().unwrap()];
        assert!(
            ready
                .iter()
                .any(|&id| graph.nodes[id].lane == 1
                    && matches!(graph.nodes[id].op, Op::AneLayer(0)))
        );
        Ok(())
    }

    #[test]
    fn overlap_requires_two_different_engines_with_intersecting_spans() {
        let t = Instant::now();
        let at = |n| t + std::time::Duration::from_nanos(n);
        assert!(overlaps_engines(
            (at(1), at(4), true),
            (at(2), at(5), false)
        ));
        assert!(!overlaps_engines(
            (at(1), at(4), true),
            (at(2), at(5), true)
        ));
        assert!(!overlaps_engines(
            (at(1), at(4), true),
            (at(4), at(5), false)
        ));
    }

    #[tokio::test]
    async fn pending_lane_does_not_hold_back_a_ready_lane() -> Result<()> {
        let (tx, mut rx) = oneshot::channel::<()>();
        let mut events = pin!(Events::new());
        async fn wait(signal: Option<&mut oneshot::Receiver<()>>, value: usize) -> usize {
            if let Some(signal) = signal {
                signal.await.unwrap();
            }
            value
        }
        events.as_mut().push(0, wait(Some(&mut rx), 3))?;
        events.as_mut().push(1, wait(None, 7))?;
        assert_eq!(events.as_mut().next().await, Some(7));
        tx.send(()).unwrap();
        assert_eq!(events.as_mut().next().await, Some(3));
        assert_eq!(events.as_mut().next().await, None);
        Ok(())
    }

    #[tokio::test]
    async fn tensor_rx_can_finish_before_local_and_failure_cancels_wait() -> Result<()> {
        let mut timing = Profile::default();
        let (tx, rx) = oneshot::channel();
        let start = Instant::now();
        let local = async {
            rx.await?;
            Ok((42, start.elapsed().as_nanos().max(1)))
        };
        let early = async {
            tx.send(()).unwrap();
            Ok((5, 0))
        };
        let joined = join_tensor_exchange(local, early, start, &mut timing);
        let timeout = std::time::Duration::from_secs(2);
        assert_eq!(tokio::time::timeout(timeout, joined).await??, (42, 5));
        assert_eq!(timing.tensor_rx_early, 1);
        let before = (timing.gpu_wait, timing.network);
        let failed = join_tensor_exchange::<()>(
            std::future::pending(),
            async { anyhow::bail!("bad peer frame") },
            Instant::now(),
            &mut timing,
        );
        assert!(tokio::time::timeout(timeout, failed).await?.is_err());
        assert_eq!(before, (timing.gpu_wait, timing.network));
        Ok(())
    }

    #[test]
    fn stalled_tx_does_not_block_next_decoder_or_input() -> Result<()> {
        // Downstream rank, four windows, two lanes per window. Hold TX0
        // pending while RX2 and GPU1 complete independently.
        let graph = Graph::resident(1, 2, false, 8, 4);
        let mut scratch = ScheduleScratch::default();
        let mut run = Run::new(&graph, [false; 4], &mut scratch);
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
    fn later_prefill_input_cannot_acquire_kv_before_the_previous_decoder_finishes() -> Result<()> {
        let graph = Graph::resident(0, 2, false, 2, 2);
        let mut scratch = ScheduleScratch::default();
        let mut run = Run::new(&graph, [false; 4], &mut scratch);
        let input0 = run.take().unwrap();
        run.finish(input0)?;
        let decoder0 = run.take().unwrap();
        let input1 = run.take().unwrap();
        assert!(matches!(graph.nodes[decoder0].op, Op::Decoder));
        assert!(matches!(graph.nodes[input1].op, Op::ResidentInput));
        assert_eq!(graph.nodes[input1].lane, 1);
        run.finish(input1)?;
        assert!(run.take().is_none());
        run.finish(decoder0)?;
        assert!((0..2).filter_map(|_| run.take()).any(|id| {
            let node = &graph.nodes[id];
            node.lane == 1 && matches!(node.op, Op::Decoder)
        }));
        Ok(())
    }

    #[test]
    fn resident_returns_can_wait_while_later_sends_progress() -> Result<()> {
        let graph = Graph::resident(0, 2, false, 4, 1);
        let mut scratch = ScheduleScratch::default();
        let mut run = Run::new(&graph, [false; 4], &mut scratch);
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
            let mut scratch = ScheduleScratch::default();
            let mut run = Run::new(&graph, [false; 4], &mut scratch);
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
        let mut scratch = ScheduleScratch::default();
        let mut run = Run::new(&graph, [true, false, true, false], &mut scratch);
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
