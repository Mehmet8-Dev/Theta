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
                *last = Some(if plan.tensor {
                    let id = graph.push(lane, Op::Exchange(graph.phases), &[Some(project), wire]);
                    wire = Some(id);
                    id
                } else {
                    graph.push(lane, Op::Residual, &[Some(project)])
                });
            }
            graph.phases += 1;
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
    fn submit(
        &self,
        job: impl FnOnce(&mut Stage) -> Result<Output> + Send + 'static,
    ) -> Result<oneshot::Receiver<Result<Output>>> {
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
#[derive(Default)]
struct Lane {
    x: Vec<f32>,
    part: Vec<f32>,
    cache: Option<Cache>,
}
#[derive(Default)]
struct Output {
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
            Op::Residual => add(&mut data.x, &data.part)?,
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
    dim: usize,
    tick: usize,
    phases: usize,
}
impl Window<'_> {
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
        let start = Instant::now();
        match op {
            Op::Receive => {
                let peer = if self.peers >= 3 { self.rank - 1 } else { 0 };
                out.lane.x.resize(self.dim, 0.);
                self.link
                    .context("missing pipeline")?
                    .receive_into(peer, base + 3, shape, &mut out.lane.x, None)
                    .await?;
                out.timing.network = start.elapsed().as_nanos();
            }
            Op::Send => {
                let (peer, step) = if self.rank + 1 < self.peers {
                    (self.rank + 1, base + 3)
                } else {
                    (0, base + 4)
                };
                self.link
                    .context("missing pipeline")?
                    .send_to(peer, step, shape, &out.lane.x)
                    .await?;
                out.timing.network = start.elapsed().as_nanos();
            }
            Op::Exchange(phase) => {
                let step = 1 + (index * self.phases + phase) as u32;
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
            _ => {
                let gpu = matches!(op, Op::Project(_)) && self.workers.gpu.is_some();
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
                if let Some(result) = out.projection.take() {
                    let deferred = matches!(result, Pending::Async(_));
                    let wait = Instant::now();
                    let result = result.complete().await?;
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
    pub(super) async fn run_window(
        &mut self,
        micro: &mut [Work],
        jobs: &mut [Sequence],
        tick: usize,
        link: Option<&MatrixLink>,
        timing: &mut Profile,
    ) -> Result<()> {
        let width = micro.len();
        ensure!((1..=4).contains(&width), "invalid DAG width");
        if self.workers.is_none() {
            self.workers = Some(Workers::new(self)?);
        }
        let graph = &self.graphs[width - 1];
        let window = Window {
            workers: self.workers.as_ref().unwrap(),
            link,
            rank: self.rank,
            peers: self.plan.weights.len(),
            dim: self.plan.spec.dim,
            tick,
            phases: graph.phases,
        };
        let mut shared = [false; 4];
        for (i, pair) in micro.windows(2).enumerate() {
            shared[i] = pair[0].seq == pair[1].seq;
        }
        let mut run = Run::new(graph, shared);
        let mut lanes: [Lane; 4] = Default::default();
        if self.rank != 0 && !self.plan.tensor {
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
            let (id, mut out) = events.next().await.context("cyclic stage dependencies")??;
            let node = &graph.nodes[id];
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
            timing.all_reduce += t.all_reduce;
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
