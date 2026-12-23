//! B2: compile the bounded v1 tensor language into dependency order.
use anyhow::{Context, Result, ensure};
use infer_protocol::worker::v1::{ExecutionGraph, Operator, Prepare, Step};
use prost::Message;
use sha2::{Digest, Sha256};
use std::collections::BTreeSet;

pub const CAPABILITY: &str = "theta.matmul.v1";
pub const M: usize = 4;
pub const K: usize = 8;
pub const N: usize = 7;
pub const INPUT_BYTES: u64 = (M * K * 4) as u64;
pub const TENSOR_BUDGET: usize = 64 * 1024;
pub const WIRE_BYTES: u64 = INPUT_BYTES + (M * 4 * 4) as u64;

pub fn demo(sessions: Vec<Vec<u8>>) -> ExecutionGraph {
    let step = |id, op: Operator, inputs: Vec<u32>, output| Step {
        id,
        op: op as i32,
        inputs,
        output,
    };
    ExecutionGraph {
        steps: vec![
            step(1, Operator::Broadcast, vec![1], 3),
            step(2, Operator::Matmul, vec![3, 2], 4),
            step(3, Operator::Gather, vec![4], 5),
        ],
        seed: 42,
        rows: M as u32,
        inner: K as u32,
        columns: N as u32,
        column_offsets: vec![0, 3, N as u32],
        inner_offsets: vec![],
        sessions,
    }
}

pub const SUM_CAPABILITY: &str = "theta.sum.v1";
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Mode {
    Gather,
    Reduce,
    AllReduce,
}

impl Mode {
    pub fn of(g: &ExecutionGraph) -> Self {
        if g.inner_offsets.is_empty() {
            Self::Gather
        } else if g.steps.len() == 4 {
            Self::AllReduce
        } else {
            Self::Reduce
        }
    }
    pub fn name(self) -> &'static str {
        match self {
            Self::Gather => "matmul",
            Self::Reduce => "reduce",
            Self::AllReduce => "allreduce",
        }
    }
    pub fn wire_bytes(self, rank: usize, count: usize) -> u64 {
        let output = (M * N * 4) as u64;
        let per_peer = match self {
            Self::Gather => WIRE_BYTES,
            Self::Reduce => INPUT_BYTES + output,
            Self::AllReduce => INPUT_BYTES + 2 * output,
        };
        if rank == 0 {
            per_peer * (count - 1) as u64
        } else {
            per_peer
        }
    }
}

pub fn collective(mode: Mode, sessions: Vec<Vec<u8>>) -> Result<ExecutionGraph> {
    let n = sessions.len();
    ensure!((2..=5).contains(&n), "expected 2 to 5 ranks");
    let mut g = demo(sessions);
    if mode != Mode::Gather {
        g.column_offsets.clear();
        g.inner_offsets = (0..=n)
            .map(|i| (i * (K / n) + i.min(K % n)) as u32)
            .collect();
        g.steps[2].op = Operator::ReduceSum as i32;
        if mode == Mode::AllReduce {
            g.steps.push(Step {
                id: 4,
                op: Operator::Broadcast as i32,
                inputs: vec![5],
                output: 6,
            });
        }
    } else {
        ensure!(n == 2, "gather requires two ranks");
    }
    order(&g)?;
    Ok(g)
}

/// The rank and remaining TTL differ per delivery. The ordered identities,
/// sessions, graph, route and epoch are common to the whole run.
pub fn digest(req: &Prepare) -> Vec<u8> {
    let mut canonical = req.clone();
    canonical.rank = 0;
    canonical.timeout_ms = 0;
    canonical.plan_hash.clear();
    let mut hash = Sha256::new();
    hash.update(b"theta.graph.v1");
    hash.update(canonical.encode_to_vec());
    hash.finalize().to_vec()
}

#[derive(Debug, Clone)]
pub struct Program {
    steps: Vec<Step>,
    pub seed: u32,
    pub rank: usize,
    pub mode: Mode,
    pub count: usize,
    pub slice: std::ops::Range<usize>,
}

impl Program {
    /// Called after protocol validation binds run, epoch, node and budget.
    pub fn compile(req: &Prepare, session: &[u8]) -> Result<Self> {
        let g = req.graph.as_ref().context("missing graph")?;
        ensure!(
            (2..=5).contains(&req.peers.len())
                && (req.rank as usize) < req.peers.len()
                && req.rounds == 1
                && req.payload_bytes == INPUT_BYTES
                && !req.hub_addr.is_empty()
                && req.certificate_sha256.len() == req.peers.len()
                && (1..=60000).contains(&req.timeout_ms),
            "invalid graph envelope"
        );
        let rank = req.rank as usize;
        ensure!(
            g.sessions.len() == req.peers.len()
                && g.sessions[rank] == session
                && g.sessions
                    .iter()
                    .all(|s| s.len() == 16 && s.iter().any(|v| *v != 0))
                && g.sessions.iter().collect::<BTreeSet<_>>().len() == g.sessions.len(),
            "stale session"
        );
        ensure!(req.plan_hash == digest(req), "graph hash mismatch");
        let steps = order(g)?;
        let mode = Mode::of(g);
        let offsets = if mode == Mode::Gather {
            &g.column_offsets
        } else {
            &g.inner_offsets
        };
        ensure!(
            offsets.len() == req.peers.len() + 1,
            "wrong partition count"
        );
        Ok(Self {
            mode,
            count: req.peers.len(),
            steps,
            seed: g.seed,
            rank,
            slice: offsets[rank] as usize..offsets[rank + 1] as usize,
        })
    }
    pub fn steps(&self) -> &[Step] {
        &self.steps
    }
}

/// Step IDs need not follow wire order.
pub fn order(g: &ExecutionGraph) -> Result<Vec<Step>> {
    ensure!(
        (3..=4).contains(&g.steps.len())
            && (g.rows, g.inner, g.columns) == (M as u32, K as u32, N as u32),
        "unsupported dimensions or partition"
    );
    let mut ops = vec![Operator::Broadcast, Operator::Matmul];
    if Mode::of(g) == Mode::Gather {
        ensure!(
            g.column_offsets == [0, 3, 7] && g.steps.len() == 3,
            "invalid gather"
        );
        ops.push(Operator::Gather);
    } else {
        let offsets = &g.inner_offsets;
        ensure!(
            g.column_offsets.is_empty()
                && (2..=5).contains(&g.sessions.len())
                && offsets.len() == g.sessions.len() + 1
                && offsets[0] == 0
                && offsets.last() == Some(&(K as u32))
                && offsets.windows(2).all(|w| w[0] < w[1]),
            "invalid K partition"
        );
        ops.push(Operator::ReduceSum);
        if g.steps.len() == 4 {
            ops.push(Operator::Broadcast);
        }
    }
    let mut ids = BTreeSet::new();
    let mut producers = BTreeSet::from([1, 2]);
    for step in &g.steps {
        ensure!(
            step.id != 0 && ids.insert(step.id),
            "duplicate or zero step"
        );
        ensure!(
            step.output != 0 && producers.insert(step.output),
            "duplicate or zero tensor"
        );
        ensure!(step.op() != Operator::Unspecified, "unsupported operator");
    }
    let mut available = BTreeSet::from([1, 2]);
    let mut remaining = g.steps.clone();
    let mut result = vec![];
    for op in ops {
        let index = remaining
            .iter()
            .position(|step| step.inputs.iter().all(|v| available.contains(v)))
            .context("missing input or cycle")?;
        let step = remaining.remove(index);
        let prev = result.last().map(|s: &Step| s.output).unwrap_or(1);
        let expected = if op == Operator::Matmul {
            vec![prev, 2]
        } else {
            vec![prev]
        };
        ensure!(
            step.op() == op && step.inputs == expected,
            "invalid tensor dependency"
        );
        available.insert(step.output);
        result.push(step);
    }
    Ok(result)
}

#[cfg(test)]
mod tests {
    use super::*;
    fn request() -> Prepare {
        let mut p = Prepare {
            graph: Some(demo(vec![vec![1; 16], vec![2; 16]])),
            epoch: 3,
            rank: 1,
            payload_bytes: INPUT_BYTES,
            rounds: 1,
            timeout_ms: 5000,
            peers: vec![vec![1; 16], vec![2; 16]],
            certificate_sha256: vec![vec![3; 32], vec![4; 32]],
            hub_addr: "127.0.0.1:19444".into(),
            ..Default::default()
        };
        p.plan_hash = digest(&p);
        p
    }
    #[test]
    fn sorts_dependencies_and_rejects_invalid_programs() {
        let mut g = demo(vec![]);
        g.steps.reverse();
        assert_eq!(order(&g).unwrap()[0].id, 1);
        for mutate in [
            (|g: &mut ExecutionGraph| g.steps[1].inputs[0] = 5) as fn(&mut ExecutionGraph),
            |g| g.steps[0].inputs[0] = 99,
            |g| g.steps[0].id = g.steps[1].id,
            |g| g.steps[0].output = 2,
            |g| g.steps[1].op = 999,
            |g| g.column_offsets[1] = 8,
        ] {
            let mut invalid = g.clone();
            mutate(&mut invalid);
            assert!(order(&invalid).is_err());
        }
    }
    #[test]
    fn binds_graph_to_epoch_session_and_deadline() {
        let p = request();
        assert!(Program::compile(&p, &[2; 16]).is_ok());
        assert!(Program::compile(&p, &[1; 16]).is_err());
        for invalid in [
            Prepare {
                epoch: 4,
                ..p.clone()
            },
            Prepare {
                timeout_ms: 0,
                ..p.clone()
            },
            Prepare {
                timeout_ms: 60001,
                ..p.clone()
            },
        ] {
            assert!(Program::compile(&invalid, &[2; 16]).is_err());
        }
        let mut changed = p;
        changed.graph.as_mut().unwrap().seed += 1;
        assert!(Program::compile(&changed, &[2; 16]).is_err());
    }

    #[test]
    fn sum_requires_complete_disjoint_slices_and_unique_sessions() {
        for offsets in [vec![0, 4, 8], vec![0, 3, 6, 8], vec![0, 2, 4, 6, 7, 8]] {
            let mut g = collective(
                Mode::AllReduce,
                (1..offsets.len()).map(|i| vec![i as u8; 16]).collect(),
            )
            .unwrap();
            assert_eq!(g.inner_offsets, offsets);
            g.steps.reverse();
            assert_eq!(order(&g).unwrap()[2].op(), Operator::ReduceSum);
            g.inner_offsets[1] = 0;
            assert!(order(&g).is_err());
            g.inner_offsets = offsets;
            *g.inner_offsets.last_mut().unwrap() = 7;
            assert!(order(&g).is_err());
        }
        let mut p = request();
        p.graph = Some(collective(Mode::Reduce, vec![vec![2; 16]; 2]).unwrap());
        p.plan_hash = digest(&p);
        assert!(Program::compile(&p, &[2; 16]).is_err());
    }
}
