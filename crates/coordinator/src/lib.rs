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
        sessions,
    }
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
    pub columns: std::ops::Range<usize>,
}

impl Program {
    /// Called after protocol validation binds run, epoch, node and budget.
    pub fn compile(req: &Prepare, session: &[u8]) -> Result<Self> {
        let g = req.graph.as_ref().context("missing graph")?;
        ensure!(
            req.peers.len() == 2
                && req.rank < 2
                && req.rounds == 1
                && req.payload_bytes == INPUT_BYTES
                && !req.hub_addr.is_empty()
                && req.certificate_sha256.len() == 2
                && (1..=60000).contains(&req.timeout_ms),
            "invalid graph envelope"
        );
        let rank = req.rank as usize;
        ensure!(
            g.sessions.len() == 2
                && g.sessions[rank] == session
                && g.sessions
                    .iter()
                    .all(|s| s.len() == 16 && s.iter().any(|v| *v != 0))
                && g.sessions[0] != g.sessions[1],
            "stale session"
        );
        ensure!(req.plan_hash == digest(req), "graph hash mismatch");
        let steps = order(g)?;
        Ok(Self {
            steps,
            seed: g.seed,
            rank,
            columns: g.column_offsets[rank] as usize..g.column_offsets[rank + 1] as usize,
        })
    }
    pub fn steps(&self) -> &[Step] {
        &self.steps
    }
}

/// B3 accepts one typed pipeline. Step IDs need not follow wire order.
pub fn order(g: &ExecutionGraph) -> Result<Vec<Step>> {
    ensure!(
        g.steps.len() == 3
            && (g.rows, g.inner, g.columns) == (M as u32, K as u32, N as u32)
            && g.column_offsets == [0, 3, 7],
        "unsupported dimensions or partition"
    );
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
    for op in [Operator::Broadcast, Operator::Matmul, Operator::Gather] {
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
}
