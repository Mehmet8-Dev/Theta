//! Freeze rank, session and certificate bindings for the life of a single run.
use anyhow::{Result, ensure};
use infer_cluster::{Registry, State};
use infer_coordinator::{
    self as graph, CAPABILITY, INPUT_BYTES, Mode, SUM_CAPABILITY, TENSOR_BUDGET,
};
use infer_core::{NodeId, SessionId};
use infer_protocol::worker::v1::{command::Action, *};
use infer_scheduler::{exclusion, select};
use serde_json::{Value, json};
use sha2::{Digest, Sha256};
use std::{
    collections::BTreeSet,
    time::{Duration, Instant},
};

pub struct Plan {
    id: Vec<u8>,
    ranks: Vec<(NodeId, SessionId)>,
    hash: Vec<u8>,
    bytes: u64,
    deadline: Instant,
    sent: BTreeSet<NodeId>,
    ready: BTreeSet<NodeId>,
    started: BTreeSet<NodeId>,
    finished: BTreeSet<NodeId>,
    cancelled: bool,
    failure: Option<Value>,
    running: bool,
    hub: String,
    pins: Vec<Vec<u8>>,
    rounds: u32,
    elapsed: Vec<u64>,
    graph: Option<ExecutionGraph>,
    partition: Option<Value>,
    results: Vec<Option<GraphResult>>,
}
impl Plan {
    pub fn bytes(&self) -> u64 {
        self.bytes
    }
    pub fn new(reg: &Registry, bytes: u64, args: &[&str]) -> Result<Self> {
        Self::build(reg, bytes, args, None)
    }
    pub fn collective(
        reg: &Registry,
        hub: &str,
        address: &str,
        peers: &[&str],
        mode: Mode,
        profiles: Option<&crate::profiles::Profiles>,
    ) -> Result<Self> {
        let mut plan = Self::build(reg, INPUT_BYTES, &[hub, address, "1"], Some((mode, peers)))?;
        if let Some(profiles) = profiles {
            let ids = plan
                .ranks
                .iter()
                .map(|(node, _)| hex::encode(node.as_bytes()))
                .collect::<Vec<_>>();
            let (offsets, comparison) = profiles.assign(mode, &ids)?;
            let g = plan.graph.as_mut().expect("collective graph");
            g.inner_offsets = offsets;
            graph::order(g)?;
            plan.partition = Some(comparison);
        }
        plan.hash = graph::digest(&plan.prepare(reg.epoch.get(), 0));
        Ok(plan)
    }
    fn build(
        reg: &Registry,
        bytes: u64,
        args: &[&str],
        group: Option<(Mode, &[&str])>,
    ) -> Result<Self> {
        let mut ranks = select(reg, bytes, Instant::now())?.participants;
        if let Some((mode, peers)) = group {
            ensure!((1..=4).contains(&peers.len()), "expected 1 to 4 peers");
            let capability = if mode == Mode::Gather {
                CAPABILITY
            } else {
                SUM_CAPABILITY
            };
            let mut eligible = std::mem::take(&mut ranks);
            for (rank, id) in std::iter::once(args[0])
                .chain(peers.iter().copied())
                .enumerate()
            {
                let i = eligible
                    .iter()
                    .position(|(n, _)| hex::encode(n.as_bytes()) == id)
                    .ok_or_else(|| anyhow::anyhow!("duplicate or unavailable rank"))?;
                let member = eligible.swap_remove(i);
                let m = &reg.nodes[&member.0];
                let links = if rank == 0 { peers.len() } else { 1 };
                ensure!(
                    m.backends.iter().any(|v| v == capability)
                        && m.budget.usable_bytes()
                            >= INPUT_BYTES * links as u64 + TENSOR_BUDGET as u64,
                    "rank {rank} requires {capability} and sufficient memory"
                );
                ranks.push(member);
            }
        }
        ensure!(ranks.len() >= 2, "at least two eligible workers required");
        let mut pins = vec![];
        let (hub, rounds) = match args {
            [] => (String::new(), 0u32),
            [node, address, rounds] => {
                let addr = address.parse::<std::net::SocketAddr>()?;
                ensure!(
                    addr.port() != 0 && !addr.ip().is_unspecified() && !addr.ip().is_multicast(),
                    "invalid hub"
                );
                let rounds = rounds.parse::<u32>()?;
                ensure!((1..=1000).contains(&rounds), "round count must be 1..1000");
                let index = ranks
                    .iter()
                    .position(|(id, _)| hex::encode(id.as_bytes()) == *node)
                    .ok_or_else(|| anyhow::anyhow!("hub unavailable"))?;
                ranks.swap(0, index);
                ensure!(
                    reg.nodes[&ranks[0].0].budget.usable_bytes()
                        >= bytes * (ranks.len() as u64 - 1),
                    "hub budget exceeded"
                );
                for (id, _) in &ranks {
                    pins.push(hex::decode(&reg.nodes[id].fingerprint)?);
                }
                (addr.to_string(), rounds)
            }
            _ => anyhow::bail!("plan BYTES [HUB_NODE IP:PORT ROUNDS]"),
        };
        let id = hex::decode(infer_identity::random::<16>()?)?;
        let mut hash = Sha256::new();
        hash.update(&id);
        hash.update(reg.epoch.get().to_be_bytes());
        hash.update(bytes.to_be_bytes());
        hash.update(hub.as_bytes());
        hash.update(rounds.to_be_bytes());
        for pin in &pins {
            hash.update(pin);
        }
        for (node, session) in &ranks {
            hash.update(node.as_bytes());
            hash.update(session.as_bytes());
        }
        let mut plan = Self {
            graph: None,
            partition: None,
            results: vec![None; ranks.len()],
            id,
            ranks,
            bytes,
            hash: hash.finalize().to_vec(),
            hub,
            pins,
            rounds,
            deadline: Instant::now() + Duration::from_secs(60),
            sent: BTreeSet::new(),
            ready: BTreeSet::new(),
            started: BTreeSet::new(),
            finished: BTreeSet::new(),
            elapsed: vec![],
            running: false,
            cancelled: false,
            failure: None,
        };
        if let Some((mode, _)) = group {
            let graph = graph::collective(
                mode,
                plan.ranks
                    .iter()
                    .map(|(_, s)| s.as_bytes().to_vec())
                    .collect(),
            )?;
            plan.graph = Some(graph);
        }
        Ok(plan)
    }
    fn prepare(&self, epoch: u64, rank: u32) -> Prepare {
        Prepare {
            graph: self.graph.clone(),
            run_id: self.id.clone(),
            epoch,
            rank,
            peers: self.ranks.iter().map(|p| p.0.as_bytes().to_vec()).collect(),
            timeout_ms: self
                .deadline
                .saturating_duration_since(Instant::now())
                .as_millis() as u32,
            plan_hash: self.hash.clone(),
            payload_bytes: self.bytes,
            hub_addr: self.hub.clone(),
            certificate_sha256: self.pins.clone(),
            rounds: self.rounds,
        }
    }
    fn summary(&self) -> Option<Value> {
        let g = self.graph.as_ref()?;
        let reports: Vec<_> = self
            .results
            .iter()
            .map(|r| {
                r.as_ref().map(|r| {
                    json!({
                        "inner":[r.inner_start,r.inner_end],
                        "columns": [r.column_start, r.column_end],
                        "steps": r.completed_steps,
                        "peak_bytes": r.peak_bytes,
                        "remaining_bytes": r.remaining_bytes,
                        "max_abs_error": r.max_abs_error,
                        "output_sha256": hex::encode(&r.output_sha256)
                    })
                })
            })
            .collect();
        let mode = Mode::of(g);
        Some(
            json!({"kind":mode.name(),"failure":self.failure,"partition":self.partition,"inner_offsets":g.inner_offsets,"plan_hash":hex::encode(&self.hash),
            "seed":g.seed,"shape":[g.rows,g.inner,g.columns],
            "column_offsets":g.column_offsets,"ranks":reports,"wire_bytes":mode.wire_bytes(0,self.ranks.len())}),
        )
    }
    fn valid_result(&self, r: &Report, rank: u32) -> bool {
        let Some(g) = &self.graph else {
            return r.graph_result.is_none()
                && r.bytes_transferred == self.expected(rank)
                && r.elapsed_us.len() == if rank == 0 { self.rounds as usize } else { 0 }
                && r.elapsed_us.iter().all(|v| *v <= 60_000_000);
        };
        let Some(result) = &r.graph_result else {
            return false;
        };
        let index = rank as usize;
        let mode = Mode::of(g);
        let (columns, inner) = if mode == Mode::Gather {
            (&g.column_offsets[index..=index + 1], &[0, 0][..])
        } else {
            (&[0, 0][..], &g.inner_offsets[index..=index + 1])
        };
        r.elapsed_us.is_empty()
            && r.bytes_transferred == mode.wire_bytes(index, self.ranks.len())
            && result.plan_hash == self.hash
            && result.output_sha256.len() == 32
            && [result.column_start, result.column_end] == columns
            && [result.inner_start, result.inner_end] == inner
            && (mode != Mode::AllReduce
                || self.results.iter().flatten().all(|v| {
                    v.output_sha256 == result.output_sha256
                        && v.max_abs_error == result.max_abs_error
                }))
            && result
                .completed_steps
                .iter()
                .copied()
                .eq(g.steps.iter().map(|s| s.id))
            && result.remaining_bytes == 0
            && (1..=TENSOR_BUDGET as u64).contains(&result.peak_bytes)
            && if rank == 0 || mode == Mode::AllReduce {
                result
                    .max_abs_error
                    .is_some_and(|e| (0.0..=0.00009).contains(&e))
            } else {
                result.max_abs_error.is_none()
            }
    }
    pub fn start(&mut self, id: &str) -> Result<()> {
        ensure!(
            hex::encode(&self.id) == id && self.rounds > 0,
            "invalid data plan"
        );
        ensure!(!self.cancelled && !self.done(), "plan already stopped");
        if self.running {
            return Ok(());
        }
        ensure!(self.state() == "Prepared", "not prepared");
        self.running = true;
        Ok(())
    }
    pub fn cancel(&mut self, id: &str) -> Result<()> {
        ensure!(hex::encode(&self.id) == id, "incorrect plan ID");
        self.stop(None);
        Ok(())
    }

    // Freeze the first cause. Later reports only drain pending acknowledgements.
    fn stop(&mut self, failure: Option<(Option<u32>, &str)>) {
        if self.cancelled || self.done() {
            return;
        }
        self.failure =
            failure.map(|(rank, reason)| json!({"rank":rank,"reason":reason,"state":self.state()}));
        self.cancelled = true;
        self.results.fill(None);
        self.elapsed.clear();
    }

    pub fn reconcile(&mut self, reg: &Registry, now: Instant) {
        if self.done() {
            return;
        }
        let mut cause = (now >= self.deadline).then_some((None, "deadline"));
        for (rank, &(id, sid)) in self.ranks.iter().enumerate() {
            // A suspect may still return with the same session. Keep
            // sending Cancel until it acknowledges or its lease expires.
            let (reason, unreachable) = match reg.nodes.get(&id) {
                None => ("missing", true),
                Some(m) if m.session != sid => ("session_changed", true),
                Some(m) => match m.state(now) {
                    State::Offline => ("offline", true),
                    State::Revoked => ("revoked", true),
                    State::Suspect => ("suspect", false),
                    _ if exclusion(m, self.bytes, now).is_some() => ("ineligible", false),
                    _ => continue,
                },
            };
            if unreachable {
                self.sent.remove(&id);
            }
            cause.get_or_insert((Some(rank as u32), reason));
        }
        if cause.is_some() {
            self.stop(cause);
        }
    }
    pub fn done(&self) -> bool {
        if self.cancelled {
            self.sent.is_empty()
        } else {
            self.finished.len() == self.ranks.len()
        }
    }
    fn state(&self) -> &'static str {
        if self.cancelled {
            if !self.sent.is_empty() {
                "Cancelling"
            } else if self.failure.is_some() {
                "Failed"
            } else {
                "Cancelled"
            }
        } else if self.done() {
            "Completed"
        } else if self.running {
            "Running"
        } else if self.ready.len() == self.ranks.len() {
            "Prepared"
        } else {
            "Preparing"
        }
    }
    pub fn terminal(&self) -> Option<infer_storage::postgres::Outcome> {
        if !self.done() {
            return None;
        }
        self.outcome()
    }
    pub fn outcome(&self) -> Option<infer_storage::postgres::Outcome> {
        if self.rounds == 0 {
            return None;
        }
        Some(infer_storage::postgres::Outcome {
            id: hex::encode(&self.id),
            hash: self.hash.clone(),
            bytes: self.bytes as i64,
            members: self
                .ranks
                .iter()
                .map(|p| hex::encode(p.0.as_bytes()))
                .collect(),
            state: self.state(),
            graph_summary: self.summary().map(|v| v.to_string()),
            elapsed: if self.state() == "Completed" {
                self.elapsed.clone()
            } else {
                vec![]
            },
        })
    }
    pub fn status(&self) -> Value {
        json!({"id":hex::encode(&self.id),"graph":self.summary(),"bytes":self.bytes,"participants":self.ranks.iter().map(|p|hex::encode(p.0.as_bytes())).collect::<Vec<_>>(),
            "state":self.state(),"failure":self.failure,"hub":self.hub,"rounds":self.rounds,"elapsed_us":if self.state()=="Completed"{self.elapsed.as_slice()}else{&[]}})
    }
    fn expected(&self, rank: u32) -> u64 {
        self.bytes
            * self.rounds as u64
            * 2
            * if rank == 0 {
                self.ranks.len() as u64 - 1
            } else {
                1
            }
    }
    pub fn advance(
        &mut self,
        node: NodeId,
        session: SessionId,
        epoch: u64,
        report: Option<&Report>,
    ) -> Option<Command> {
        if self.done() {
            return None;
        }
        let rank = self.ranks.iter().position(|p| *p == (node, session))? as u32;
        if self.finished.contains(&node) {
            return None;
        }
        if let Some(r) = report {
            if r.epoch == epoch
                && r.run_id == self.id
                && r.rank == rank
                && self.sent.contains(&node)
            {
                match r.phase() {
                    Phase::Ready => {
                        self.ready.insert(node);
                    }
                    Phase::Completed => {
                        self.sent.remove(&node);
                        if !self.cancelled
                            && self.started.contains(&node)
                            && r.verified
                            && self.valid_result(r, rank)
                        {
                            if let Some(result) = &r.graph_result {
                                self.results[rank as usize] = Some(result.clone());
                            }
                            self.finished.insert(node);
                            if rank == 0 {
                                self.elapsed.clone_from(&r.elapsed_us);
                            }
                        } else {
                            self.stop(Some((Some(rank), "invalid_completion")));
                        }
                        return None;
                    }
                    Phase::Cancelled | Phase::Rejected | Phase::Failed => {
                        let reason = match r.phase() {
                            Phase::Cancelled => "worker_cancelled",
                            Phase::Rejected => "reservation_rejected",
                            _ => "worker_failed",
                        };
                        self.stop(Some((Some(rank), reason)));
                        self.sent.remove(&node);
                        return None;
                    }
                    _ => {}
                }
            }
        }
        let action = if self.cancelled {
            if !self.sent.contains(&node) {
                return None;
            }
            Action::Cancel(Cancel {
                run_id: self.id.clone(),
                epoch,
                reason: "reservation ended".into(),
            })
        } else if self.running {
            if !self.started.insert(node) {
                return None;
            }
            Action::Start(Start {
                run_id: self.id.clone(),
                epoch,
                plan_hash: self.hash.clone(),
            })
        } else {
            if !self.sent.insert(node) {
                return None;
            }
            Action::Prepare(self.prepare(epoch, rank))
        };
        Some(Command {
            action: Some(action),
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use infer_core::{BootId, Budget, Epoch, Registration};

    fn prepared() -> Plan {
        let now = Instant::now();
        let mut reg = Registry::new(Epoch::new(3).unwrap());
        for i in 1..=2 {
            let id = NodeId::try_from(&[i; 16][..]).unwrap();
            let session = SessionId::try_from(&[i; 16][..]).unwrap();
            let budget = Budget {
                available_bytes: 16384,
                user_limit_bytes: 16384,
                reserve_bytes: 0,
            };
            reg.register(
                Registration {
                    node_id: id,
                    boot_id: BootId::try_from(&[i; 16][..]).unwrap(),
                    budget,
                    cpu_threads: 2,
                },
                session,
                hex::encode([i; 32]),
                vec![],
                now,
            );
            reg.pulse(id, session, 1, budget, Default::default(), now)
                .unwrap();
        }
        let mut plan =
            Plan::new(&reg, 8192, &[&hex::encode([1; 16]), "127.0.0.1:4444", "1"]).unwrap();
        let id = hex::encode(&plan.id);
        assert!(plan.start(&id).is_err());
        for (i, (node, sid)) in plan.ranks.clone().into_iter().enumerate() {
            plan.advance(node, sid, 3, None).unwrap();
            let r = Report {
                run_id: plan.id.clone(),
                rank: i as u32,
                epoch: 3,
                phase: Phase::Ready as i32,
                ..Default::default()
            };
            plan.advance(node, sid, 3, Some(&r));
        }
        plan.start(&id).unwrap();
        plan.start(&id).unwrap();
        for (node, sid) in plan.ranks.clone() {
            assert!(matches!(
                plan.advance(node, sid, 3, None).unwrap().action,
                Some(Action::Start(_))
            ));
            assert!(plan.advance(node, sid, 3, None).is_none());
        }
        plan
    }
    #[test]
    fn late_results_cannot_undo_cancellation() {
        let mut plan = prepared();
        let id = hex::encode(&plan.id);
        plan.cancel(&id).unwrap();
        plan.cancel(&id).unwrap();
        for (i, (node, sid)) in plan.ranks.clone().into_iter().enumerate() {
            let r = Report {
                run_id: plan.id.clone(),
                rank: i as u32,
                epoch: 3,
                phase: Phase::Cancelled as i32,
                ..Default::default()
            };
            plan.advance(node, sid, 3, Some(&r));
        }
        assert_eq!(plan.state(), "Cancelled");
        let late = Report {
            run_id: plan.id.clone(),
            epoch: 3,
            phase: Phase::Completed as i32,
            verified: true,
            elapsed_us: vec![42],
            bytes_transferred: 16384,
            ..Default::default()
        };
        let (hub, sid) = plan.ranks[0];
        assert!(plan.advance(hub, sid, 3, Some(&late)).is_none());
        assert_eq!(plan.state(), "Cancelled");
        assert!(plan.terminal().unwrap().elapsed.is_empty());
    }
    #[test]
    fn unverified_completion_cannot_succeed() {
        let mut plan = prepared();
        for (i, (node, sid)) in plan.ranks.clone().into_iter().enumerate() {
            let r = Report {
                run_id: plan.id.clone(),
                rank: i as u32,
                epoch: 3,
                phase: Phase::Completed as i32,
                verified: i == 0,
                elapsed_us: if i == 0 { vec![42] } else { vec![] },
                bytes_transferred: 16384,
                ..Default::default()
            };
            plan.advance(node, sid, 3, Some(&r));
        }
        assert_eq!(plan.state(), "Failed");
        assert!(plan.terminal().unwrap().elapsed.is_empty());
    }

    #[test]
    fn graph_reports_require_complete_steps_bound_to_the_assigned_slice() {
        let mut plan = prepared();
        plan.graph = Some(graph::demo(vec![vec![1; 16], vec![2; 16]]));
        let good = GraphResult {
            plan_hash: plan.hash.clone(),
            completed_steps: vec![1, 2, 3],
            column_start: 0,
            column_end: 3,
            peak_bytes: 2016,
            remaining_bytes: 0,
            max_abs_error: Some(1e-7),
            output_sha256: vec![3; 32],
            ..Default::default()
        };
        let mut report = Report {
            bytes_transferred: graph::WIRE_BYTES,
            graph_result: Some(good.clone()),
            ..Default::default()
        };
        assert!(plan.valid_result(&report, 0));
        assert!(!plan.valid_result(&report, 1));
        for bad in [
            GraphResult {
                completed_steps: vec![1, 2, 2],
                ..good.clone()
            },
            GraphResult {
                plan_hash: vec![1; 32],
                ..good.clone()
            },
            GraphResult {
                remaining_bytes: 4,
                ..good.clone()
            },
            GraphResult {
                column_end: 4,
                ..good.clone()
            },
            GraphResult {
                max_abs_error: Some(f64::NAN),
                ..good
            },
        ] {
            report.graph_result = Some(bad);
            assert!(!plan.valid_result(&report, 0));
        }
        report.graph_result = None;
        assert!(!plan.valid_result(&report, 0));
    }

    #[test]
    fn allreduce_checks_hub_against_an_earlier_leaf_report() {
        let mut plan = prepared();
        plan.graph =
            Some(graph::collective(Mode::AllReduce, vec![vec![1; 16], vec![2; 16]]).unwrap());
        let mut report = Report {
            bytes_transferred: 352,
            graph_result: Some(GraphResult {
                plan_hash: plan.hash.clone(),
                completed_steps: vec![1, 2, 3, 4],
                inner_start: 4,
                inner_end: 8,
                output_sha256: vec![1; 32],
                peak_bytes: 2048,
                max_abs_error: Some(1e-7),
                ..Default::default()
            }),
            ..Default::default()
        };
        assert!(plan.valid_result(&report, 1));
        plan.results[1] = report.graph_result.clone();
        let result = report.graph_result.as_mut().unwrap();
        result.inner_start = 0;
        result.inner_end = 4;
        assert!(plan.valid_result(&report, 0));
        report.graph_result.as_mut().unwrap().output_sha256[0] = 0;
        assert!(!plan.valid_result(&report, 0));
    }

    #[test]
    fn first_failure_survives_late_completions_and_repeated_start() {
        let mut plan = prepared();
        let id = hex::encode(&plan.id);
        let (hub, sid) = plan.ranks[0];
        let report = Report {
            run_id: plan.id.clone(),
            epoch: 3,
            phase: Phase::Failed as i32,
            ..Default::default()
        };
        plan.advance(hub, sid, 3, Some(&report));
        assert_eq!(plan.state(), "Cancelling");
        assert!(plan.start(&id).is_err());
        let (peer, session) = plan.ranks[1];
        assert!(matches!(
            plan.advance(peer, session, 3, None).unwrap().action,
            Some(Action::Cancel(_))
        ));
        let late = Report {
            rank: 1,
            phase: Phase::Completed as i32,
            verified: true,
            bytes_transferred: 16384,
            ..report
        };
        plan.advance(peer, session, 3, Some(&late));
        plan.cancel(&id).unwrap();
        assert_eq!(plan.state(), "Failed");
        assert_eq!(
            plan.status()["failure"],
            json!({"state":"Running","reason":"worker_failed","rank":0})
        );
        assert!(plan.start(&id).is_err());
        assert!(plan.terminal().unwrap().elapsed.is_empty());
    }

    #[test]
    fn stale_reports_do_not_cancel_or_release_new_ranks() {
        let mut plan = prepared();
        let (node, sid) = plan.ranks[0];
        let report = Report {
            run_id: plan.id.clone(),
            epoch: 3,
            phase: Phase::Failed as i32,
            ..Default::default()
        };
        for invalid in [
            Report {
                epoch: 2,
                ..report.clone()
            },
            Report {
                run_id: vec![0; 16],
                ..report.clone()
            },
            Report {
                rank: 1,
                ..report.clone()
            },
        ] {
            plan.advance(node, sid, 3, Some(&invalid));
        }
        plan.advance(node, plan.ranks[1].1, 3, Some(&report));
        assert_eq!(plan.state(), "Running");
        assert_eq!(plan.sent.len(), 2);
    }

    #[test]
    fn a_lost_session_cannot_leave_a_permanent_cancellation_or_replace_its_cause() {
        let mut plan = prepared();
        let (hub, sid) = plan.ranks[0];
        let completed = Report {
            run_id: plan.id.clone(),
            epoch: 3,
            phase: Phase::Completed as i32,
            verified: true,
            bytes_transferred: 16384,
            elapsed_us: vec![1],
            ..Default::default()
        };
        plan.advance(hub, sid, 3, Some(&completed));
        assert_eq!(plan.elapsed, [1]);
        let registry = Registry::new(Epoch::new(3).unwrap());
        plan.reconcile(&registry, plan.deadline);
        assert_eq!(plan.state(), "Failed");
        assert!(plan.elapsed.is_empty());
        assert_eq!(plan.status()["failure"]["reason"], "deadline");
        assert!(plan.status()["failure"]["rank"].is_null());
        plan.reconcile(&registry, Instant::now());
        assert_eq!(plan.terminal().unwrap().state, "Failed");
    }
}
