//! P0 permits one in-memory reservation. No Start or data transfer before A5.
use infer_cluster::{Registry, State};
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
    cancelled: bool,
}
impl Plan {
    pub fn bytes(&self) -> u64 {
        self.bytes
    }
    pub fn new(reg: &Registry, bytes: u64) -> anyhow::Result<Self> {
        let ranks = select(reg, bytes, Instant::now())?.participants;
        anyhow::ensure!(ranks.len() >= 2, "at least two eligible workers required");
        let id = hex::decode(infer_identity::random::<16>()?)?;
        let mut hash = Sha256::new();
        hash.update(&id);
        hash.update(reg.epoch.get().to_be_bytes());
        hash.update(bytes.to_be_bytes());
        for (node, session) in &ranks {
            hash.update(node.as_bytes());
            hash.update(session.as_bytes());
        }
        Ok(Self {
            id,
            ranks,
            bytes,
            hash: hash.finalize().to_vec(),
            deadline: Instant::now() + Duration::from_secs(60),
            sent: BTreeSet::new(),
            ready: BTreeSet::new(),
            cancelled: false,
        })
    }
    pub fn cancel(&mut self, id: &str) -> anyhow::Result<()> {
        anyhow::ensure!(hex::encode(&self.id) == id, "incorrect plan ID");
        self.cancelled = true;
        Ok(())
    }
    pub fn reconcile(&mut self, reg: &Registry, now: Instant) {
        for &(id, sid) in &self.ranks {
            let Some(m) = reg.nodes.get(&id) else {
                self.cancelled = true;
                self.sent.remove(&id);
                continue;
            };
            if m.session != sid || matches!(m.state(now), State::Offline | State::Revoked) {
                self.cancelled = true;
                self.sent.remove(&id);
            }
            if exclusion(m, self.bytes, now).is_some() {
                self.cancelled = true;
            }
        }
        if now >= self.deadline {
            self.cancelled = true;
        }
    }
    pub fn done(&self) -> bool {
        self.cancelled && self.sent.is_empty()
    }
    pub fn status(&self) -> Value {
        json!({"id":hex::encode(&self.id),"bytes":self.bytes,"participants":self.ranks.iter().map(|p|hex::encode(p.0.as_bytes())).collect::<Vec<_>>(),
        "state":if self.done(){"Cancelled"}else if self.cancelled{"Cancelling"}else if self.ready.len()==self.ranks.len(){"Prepared"}else{"Preparing"}})
    }
    pub fn advance(
        &mut self,
        node: NodeId,
        session: SessionId,
        epoch: u64,
        report: Option<&Report>,
    ) -> Option<Command> {
        let rank = self.ranks.iter().position(|p| *p == (node, session))? as u32;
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
                    Phase::Cancelled | Phase::Rejected | Phase::Failed => {
                        self.cancelled = true;
                        self.sent.remove(&node);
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
        } else {
            if !self.sent.insert(node) {
                return None;
            }
            Action::Prepare(Prepare {
                run_id: self.id.clone(),
                epoch,
                rank,
                peers: self.ranks.iter().map(|p| p.0.as_bytes().to_vec()).collect(),
                timeout_ms: 60000,
                plan_hash: self.hash.clone(),
                payload_bytes: self.bytes,
                ..Default::default()
            })
        };
        Some(Command {
            action: Some(action),
        })
    }
}
