//! One session per authorized node. All deadlines use the coordinator's monotonic clock.
use infer_core::{Budget, Epoch, Error, NodeId, SessionId};
use std::{
    collections::BTreeMap,
    time::{Duration, Instant},
};

pub const INTERVAL_MS: u32 = 2000;
pub const LEASE_MS: u32 = 10000;
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum State {
    Registered,
    Ready,
    Suspect,
    Offline,
    Revoked,
}

#[derive(Clone, Debug, Default)]
pub struct Sensors {
    pub battery_percent: Option<u32>,
    pub charging: Option<bool>,
    pub temperature_millicelsius: Option<i32>,
}

pub struct Member {
    pub session: SessionId,
    pub budget: Budget,
    pub threads: u32,
    pub backends: Vec<String>,
    pub sensors: Sensors,
    pub fingerprint: String,
    last: Instant,
    seq: u64,
    revoked: bool,
}
impl Member {
    pub fn accepts(&self, seq: u64, now: Instant) -> bool {
        seq > self.seq && !matches!(self.state(now), State::Offline | State::Revoked)
    }
    pub fn state(&self, now: Instant) -> State {
        let elapsed = now.saturating_duration_since(self.last);
        if self.revoked {
            State::Revoked
        } else if elapsed >= Duration::from_millis(LEASE_MS.into()) {
            State::Offline
        } else if elapsed >= Duration::from_secs(6) {
            State::Suspect
        } else if self.seq == 0 {
            State::Registered
        } else {
            State::Ready
        }
    }
}

pub struct Registry {
    pub epoch: Epoch,
    pub nodes: BTreeMap<NodeId, Member>,
    pub revision: u64,
}
impl Registry {
    pub fn new(epoch: Epoch) -> Self {
        Self {
            epoch,
            nodes: BTreeMap::new(),
            revision: 0,
        }
    }
    pub fn register(
        &mut self,
        registration: infer_core::Registration,
        session: SessionId,
        fingerprint: String,
        backends: Vec<String>,
        now: Instant,
    ) {
        self.nodes.insert(
            registration.node_id,
            Member {
                session,
                budget: registration.budget,
                threads: registration.cpu_threads,
                backends,
                sensors: Sensors::default(),
                fingerprint,
                last: now,
                seq: 0,
                revoked: false,
            },
        );
        self.revision += 1;
    }
    pub fn revoke(&mut self, node: NodeId, fingerprint: &str) {
        if let Some(member) = self.nodes.get_mut(&node) {
            if member.fingerprint == fingerprint && !member.revoked {
                member.revoked = true;
                self.revision += 1;
            }
        }
    }
    pub fn pulse(
        &mut self,
        node: NodeId,
        session: SessionId,
        seq: u64,
        budget: Budget,
        sensors: Sensors,
        now: Instant,
    ) -> Result<(), Error> {
        let member = self.nodes.get_mut(&node).ok_or(Error::Stale)?;
        if member.session != session || !member.accepts(seq, now) {
            return Err(Error::Stale);
        }
        if sensors.battery_percent.is_some_and(|p| p > 100) {
            return Err(Error::InvalidBudget);
        }
        member.seq = seq;
        member.last = now;
        member.budget = budget;
        member.sensors = sensors;
        self.revision += 1;
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use infer_core::{BootId, Registration};
    #[test]
    fn old_session_cannot_refresh_or_resurrect_membership() {
        let id = NodeId::try_from(&[1; 16][..]).unwrap();
        let old = SessionId::try_from(&[2; 16][..]).unwrap();
        let new = SessionId::try_from(&[3; 16][..]).unwrap();
        let budget = Budget {
            available_bytes: 100,
            user_limit_bytes: 30,
            reserve_bytes: 5,
        };
        let request = Registration {
            node_id: id,
            boot_id: BootId::try_from(&[4; 16][..]).unwrap(),
            budget,
            cpu_threads: 4,
        };
        let now = Instant::now();
        let mut registry = Registry::new(Epoch::new(1).unwrap());
        registry.register(request.clone(), old, "fp".into(), vec![], now);
        assert_eq!(registry.nodes[&id].state(now), State::Registered);
        registry
            .pulse(id, old, 1, budget, Sensors::default(), now)
            .unwrap();
        assert_eq!(
            registry.nodes[&id].state(now + Duration::from_secs(6)),
            State::Suspect
        );
        let later = now + Duration::from_secs(10);
        assert_eq!(registry.nodes[&id].state(later), State::Offline);
        assert_eq!(
            registry.pulse(id, old, 2, budget, Sensors::default(), later),
            Err(Error::Stale)
        );
        registry.register(request, new, "fp".into(), vec![], later);
        assert_eq!(registry.nodes.len(), 1);
        assert_eq!(
            registry.pulse(id, old, 3, budget, Sensors::default(), later),
            Err(Error::Stale)
        );
        registry
            .pulse(id, new, 1, budget, Sensors::default(), later)
            .unwrap();
        assert_eq!(
            registry.pulse(id, new, 1, budget, Sensors::default(), later),
            Err(Error::Stale)
        );
        registry.revoke(id, "fp");
        assert_eq!(
            registry.pulse(id, new, 2, budget, Sensors::default(), later),
            Err(Error::Stale)
        );
    }
}
