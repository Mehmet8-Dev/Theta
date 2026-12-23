//! Freeze ordered ranks and sessions before any worker is asked to reserve memory.
pub mod partition;
use infer_cluster::{Member, Registry, State};
use infer_core::{Error, MAX_PAYLOAD_BYTES, NodeId, SessionId};
use std::{collections::BTreeMap, time::Instant};

pub struct Selection {
    pub participants: Vec<(NodeId, SessionId)>,
    pub excluded: BTreeMap<NodeId, String>,
}

pub fn exclusion(member: &Member, bytes: u64, now: Instant) -> Option<String> {
    let state = member.state(now);
    if state != State::Ready {
        Some(format!("{state:?}"))
    } else if member.budget.check_payload(bytes).is_err() {
        Some("insufficient memory".into())
    } else {
        None
    }
}
pub fn select(registry: &Registry, bytes: u64, now: Instant) -> Result<Selection, Error> {
    if !(1..=MAX_PAYLOAD_BYTES).contains(&bytes) {
        return Err(Error::BadFrame);
    }
    let mut selection = Selection {
        participants: vec![],
        excluded: BTreeMap::new(),
    };
    for (&node, member) in &registry.nodes {
        if let Some(reason) = exclusion(member, bytes, now) {
            selection.excluded.insert(node, reason);
        } else if selection.participants.len() == 256 {
            selection.excluded.insert(node, "v1 rank limit".into());
        } else {
            selection.participants.push((node, member.session));
        }
    }
    Ok(selection)
}

#[cfg(test)]
mod tests {
    use super::*;
    use infer_core::{BootId, Budget, Epoch, Registration};
    use std::time::Duration;
    #[test]
    fn ranks_are_stable_and_limits_explain_exclusions() {
        let mut registry = Registry::new(Epoch::new(2).unwrap());
        let now = Instant::now();
        for n in [4, 3, 2, 1] {
            let node_id = NodeId::try_from(&[n; 16][..]).unwrap();
            let session = SessionId::try_from(&[n; 16][..]).unwrap();
            let budget = Budget {
                available_bytes: 16384,
                user_limit_bytes: if n == 2 { 8192 } else { 16384 },
                reserve_bytes: 1024,
            };
            registry.register(
                Registration {
                    node_id,
                    boot_id: BootId::try_from(&[n; 16][..]).unwrap(),
                    budget,
                    cpu_threads: 1,
                },
                session,
                String::new(),
                vec![],
                now,
            );
            if n != 3 {
                registry
                    .pulse(node_id, session, 1, budget, Default::default(), now)
                    .unwrap();
            }
        }
        let selection = select(&registry, 8192, now).unwrap();
        assert_eq!(
            selection
                .participants
                .iter()
                .map(|p| p.0.as_bytes()[0])
                .collect::<Vec<_>>(),
            [1, 4]
        );
        assert_eq!(
            selection.excluded.values().collect::<Vec<_>>(),
            ["insufficient memory", "Registered"]
        );
        assert!(
            select(&registry, 8192, now + Duration::from_secs(6))
                .unwrap()
                .participants
                .is_empty()
        );
    }
}
