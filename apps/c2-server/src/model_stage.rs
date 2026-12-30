//! Ephemeral model rank reservations scoped to one enrolled worker session.
use anyhow::{Result, bail, ensure};
use infer_cluster::{Registry, State as MemberState};
use infer_core::{NodeId, RunId, SessionId};
use infer_protocol::{
    MODEL_STAGE_CAPABILITY,
    cluster::v1::{
        ModelStageAction as Action, ModelStageCommand, ModelStageReport, ModelStageState as State,
    },
    model_stage_backend,
};
use serde_json::{Value, json};
use std::{
    collections::{BTreeMap, BTreeSet},
    sync::Arc,
    time::Instant,
};
use tokio::sync::Semaphore;

#[derive(Default)]
pub(super) struct ModelStages {
    assignments: BTreeMap<NodeId, Assignment>,
}

pub(super) struct Assignment {
    id: RunId,
    session: SessionId,
    pub command: ModelStageCommand,
    state: State,
    pub stream: Arc<Semaphore>,
}

impl Assignment {
    fn active(&self) -> bool {
        !matches!(
            self.state,
            State::Failed | State::Cancelled | State::Completed
        )
    }
}

impl ModelStages {
    pub fn active(&self) -> bool {
        self.assignments.values().any(Assignment::active)
    }

    pub fn reconcile(&mut self, registry: &Registry, now: Instant) {
        for (node, stage) in &mut self.assignments {
            if stage.active() && !current(registry, node, stage.session, now) {
                stage.state = State::Failed;
            }
        }
        let failed_runs = self
            .assignments
            .values()
            .filter(|stage| stage.state == State::Failed)
            .map(|stage| stage.id)
            .collect::<BTreeSet<_>>();
        for stage in self.assignments.values_mut() {
            if stage.active() && failed_runs.contains(&stage.id) {
                stage.command.action = Action::Cancel as i32;
            }
        }
    }

    pub fn admin(&mut self, args: &[&str], registry: &Registry, reserved: bool) -> Result<Value> {
        let [operation, run, ..] = args else {
            bail!("missing model run");
        };
        let run = RunId::try_from(hex::decode(run)?.as_slice())?;
        match args {
            ["model-prepare", _, node, rank, digest, budget, backend] => {
                let node = NodeId::try_from(hex::decode(node)?.as_slice())?;
                let rank = rank.parse::<u32>()?;
                let digest = hex::decode(digest)?;
                let budget = budget.parse::<u64>()?;
                let now = Instant::now();
                let member = registry
                    .nodes
                    .get(&node)
                    .filter(|member| member.state(now) == MemberState::Ready)
                    .filter(|member| {
                        member
                            .backends
                            .iter()
                            .any(|name| name == MODEL_STAGE_CAPABILITY)
                    })
                    .ok_or_else(|| anyhow::anyhow!("worker is not ready for model stages"))?;
                ensure!(!reserved, "collective reservation active");
                ensure!(
                    (1..=3).contains(&rank) && digest.len() == 32,
                    "invalid model rank or digest"
                );
                ensure!(
                    model_stage_backend(backend)
                        && member.backends.iter().any(|name| name == backend),
                    "backend unavailable on worker"
                );
                ensure!(
                    (1..=member.budget.usable_bytes()).contains(&budget),
                    "worker budget exceeded"
                );
                ensure!(
                    self.assignments.values().all(|stage| {
                        if stage.id == run {
                            stage.active()
                                && stage.command.rank != rank
                                && stage.command.manifest_sha256 == digest
                                && stage.command.action == Action::Prepare as i32
                        } else {
                            !stage.active()
                        }
                    }),
                    "conflicting model-stage reservation"
                );
                ensure!(
                    self.assignments
                        .get(&node)
                        .is_none_or(|stage| !stage.active()),
                    "worker already reserved"
                );
                self.assignments.insert(
                    node,
                    Assignment {
                        id: run,
                        session: member.session,
                        command: ModelStageCommand {
                            run_id: run.as_bytes().to_vec(),
                            rank,
                            manifest_sha256: digest,
                            budget_bytes: budget,
                            backend: (*backend).to_owned(),
                            action: Action::Prepare as i32,
                        },
                        state: State::Unspecified,
                        stream: Arc::new(Semaphore::new(1)),
                    },
                );
            }
            ["model-start", _] => {
                let ranks = self
                    .assignments
                    .values()
                    .filter(|stage| stage.id == run)
                    .collect::<Vec<_>>();
                ensure!(
                    !ranks.is_empty()
                        && ranks.iter().all(|stage| stage.state == State::Prepared
                            && stage.command.action == Action::Prepare as i32)
                        && (1..=ranks.len() as u32)
                            .all(|rank| ranks.iter().any(|s| s.command.rank == rank)),
                    "model ranks are not prepared"
                );
                for stage in self
                    .assignments
                    .values_mut()
                    .filter(|stage| stage.id == run)
                {
                    stage.command.action = Action::Start as i32;
                }
            }
            ["model-cancel", _] => {
                for stage in self
                    .assignments
                    .values_mut()
                    .filter(|stage| stage.id == run && stage.active())
                {
                    stage.command.action = Action::Cancel as i32;
                }
            }
            ["model-status", _] => {}
            _ => bail!("invalid {operation} arguments"),
        }
        Ok(json!({
            "stages": self.assignments.iter().filter(|(_, stage)| stage.id == run)
                .map(|(node, stage)| json!({
                    "node": hex::encode(node.as_bytes()),
                    "rank": stage.command.rank,
                    "state": format!("{:?}", stage.state)
                })).collect::<Vec<_>>()
        }))
    }

    pub fn advance(
        &mut self,
        node: NodeId,
        session: SessionId,
        report: Option<&ModelStageReport>,
    ) -> Option<ModelStageCommand> {
        let stage = self.assignments.get_mut(&node)?;
        if stage.session != session || !stage.active() {
            return None;
        }
        let action = Action::try_from(stage.command.action).ok()?;
        if let Some(next) = report
            .filter(|report| report.run_id == stage.id.as_bytes())
            .and_then(|report| State::try_from(report.state).ok())
        {
            use State::*;
            if matches!(
                (action, stage.state, next),
                (_, _, Failed)
                    | (Action::Prepare, Unspecified, Staging | Prepared)
                    | (Action::Prepare, Staging, Prepared)
                    | (Action::Start, Prepared, Running | Completed)
                    | (Action::Start, Running, Completed)
                    | (Action::Cancel, _, Cancelled | Completed)
            ) {
                stage.state = next;
            }
        }
        if !stage.active()
            || matches!(
                (action, stage.state),
                (Action::Prepare, State::Staging | State::Prepared)
                    | (Action::Start, State::Running)
            )
        {
            None
        } else {
            Some(stage.command.clone())
        }
    }

    pub fn artifact(
        &self,
        registry: &Registry,
        node: NodeId,
        session: SessionId,
        run: RunId,
    ) -> Option<&Assignment> {
        let stage = self.assignments.get(&node)?;
        (stage.id == run
            && stage.session == session
            && stage.command.action == Action::Prepare as i32
            && matches!(stage.state, State::Unspecified | State::Staging)
            && current(registry, &node, session, Instant::now()))
        .then_some(stage)
    }
}

fn current(registry: &Registry, node: &NodeId, session: SessionId, now: Instant) -> bool {
    registry.nodes.get(node).is_some_and(|member| {
        member.session == session
            && !matches!(
                member.state(now),
                MemberState::Offline | MemberState::Revoked
            )
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use infer_core::{BootId, Budget, Epoch, Registration};

    fn ready(registry: &mut Registry, node: NodeId, session: SessionId, now: Instant) {
        let budget = Budget {
            available_bytes: 1024,
            user_limit_bytes: 768,
            reserve_bytes: 256,
        };
        registry.register(
            Registration {
                node_id: node,
                boot_id: BootId::try_from(&[4; 16][..]).unwrap(),
                cpu_threads: 1,
                budget,
            },
            session,
            "test".into(),
            vec!["cpu".into(), MODEL_STAGE_CAPABILITY.into()],
            now,
        );
        registry
            .pulse(node, session, 1, budget, Default::default(), now)
            .unwrap();
    }

    #[test]
    fn model_stage_artifacts_and_dispatch_are_bound_to_the_reserved_session() {
        let now = Instant::now();
        let mut registry = Registry::new(Epoch::new(1).unwrap());
        let node = NodeId::try_from(&[1; 16][..]).unwrap();
        let other = NodeId::try_from(&[2; 16][..]).unwrap();
        let session = SessionId::try_from(&[3; 16][..]).unwrap();
        let replacement = SessionId::try_from(&[4; 16][..]).unwrap();
        let run = RunId::try_from(&[5; 16][..]).unwrap();
        let different_run = RunId::try_from(&[6; 16][..]).unwrap();
        let id = hex::encode(run.as_bytes());
        let node_id = hex::encode(node.as_bytes());
        let digest = "07".repeat(32);
        ready(&mut registry, node, session, now);
        ready(&mut registry, other, replacement, now);
        let mut stages = ModelStages::default();

        let prepare = ["model-prepare", &id, &node_id, "1", &digest, "512", "cpu"];
        assert!(stages.admin(&prepare, &registry, true).is_err());
        let mut excessive = prepare;
        excessive[5] = "513";
        assert!(stages.admin(&excessive, &registry, false).is_err());
        stages.admin(&prepare, &registry, false).unwrap();
        assert!(stages.artifact(&registry, node, session, run).is_some());
        assert!(
            stages
                .artifact(&registry, other, replacement, run)
                .is_none()
        );
        assert!(stages.artifact(&registry, node, replacement, run).is_none());
        assert!(
            stages
                .artifact(&registry, node, session, different_run)
                .is_none()
        );
        assert!(
            stages
                .admin(&["model-start", &id], &registry, false)
                .is_err()
        );

        let peer_id = hex::encode(other.as_bytes());
        let peer_prepare = ["model-prepare", &id, &peer_id, "2", &digest, "512", "cpu"];
        stages.admin(&peer_prepare, &registry, false).unwrap();
        assert_eq!(
            stages
                .artifact(&registry, other, replacement, run)
                .unwrap()
                .command
                .rank,
            2
        );

        let report = ModelStageReport {
            run_id: run.as_bytes().to_vec(),
            state: State::Prepared as i32,
        };
        assert!(stages.advance(node, replacement, Some(&report)).is_none());
        assert!(stages.advance(node, session, Some(&report)).is_none());
        assert!(stages.artifact(&registry, node, session, run).is_none());
        assert!(stages.advance(other, replacement, Some(&report)).is_none());
        stages
            .admin(&["model-start", &id], &registry, false)
            .unwrap();
        assert_eq!(
            stages.advance(node, session, Some(&report)).unwrap().action,
            Action::Start as i32
        );

        ready(&mut registry, node, replacement, now);
        stages.reconcile(&registry, now);
        assert!(stages.advance(node, replacement, Some(&report)).is_none());
        assert_eq!(
            stages
                .advance(other, replacement, Some(&report))
                .unwrap()
                .action,
            Action::Cancel as i32
        );
        assert!(
            stages
                .advance(
                    other,
                    replacement,
                    Some(&ModelStageReport {
                        state: State::Cancelled as i32,
                        ..report
                    })
                )
                .is_none()
        );
        assert!(!stages.active());
        assert_eq!(
            stages
                .admin(&["model-status", &id], &registry, false)
                .unwrap()["stages"][0]["state"],
            "Failed"
        );
    }
}
