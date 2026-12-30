mod model_stage;

use anyhow::{Context, Result, ensure};
use infer_coordinator::{CAPABILITY, Program, SUM_CAPABILITY, TENSOR_BUDGET};
use infer_core::{Epoch, NodeId, PROTOCOL_MAJOR, TransferPlan};
pub use infer_device::Device;
use infer_protocol::{
    cluster::v1::{cluster_service_client::ClusterServiceClient, *},
    worker::v1::{command::Action, *},
};
use infer_transport::{Channel as DataChannel, Pool, Route};
use std::{
    sync::{Arc, Mutex},
    time::Duration,
};
use tokio::{
    sync::mpsc,
    time::{Instant, sleep, timeout},
};
use tonic::transport::Channel;

pub trait Platform: Send + Sync {
    /// A platform can share one quota with a separately hosted decoder.
    fn reserve(&self, _network: u64, _tensors: u64) -> Result<Option<Arc<dyn Send + Sync>>> {
        Ok(None)
    }
    fn resources(&self) -> (Budget, Health);
    fn prepare(&self, plan: TransferPlan, route: Route, pool: &Pool) -> Result<DataChannel>;
    fn event(&self, _state: &str) {}
    fn model_stage(&self) -> Option<&std::path::Path> {
        None
    }
}
struct Pending {
    lease: Option<Arc<dyn Send + Sync>>,
    plan: TransferPlan,
    until: Instant,
    channel: Option<DataChannel>,
    rounds: u32,
    reserved: u64,
    wire_bytes: u64,
    program: Option<Program>,
    tensors: infer_tensor::Pool,
    available_before: usize,
}
impl Pending {
    // A terminal report may only leave after the data task has joined and
    // both prepared and running reservations have been returned.
    fn release(self, pool: &Pool) -> Result<()> {
        drop(self.channel);
        let active = self.tensors.usage().active_bytes;
        let available = pool.available();
        ensure!(
            active == 0 && available == self.available_before,
            "worker reservation leak"
        );
        #[cfg(feature = "fault-injection")]
        eprintln!(
            "B6 released {:?} {} {} {}",
            self.plan.run_id.as_bytes(),
            self.available_before,
            available,
            active
        );
        Ok(())
    }
}
pub struct Worker<P> {
    pub platform: P,
    pub device: Arc<Mutex<Device>>,
    pub pool: Pool,
    pub node: NodeId,
    pub boot: Vec<u8>,
}
impl<P: Platform> Worker<P> {
    fn backend(&self) -> Result<String> {
        let dev = self
            .device
            .lock()
            .map_err(|_| anyhow::anyhow!("device unavailable"))?;
        Ok(dev.label().to_owned())
    }
    fn prepare(
        &self,
        plan: TransferPlan,
        req: &Prepare,
        budget: &Budget,
        session: &[u8],
    ) -> Result<Pending> {
        let until = Instant::now() + Duration::from_millis(plan.timeout_ms.into());
        let program = req
            .graph
            .as_ref()
            .map(|_| Program::compile(req, session))
            .transpose()?;
        let available_before = self.pool.available();
        let mut reserved = plan.payload_bytes;
        let lease;
        let channel = if req.hub_addr.is_empty() {
            lease = self.platform.reserve(reserved, 0)?;
            ensure!(
                req.rounds == 0 && req.certificate_sha256.is_empty(),
                "incomplete route"
            );
            None
        } else {
            let hub = req.hub_addr.parse()?;
            reserved = infer_transport::required(&plan)?;
            if program.is_some() {
                reserved += TENSOR_BUDGET as u64;
            }
            ensure!(
                reserved <= infer_core::Budget::from(budget).usable_bytes(),
                "insufficient buffer budget"
            );
            let network = infer_transport::required(&plan)?;
            lease = self.platform.reserve(network, reserved - network)?;
            let route = Route {
                hub,
                pins: req.certificate_sha256.clone(),
                rounds: req.rounds,
            };
            Some(self.platform.prepare(plan.clone(), route, &self.pool)?)
        };
        Ok(Pending {
            lease,
            available_before,
            tensors: infer_tensor::Pool::new(TENSOR_BUDGET),
            plan,
            until,
            channel,
            rounds: req.rounds,
            reserved,
            wire_bytes: program
                .as_ref()
                .map_or(0, |p| p.mode.wire_bytes(p.rank, p.count)),
            program,
        })
    }
    pub async fn session(&self, channel: Channel) -> Result<()> {
        let mut client = ClusterServiceClient::new(channel);
        let backend = self.backend()?;
        self.platform.event(&format!("backend={backend}"));
        let mut backends = vec![
            "cpu".into(),
            CAPABILITY.into(),
            SUM_CAPABILITY.into(),
            backend,
        ];
        if self.platform.model_stage().is_some() {
            backends.push(infer_protocol::MODEL_STAGE_CAPABILITY.into());
            if infer_transport::thunderbolt_compiled() {
                backends.push(infer_protocol::MODEL_STAGE_RDMA_CAPABILITY.into());
            }
        }
        let req = RegisterRequest {
            protocol_major: PROTOCOL_MAJOR,
            node_id: self.node.as_bytes().to_vec(),
            boot_id: self.boot.clone(),
            capabilities: Some(Capabilities {
                cpu_threads: std::thread::available_parallelism()?.get() as u32,
                backends,
                budget: Some(self.platform.resources().0),
            }),
        };
        let max_wait = Duration::from_secs(5);
        let session = timeout(max_wait, client.register(req)).await??.into_inner();
        let epoch = Epoch::new(session.epoch)?;
        ensure!(
            session.heartbeat_ms > 0
                && session.heartbeat_ms < session.lease_ms
                && session.lease_ms <= 30000,
            "invalid lease"
        );
        let (tx, rx) = mpsc::channel(1);
        let mut acks = timeout(
            max_wait,
            client.heartbeat(tokio_stream::wrappers::ReceiverStream::new(rx)),
        )
        .await??
        .into_inner();
        self.platform.event("ready");
        let mut held: Option<Pending> = None;
        let mut transfer = tokio::task::JoinSet::<Result<(Vec<u64>, Option<GraphResult>)>>::new();
        let mut report = None;
        let mut model = model_stage::ModelStage::default();
        for seq in 1u64.. {
            let (budget, health) = self.platform.resources();
            if let Some(job) = &held {
                if infer_core::Budget::from(&budget).usable_bytes() <= job.reserved {
                    job.tensors.trim();
                }
                if job.until <= Instant::now()
                    || job.reserved > infer_core::Budget::from(&budget).usable_bytes()
                {
                    transfer.shutdown().await;
                    report = Some(reply(&job.plan, seq, Phase::Failed));
                    held.take().unwrap().release(&self.pool)?;
                    self.platform.event("failed");
                } else if let Some(result) = transfer.try_join_next() {
                    let mut outcome = reply(&job.plan, seq, Phase::Failed);
                    match result {
                        Ok(Ok((samples, graph))) => {
                            outcome.phase = Phase::Completed as i32;
                            outcome.verified = true;
                            outcome.bytes_transferred = if graph.is_some() {
                                job.wire_bytes
                            } else {
                                job.reserved * 2 * job.rounds as u64
                            };
                            outcome.graph_result = graph;
                            outcome.elapsed_us = samples;
                        }
                        Ok(Err(e)) => eprintln!("TCP transfer failed: {e}"),
                        Err(_) => eprintln!("transfer task interrupted"),
                    }
                    held.take().unwrap().release(&self.pool)?;
                    self.platform.event(&format!("backend={}", self.backend()?));
                    self.platform.event(if outcome.verified {
                        "completed"
                    } else {
                        "failed"
                    });
                    report = Some(outcome);
                }
            }
            let pulse = Pulse {
                session_id: session.session_id.clone(),
                seq,
                budget: Some(budget),
                health: Some(health),
                report: report.take(),
                epoch: epoch.get(),
                model_stage: model.report(),
            };
            let ack = timeout(max_wait, async {
                tx.send(pulse).await?;
                acks.message().await?.context("stream closed")
            })
            .await??;
            epoch.require(ack.epoch)?;
            ensure!(ack.ack_seq == seq, "stale ack");
            if let Some(command) = ack.model_stage {
                ensure!(
                    held.is_none() && ack.command.is_none(),
                    "overlapping rank allocations"
                );
                model
                    .command(
                        command,
                        self.platform.model_stage(),
                        &client,
                        &session.session_id,
                        infer_core::Budget::from(&budget).usable_bytes(),
                    )
                    .await?;
            }
            match ack.command.and_then(|c| c.action) {
                Some(Action::Prepare(req)) => {
                    let plan =
                        infer_protocol::validate_prepare(&req, self.node, epoch, (&budget).into())?;
                    ensure!(held.is_none() && !model.active(), "already reserved");
                    match self.prepare(plan.clone(), &req, &budget, &session.session_id) {
                        Ok(job) => {
                            report = Some(reply(&plan, seq + 1, Phase::Ready));
                            held = Some(job);
                            self.platform.event("prepared");
                            #[cfg(feature = "fault-injection")]
                            {
                                eprintln!("B6 reserved");
                                infer_collectives::checkpoint("prepare");
                            }
                        }
                        Err(e) => {
                            eprintln!("reservation rejected: {e}");
                            self.platform.event("failed");
                            report = Some(reply(&plan, seq + 1, Phase::Rejected));
                        }
                    }
                }
                Some(Action::Cancel(cancel)) => {
                    epoch.require(cancel.epoch)?;
                    if let Some(job) = &held {
                        if cancel.run_id == job.plan.run_id.as_bytes() {
                            transfer.shutdown().await;
                            report = Some(reply(&job.plan, seq + 1, Phase::Cancelled));
                            held.take().unwrap().release(&self.pool)?;
                            self.platform.event("cancelled");
                        }
                    }
                }
                Some(Action::Start(start)) => {
                    epoch.require(start.epoch)?;
                    let job = held.as_mut().context("start without a reservation")?;
                    ensure!(
                        job.plan.run_id.as_bytes() == start.run_id.as_slice()
                            && job.plan.plan_hash == start.plan_hash.as_slice(),
                        "plan mismatch"
                    );
                    if let Some(channel) = job.channel.take() {
                        self.platform.event("running");
                        let program = job.program.take();
                        let hash = job.plan.plan_hash;
                        let until = job.until;
                        let tensors = job.tensors.clone();
                        let device = self.device.clone();
                        let lease = job.lease.clone();
                        transfer.spawn(async move {
                            // Keep the charge through cancellation and session teardown.
                            let _lease = lease;
                            if let Some(program) = program {
                                let report = tokio::time::timeout_at(
                                    until,
                                    infer_collectives::execute(
                                        channel, program, hash, tensors, device,
                                    ),
                                )
                                .await??;
                                Ok((vec![], Some(report)))
                            } else {
                                Ok((
                                    channel
                                        .run(until.saturating_duration_since(Instant::now()))
                                        .await?,
                                    None,
                                ))
                            }
                        });
                    }
                }
                None => {}
            }
            sleep(Duration::from_millis(session.heartbeat_ms.into())).await;
        }
        Ok(())
    }
}
fn reply(plan: &TransferPlan, seq: u64, phase: Phase) -> Report {
    Report {
        run_id: plan.run_id.as_bytes().to_vec(),
        epoch: plan.epoch.get(),
        rank: plan.rank,
        seq,
        phase: phase as i32,
        ..Default::default()
    }
}
