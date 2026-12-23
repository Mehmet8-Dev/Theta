//! P0 worker: keep the control loop responsive during bounded QUIC benchmarks.
use anyhow::{Context, Result, ensure};
use infer_core::{Epoch, NodeId, PROTOCOL_MAJOR, TransferPlan};
use infer_identity::{Credentials, enrolled_root, random};
use infer_protocol::{
    cluster::v1::{cluster_service_client::ClusterServiceClient, *},
    worker::v1::{command::Action, *},
};
use infer_transport::{Channel as DataChannel, Pool, Route};
use std::{env, fs, path::Path, time::Duration};
use tokio::{
    sync::mpsc,
    time::{Instant, sleep, timeout},
};
use tonic::transport::{Certificate, ClientTlsConfig, Endpoint, Identity};

struct Pending {
    plan: TransferPlan,
    until: Instant,
    channel: Option<DataChannel>,
    rounds: u32,
    reserved: u64,
}
struct Worker {
    pem: Vec<u8>,
    hub: Option<std::net::SocketAddr>,
    pool: Pool,
    node: NodeId,
    boot: Vec<u8>,
    channel: Endpoint,
    limit: u64,
    reserve: u64,
}

impl Worker {
    fn resources(&self) -> Budget {
        let b = infer_resource_manager::budget(self.limit, self.reserve);
        Budget {
            available_bytes: b.available_bytes,
            user_limit_bytes: b.user_limit_bytes,
            reserve_bytes: b.reserve_bytes,
        }
    }
    fn prepare(&self, plan: TransferPlan, req: &Prepare, budget: &Budget) -> Result<Pending> {
        let until = Instant::now() + Duration::from_millis(plan.timeout_ms.into());
        let mut reserved = plan.payload_bytes;
        let channel = if req.hub_addr.is_empty() {
            ensure!(
                req.rounds == 0 && req.certificate_sha256.is_empty(),
                "incomplete route"
            );
            None
        } else {
            let hub = req.hub_addr.parse()?;
            if plan.rank == 0 {
                ensure!(self.hub == Some(hub), "hub address not enabled locally");
            }
            reserved = infer_transport::required(&plan)?;
            ensure!(
                reserved <= infer_core::Budget::from(budget).usable_bytes(),
                "insufficient buffer budget"
            );
            let route = Route {
                hub,
                pins: req.certificate_sha256.clone(),
                rounds: req.rounds,
            };
            Some(DataChannel::prepare(
                plan.clone(),
                route,
                &self.pem,
                &self.pool,
            )?)
        };
        Ok(Pending {
            plan,
            until,
            channel,
            rounds: req.rounds,
            reserved,
        })
    }
    async fn session(&self) -> Result<()> {
        let mut client = ClusterServiceClient::new(self.channel.connect().await?);
        let req = RegisterRequest {
            protocol_major: PROTOCOL_MAJOR,
            node_id: self.node.as_bytes().to_vec(),
            boot_id: self.boot.clone(),
            capabilities: Some(Capabilities {
                cpu_threads: std::thread::available_parallelism()?.get() as u32,
                backends: vec!["cpu".into()],
                budget: Some(self.resources()),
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
        eprintln!("registered epoch={}", epoch.get());
        let mut held: Option<Pending> = None;
        let mut transfer = tokio::task::JoinSet::<Result<Vec<u64>>>::new();
        let mut report = None;
        for seq in 1u64.. {
            let budget = self.resources();
            let (battery_percent, charging) = infer_resource_manager::battery();
            let health = Health {
                battery_percent,
                charging,
                temperature_millicelsius: infer_resource_manager::temperature(),
            };
            if let Some(job) = &held {
                if job.until <= Instant::now()
                    || job.reserved > infer_core::Budget::from(&budget).usable_bytes()
                {
                    transfer.shutdown().await;
                    report = Some(reply(&job.plan, seq, Phase::Failed));
                    held = None;
                } else if let Some(result) = transfer.try_join_next() {
                    let mut outcome = reply(&job.plan, seq, Phase::Failed);
                    match result {
                        Ok(Ok(samples)) => {
                            outcome.phase = Phase::Completed as i32;
                            outcome.verified = true;
                            outcome.bytes_transferred = job.reserved * 2 * job.rounds as u64;
                            outcome.elapsed_us = samples;
                        }
                        Ok(Err(e)) => eprintln!("QUIC transfer failed: {e}"),
                        Err(_) => eprintln!("transfer task interrupted"),
                    }
                    report = Some(outcome);
                    held = None;
                }
            }
            let pulse = Pulse {
                session_id: session.session_id.clone(),
                seq,
                budget: Some(budget),
                health: Some(health),
                report: report.take(),
                epoch: epoch.get(),
            };
            let ack = timeout(max_wait, async {
                tx.send(pulse).await?;
                acks.message().await?.context("stream closed")
            })
            .await??;
            epoch.require(ack.epoch)?;
            ensure!(ack.ack_seq == seq, "stale ack");
            match ack.command.and_then(|c| c.action) {
                Some(Action::Prepare(req)) => {
                    let plan =
                        infer_protocol::validate_prepare(&req, self.node, epoch, (&budget).into())?;
                    ensure!(held.is_none(), "already reserved");
                    match self.prepare(plan.clone(), &req, &budget) {
                        Ok(job) => {
                            report = Some(reply(&plan, seq + 1, Phase::Ready));
                            held = Some(job);
                        }
                        Err(e) => {
                            eprintln!("reservation rejected: {e}");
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
                            held = None;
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
                        transfer.spawn(
                            channel.run(job.until.saturating_duration_since(Instant::now())),
                        );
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
fn bytes(key: &str, default: u64) -> Result<u64> {
    let mib = env::var(key).map_or(Ok(default), |v| v.parse::<u64>())?;
    mib.checked_mul(1 << 20).context("invalid MiB value")
}
#[tokio::main]
async fn main() -> Result<()> {
    let args: Vec<_> = env::args().skip(1).collect();
    let [addr, path] = args.as_slice() else {
        anyhow::bail!("worker-daemon IP:port WORKER.pem")
    };
    let cred = Credentials::read(Path::new(path))?;
    let node = NodeId::try_from(hex::decode(cred.node_id()?)?.as_slice())?;
    let pem = fs::read(path)?;
    let tls = ClientTlsConfig::new()
        .domain_name("c2.infer")
        .ca_certificate(Certificate::from_pem(enrolled_root(&pem)?))
        .identity(Identity::from_pem(cred.cert.to_pem()?, pem.clone()));
    let channel =
        Endpoint::from_shared(format!("https://{}", addr.parse::<std::net::SocketAddr>()?))?
            .connect_timeout(Duration::from_secs(5))
            .tls_config(tls)?;
    let limit = bytes("WORKER_LIMIT_MIB", 256)?;
    let worker = Worker {
        pool: Pool::new(limit),
        pem,
        hub: env::var("WORKER_QUIC_ADDR")
            .ok()
            .map(|s| s.parse())
            .transpose()?,
        node,
        boot: hex::decode(random::<16>()?)?,
        channel,
        limit,
        reserve: bytes("WORKER_RESERVE_MIB", 16)?,
    };
    loop {
        if let Err(e) = worker.session().await {
            if e.downcast_ref::<tonic::Status>().is_some_and(|s| {
                matches!(
                    s.code(),
                    tonic::Code::AlreadyExists
                        | tonic::Code::Unauthenticated
                        | tonic::Code::PermissionDenied
                )
            }) {
                return Err(e);
            }
            eprintln!("session ended: {e}");
        }
        sleep(Duration::from_secs(2)).await;
    }
}
