//! P0 worker: keep the control loop responsive during bounded TCP benchmarks.
use anyhow::{Context, Result, ensure};
use infer_core::{NodeId, TransferPlan};
use infer_identity::{Credentials, enrolled_root, random};
use infer_protocol::cluster::v1::{Budget, Health};
use infer_transport::{Channel as DataChannel, Pool, Route};
use infer_worker::{Platform, Worker};
use std::{
    env, fs,
    path::{Path, PathBuf},
    time::Duration,
};
use tokio::time::sleep;
use tonic::transport::{Certificate, ClientTlsConfig, Endpoint, Identity};
struct Desktop {
    pem: Vec<u8>,
    hub: Option<std::net::SocketAddr>,
    limit: u64,
    reserve: u64,
    stage: Option<PathBuf>,
}
impl Platform for Desktop {
    fn model_stage(&self) -> Option<&Path> {
        self.stage.as_deref()
    }

    fn resources(&self) -> (Budget, Health) {
        let b = infer_resource_manager::budget(self.limit, self.reserve);
        let (battery_percent, charging) = infer_resource_manager::battery();
        (
            Budget {
                available_bytes: b.available_bytes,
                user_limit_bytes: b.user_limit_bytes,
                reserve_bytes: b.reserve_bytes,
            },
            Health {
                battery_percent,
                charging,
                temperature_millicelsius: infer_resource_manager::temperature(),
            },
        )
    }
    fn prepare(&self, p: TransferPlan, r: Route, pool: &Pool) -> Result<DataChannel> {
        ensure!(
            p.rank != 0 || self.hub == Some(r.hub),
            "hub address not enabled locally"
        );
        DataChannel::prepare(p, r, &self.pem, pool)
    }
}
fn bytes(key: &str, default: u64) -> Result<u64> {
    let mib = env::var(key).map_or(Ok(default), |v| v.parse::<u64>())?;
    mib.checked_mul(1 << 20).context("invalid MiB value")
}
#[tokio::main]
async fn main() -> Result<()> {
    let args: Vec<_> = env::args().skip(1).collect();
    if let [command, backend] = args.as_slice() {
        if command == "--probe" {
            let device = infer_worker::Device::new(backend)?;
            println!("{}", device.name());
            return Ok(());
        }
    }
    let [addr, path] = args.as_slice() else {
        anyhow::bail!("worker-daemon IP:port WORKER.pem | --probe BACKEND")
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
    let stage = env::var_os("THETA_MODEL_STAGE").map(PathBuf::from);
    if let Some(path) = &stage {
        ensure!(
            path.is_absolute() && path.is_file(),
            "THETA_MODEL_STAGE must name an installed stage"
        );
    }
    let device =
        infer_worker::Device::logged(&env::var("THETA_BACKEND").unwrap_or_else(|_| "auto".into()))?;
    anyhow::ensure!(
        env::var_os("WORKER_QUIC_ADDR").is_none(),
        "Obsolete worker address. Set WORKER_TCP_ADDR"
    );
    let worker = Worker {
        device: std::sync::Arc::new(std::sync::Mutex::new(device)),
        platform: Desktop {
            pem,
            hub: env::var("WORKER_TCP_ADDR")
                .ok()
                .map(|s| s.parse())
                .transpose()?,
            limit,
            reserve: bytes("WORKER_RESERVE_MIB", 16)?,
            stage,
        },
        pool: Pool::new(limit),
        node,
        boot: hex::decode(random::<16>()?)?,
    };
    loop {
        if let Err(e) = (async { worker.session(channel.connect().await?).await }).await {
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
