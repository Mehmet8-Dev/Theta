//! A bounded, per-plan TCP star. The TLS root authenticates the cluster;
//! the fingerprint list from the control plane assigns each connection its rank.
mod activation;
pub mod collective;
mod frame;
mod matrix;
mod rdma;
mod shared;
use anyhow::{Context, Result, ensure};
use futures_util::future::try_join_all;
use infer_core::{MAX_PAYLOAD_BYTES, TransferPlan};
pub use matrix::{EncodedSequence, MatrixLink, PeerPath};
pub use rdma::{Observation as RdmaObservation, SharedSpan, admit_thunderbolt_port};
pub use shared::SharedRegion;

/// Whether the stage was built against an Apple SDK with the Verbs ABI.
pub const fn thunderbolt_compiled() -> bool {
    cfg!(theta_tb_verbs)
}

mod tcp;
use rustls::{
    RootCertStore,
    pki_types::{CertificateDer, PrivateKeyDer, pem::PemObject},
};
use sha2::{Digest, Sha256};
use std::{
    net::SocketAddr,
    sync::Arc,
    time::{Duration, Instant},
};
use tcp::Endpoint;
use tokio::sync::{OwnedSemaphorePermit, Semaphore};

const ALPN: &[u8] = b"theta-tcp/2";
const MAX_CONNECTION_BYTES: u64 = 32 << 20;
#[derive(Clone)]
pub struct Pool(Arc<Semaphore>);
impl Pool {
    pub fn new(bytes: u64) -> Self {
        Self(Arc::new(Semaphore::new(
            bytes.min(Semaphore::MAX_PERMITS as u64) as usize,
        )))
    }
    pub fn available(&self) -> usize {
        self.0.available_permits()
    }
    fn reserve(&self, bytes: u64) -> Result<OwnedSemaphorePermit> {
        self.0
            .clone()
            .try_acquire_many_owned(bytes.try_into()?)
            .context("buffer budget exhausted")
    }
}

pub struct Route {
    pub hub: SocketAddr,
    pub pins: Vec<Vec<u8>>,
    pub rounds: u32,
}
pub struct Channel {
    endpoint: Endpoint,
    route: Route,
    plan: TransferPlan,
    _reservation: OwnedSemaphorePermit,
}
pub fn required(p: &TransferPlan) -> Result<u64> {
    ensure!(
        (1..=MAX_PAYLOAD_BYTES).contains(&p.payload_bytes)
            && p.payload_bytes <= MAX_CONNECTION_BYTES,
        "invalid payload"
    );
    ensure!(
        (2..=256).contains(&p.peers.len()) && (p.rank as usize) < p.peers.len(),
        "invalid ranks"
    );
    Ok(p.payload_bytes
        * if p.rank == 0 {
            p.peers.len() as u64 - 1
        } else {
            1
        })
}
fn server_config(
    roots: RootCertStore,
    chain: Vec<CertificateDer<'static>>,
    key: PrivateKeyDer<'static>,
) -> Result<rustls::ServerConfig> {
    #[allow(deprecated)]
    let provider = Arc::new(rustls::crypto::ring::default_provider());
    let verifier = rustls::server::WebPkiClientVerifier::builder_with_provider(
        Arc::new(roots),
        provider.clone(),
    )
    .build()?;
    let mut tls = rustls::ServerConfig::builder_with_provider(provider)
        .with_protocol_versions(&[&rustls::version::TLS13])?
        .with_client_cert_verifier(verifier)
        .with_single_cert(chain, key)?;
    tls.alpn_protocols = vec![ALPN.to_vec()];
    Ok(tls)
}

impl Channel {
    /// The PEM bundle contains the worker key, leaf and cluster root, in that order.
    pub fn prepare(plan: TransferPlan, route: Route, pem: &[u8], pool: &Pool) -> Result<Self> {
        Self::prepare_bound(plan, route, pem, pool, None)
    }
    pub fn prepare_bound(
        plan: TransferPlan,
        route: Route,
        pem: &[u8],
        pool: &Pool,
        client: Option<std::net::Ipv4Addr>,
    ) -> Result<Self> {
        let certs = CertificateDer::pem_slice_iter(pem).collect::<Result<Vec<_>, _>>()?;
        Self::open(
            plan,
            route,
            certs,
            Some(PrivateKeyDer::from_pem_slice(pem)?),
            None,
            pool,
            client,
        )
    }
    /// Bind each verified tether independently. Never expose a wildcard listener.
    pub fn add_tether(&mut self, ip: std::net::Ipv4Addr) -> Result<()> {
        ensure!(
            self.plan.rank == 0 && !ip.is_unspecified() && !ip.is_loopback(),
            "invalid tether"
        );
        self.endpoint
            .add_listener(SocketAddr::new(ip.into(), self.route.hub.port()))
    }
    pub fn mobile(
        plan: TransferPlan,
        route: Route,
        certs: Vec<CertificateDer<'static>>,
        resolver: Arc<dyn rustls::client::ResolvesClientCert>,
        pool: &Pool,
    ) -> Result<Self> {
        ensure!(plan.rank != 0, "mobile worker cannot act as hub");
        Self::open(plan, route, certs, None, Some(resolver), pool, None)
    }
    fn open(
        plan: TransferPlan,
        route: Route,
        certs: Vec<CertificateDer<'static>>,
        key: Option<PrivateKeyDer<'static>>,
        resolver: Option<Arc<dyn rustls::client::ResolvesClientCert>>,
        pool: &Pool,
        client: Option<std::net::Ipv4Addr>,
    ) -> Result<Self> {
        let bytes = required(&plan)?;
        ensure!(
            (1..=1000).contains(&route.rounds) && route.pins.len() == plan.peers.len(),
            "invalid route"
        );
        for (i, pin) in route.pins.iter().enumerate() {
            ensure!(
                pin.len() == 32 && !route.pins[..i].contains(pin),
                "invalid certificate list"
            );
        }
        ensure!(certs.len() == 2, "expected leaf and CA");
        ensure!(
            route.pins[plan.rank as usize][..] == Sha256::digest(&certs[0])[..],
            "local certificate mismatch"
        );
        let mut roots = RootCertStore::empty();
        roots.add(certs[1].clone())?;
        let chain = vec![certs[0].clone()];

        let reservation = pool.reserve(bytes)?;
        #[allow(
            deprecated,
            reason = "Use the same ring provider as the Tonic control channel"
        )]
        let provider = Arc::new(rustls::crypto::ring::default_provider());
        let endpoint = if plan.rank == 0 {
            let config = server_config(roots, chain, key.context("hub key")?)?;
            Endpoint::server(config, route.hub)?
        } else {
            let builder = rustls::ClientConfig::builder_with_provider(provider)
                .with_protocol_versions(&[&rustls::version::TLS13])?
                .with_root_certificates(roots);
            let mut tls = if let Some(r) = resolver {
                builder.with_client_cert_resolver(r)
            } else {
                builder.with_client_auth_cert(chain, key.context("client key")?)?
            };
            tls.alpn_protocols = vec![ALPN.to_vec()];
            let bind = match client {
                Some(ip) => SocketAddr::new(ip.into(), 0),
                None if route.hub.is_ipv4() => "0.0.0.0:0".parse()?,
                None => "[::]:0".parse()?,
            };
            Endpoint::Client(bind, Arc::new(tls).into())
        };
        Ok(Self {
            endpoint,
            plan,
            route,
            _reservation: reservation,
        })
    }

    async fn hub(&self) -> Result<Vec<u64>> {
        let setup = Instant::now();
        let mut peers = Vec::new();
        for (id, conn) in self
            .endpoint
            .accept(&self.plan, &self.route, self.route.pins.len() - 1)
            .await?
        {
            peers.push((id as u32, conn, vec![0; self.plan.payload_bytes as usize]));
        }
        let setup_us = setup.elapsed().as_micros();
        let mut samples = vec![];
        let mut trace = String::from(
            "iteration,elapsed_us,verify_us,last_rank,setup_us,buffer_bytes,seed,offset_us\n",
        );
        let reserved = required(&self.plan)?;
        let seed = self.plan.plan_hash[0] ^ self.plan.run_id.as_bytes()[0];
        for seq in 1..=self.route.rounds as u64 {
            for (rank, _, data) in &mut peers {
                let pattern = frame::pattern(&self.plan, *rank, seq);
                for chunk in data.chunks_mut(256) {
                    chunk.copy_from_slice(&pattern[..chunk.len()]);
                }
            }
            let start = Instant::now();
            let arrivals = try_join_all(peers.iter_mut().map(|(r, c, buf)| async move {
                frame::send(c, &self.plan, *r, seq, false, buf).await?;
                frame::receive(c.accept_uni().await?, &self.plan, *r, seq, true, buf).await?;
                Ok::<_, anyhow::Error>((start.elapsed(), *r))
            }))
            .await?;
            let us = start.elapsed().as_micros() as u64;
            for (r, _, buf) in &peers {
                frame::verify(buf, &frame::pattern(&self.plan, *r, seq))?;
            }
            let verify_us = start.elapsed().as_micros().saturating_sub(us as u128);
            let rank = arrivals.iter().max().context("empty group")?.1;
            let offset = setup.elapsed().as_micros();
            use std::fmt::Write;
            writeln!(
                trace,
                "{seq},{us},{verify_us},{rank},{setup_us},{reserved},{seed},{offset}"
            )?;
            samples.push(us);
        }
        for (_, conn, _) in peers {
            conn.verify(true).await?;
        }
        if let Some(dir) = std::env::var_os("WORKER_BENCH_DIR") {
            let id = self
                .plan
                .run_id
                .as_bytes()
                .iter()
                .map(|b| format!("{b:02x}"))
                .collect::<String>();
            let path = std::path::PathBuf::from(dir).join(format!("{id}.csv"));
            if let Err(e) = tokio::fs::write(path, trace).await {
                eprintln!("benchmark trace unavailable: {e}");
            }
        }
        Ok(samples)
    }
    async fn leaf(&self) -> Result<Vec<u64>> {
        let conn = self
            .endpoint
            .connect(self.route.hub, &self.plan, &self.route, 0)
            .await?;
        let mut buf = Vec::new();
        for seq in 1..=self.route.rounds as u64 {
            frame::receive(
                conn.accept_uni().await?,
                &self.plan,
                self.plan.rank,
                seq,
                false,
                &mut buf,
            )
            .await?;
            frame::send(&conn, &self.plan, self.plan.rank, seq, true, &buf).await?;
        }
        conn.verify(false).await?;
        Ok(vec![])
    }
    pub async fn run(self, remaining: Duration) -> Result<Vec<u64>> {
        tokio::time::timeout(remaining, async {
            if self.plan.rank == 0 {
                self.hub().await
            } else {
                self.leaf().await
            }
        })
        .await?
    }
}
#[cfg(test)]
mod tests;
