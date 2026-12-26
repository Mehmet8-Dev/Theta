//! A bounded, per-plan QUIC star. The TLS root authenticates the cluster;
//! the fingerprint list from the control plane assigns each connection its rank.
mod activation;
mod frame;
mod matrix;
use anyhow::{Context, Result, ensure};
use futures_util::future::try_join_all;
use infer_core::{MAX_PAYLOAD_BYTES, TransferPlan};
pub use matrix::MatrixLink;
use quinn::{
    Connection, Endpoint, TransportConfig,
    crypto::rustls::{QuicClientConfig, QuicServerConfig},
};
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
use tokio::sync::{OwnedSemaphorePermit, Semaphore};

const ALPN: &[u8] = b"infer-tensor/1";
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
fn limits() -> Arc<TransportConfig> {
    let mut config = TransportConfig::default();
    config
        .max_concurrent_bidi_streams(0u32.into())
        .max_concurrent_uni_streams(1u32.into())
        .send_window(2 << 20)
        .receive_window((2u32 << 20).into())
        .stream_receive_window((2u32 << 20).into())
        .keep_alive_interval(Some(Duration::from_secs(5)))
        .max_idle_timeout(Some(Duration::from_secs(15).try_into().unwrap()));
    Arc::new(config)
}

fn rank(conn: &Connection, pins: &[Vec<u8>]) -> Result<usize> {
    let identity = conn.peer_identity().context("no TLS identity")?;
    let cert = identity
        .downcast_ref::<Vec<CertificateDer>>()
        .and_then(|v| v.first())
        .context("missing peer certificate")?;
    let digest = Sha256::digest(cert.as_ref());
    pins.iter()
        .position(|p| p[..] == digest[..])
        .context("peer outside plan")
}

fn server_config(
    roots: RootCertStore,
    chain: Vec<CertificateDer<'static>>,
    key: PrivateKeyDer<'static>,
) -> Result<quinn::ServerConfig> {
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
    let mut config = quinn::ServerConfig::with_crypto(Arc::new(QuicServerConfig::try_from(tls)?));
    config.transport_config(limits());
    Ok(config)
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
            let mut config = quinn::ClientConfig::new(Arc::new(QuicClientConfig::try_from(tls)?));
            config.transport_config(limits());
            let bind = match client {
                Some(ip) => SocketAddr::new(ip.into(), 0),
                None if route.hub.is_ipv4() => "0.0.0.0:0".parse()?,
                None => "[::]:0".parse()?,
            };
            let mut ep = Endpoint::client(bind)?;
            ep.set_default_client_config(config);
            ep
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
        while peers.len() + 1 < self.route.pins.len() {
            let incoming = self.endpoint.accept().await.context("listener closed")?;
            let conn = incoming.await?;
            let id = rank(&conn, &self.route.pins)? as u32;
            ensure!(
                id != 0 && !peers.iter().any(|(r, _, _)| *r == id),
                "duplicate peer"
            );
            peers.push((id, conn, vec![0; self.plan.payload_bytes as usize]));
        }
        // No more handshakes during the run.
        self.endpoint.set_server_config(None);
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
            conn.close(0u32.into(), b"verified");
        }
        self.endpoint.wait_idle().await;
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
            .connect(self.route.hub, "worker.infer")?
            .await?;
        ensure!(rank(&conn, &self.route.pins)? == 0, "unexpected hub");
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
        ensure!(
            matches!(conn.closed().await,quinn::ConnectionError::ApplicationClosed(ref c) if c.error_code==0u32.into() && c.reason.as_ref()==b"verified"),
            "missing verification"
        );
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
impl Drop for Channel {
    fn drop(&mut self) {
        self.endpoint.close(1u32.into(), b"session ended");
    }
}

#[cfg(test)]
mod tests;
