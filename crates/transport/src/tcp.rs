//! TLS 1.3 over two persistent TCP lanes. The second handshake is bound to
//! the first by TLS exporter material, never by the source port or IP alone.
use super::{ALPN, Route};
use anyhow::{Context, Result, bail, ensure};
use bytes::Bytes;
use infer_core::TransferPlan;
use sha2::{Digest, Sha256};
use std::{
    collections::BTreeMap,
    net::SocketAddr,
    sync::{
        Arc,
        atomic::{AtomicBool, AtomicU64, Ordering},
    },
    time::Duration,
};
use tokio::{
    io::{self, AsyncReadExt, AsyncWriteExt},
    net::{TcpListener, TcpSocket, TcpStream},
    sync::{Mutex, OwnedMutexGuard},
    time::timeout,
};
use tokio_rustls::{TlsAcceptor, TlsConnector, TlsStream};

type Socket = TlsStream<TcpStream>;
const MAX: usize = 32 << 20;
const CONTROL: usize = 131072 + 4096;
const LIMIT: Duration = Duration::from_secs(30);

pub(super) enum Endpoint {
    Server(Vec<TcpListener>, TlsAcceptor),
    Client(SocketAddr, TlsConnector),
}
impl Endpoint {
    pub fn server(config: rustls::ServerConfig, addr: SocketAddr) -> Result<Self> {
        let socket = if addr.is_ipv4() {
            TcpSocket::new_v4()?
        } else {
            TcpSocket::new_v6()?
        };
        socket.set_reuseaddr(true)?;
        socket.bind(addr)?;
        Ok(Self::Server(
            vec![socket.listen(32)?],
            Arc::new(config).into(),
        ))
    }
    pub fn add_listener(&mut self, addr: SocketAddr) -> Result<()> {
        let Self::Server(listeners, _) = self else {
            bail!("client cannot listen")
        };
        let socket = TcpSocket::new_v4()?;
        socket.set_reuseaddr(true)?;
        socket.bind(addr)?;
        listeners.push(socket.listen(8)?);
        Ok(())
    }
    pub fn local_addr(&self) -> Result<SocketAddr> {
        match self {
            Self::Server(l, _) => Ok(l[0].local_addr()?),
            Self::Client(a, _) => Ok(*a),
        }
    }
    fn identify(s: &Socket, route: &Route) -> Result<usize> {
        let tls = s.get_ref().1;
        ensure!(
            tls.alpn_protocol() == Some(ALPN),
            "incompatible TCP protocol"
        );
        let cert = tls
            .peer_certificates()
            .and_then(|c| c.first())
            .context("missing TLS certificate")?;
        let pin = Sha256::digest(cert.as_ref());
        route
            .pins
            .iter()
            .position(|p| p[..] == pin[..])
            .context("peer outside plan")
    }
    fn binding(s: &Socket) -> Result<[u8; 32]> {
        let label = b"EXPORTER-theta-tcp-pair";
        Ok(match s {
            TlsStream::Client(s) => s.get_ref().1.export_keying_material([0; 32], label, None)?,
            TlsStream::Server(s) => s.get_ref().1.export_keying_material([0; 32], label, None)?,
        })
    }
    fn hello(plan: &TransferPlan, from: usize, to: usize) -> [u8; 32] {
        let mut h = Sha256::new();
        h.update(ALPN);
        h.update(plan.run_id.as_bytes());
        h.update(plan.epoch.get().to_be_bytes());
        h.update(plan.plan_hash);
        h.update((from as u32).to_be_bytes());
        h.update((to as u32).to_be_bytes());
        h.finalize().into()
    }
    pub async fn connect(
        &self,
        addr: SocketAddr,
        plan: &TransferPlan,
        route: &Route,
        peer: usize,
    ) -> Result<Connection> {
        let Self::Client(bind, tls) = self else {
            bail!("client required")
        };
        let dial = || async {
            let mut backoff = 5;
            let s = loop {
                let socket = if bind.is_ipv4() {
                    TcpSocket::new_v4()?
                } else {
                    TcpSocket::new_v6()?
                };
                socket.bind(*bind)?;
                match socket.connect(addr).await {
                    Ok(s) => break s,
                    Err(e) if e.kind() == std::io::ErrorKind::ConnectionRefused => {
                        tokio::time::sleep(Duration::from_millis(backoff)).await;
                        backoff = (backoff * 2).min(200);
                    }
                    Err(e) => return Err(e.into()),
                }
            };
            s.set_nodelay(true)?;
            let s = Socket::Client(tls.connect("worker.infer".try_into()?, s).await?);
            ensure!(Self::identify(&s, route)? == peer, "unexpected peer");
            Ok::<Socket, anyhow::Error>(s)
        };
        timeout(LIMIT, async {
            let mut data = dial().await?;
            data.write_all(&Self::hello(plan, plan.rank as usize, peer))
                .await?;
            data.flush().await?;
            let mut ctrl = dial().await?;
            ctrl.write_all(&Self::binding(&data)?).await?;
            ctrl.flush().await?;
            ensure!(ctrl.read_u8().await? == 1, "pair rejected");
            Connection::new(data, ctrl)
        })
        .await?
    }
    pub async fn accept(
        &self,
        plan: &TransferPlan,
        route: &Route,
        count: usize,
    ) -> Result<BTreeMap<usize, Connection>> {
        let Self::Server(listener, tls) = self else {
            bail!("listener required")
        };
        timeout(LIMIT, async {
            let mut peers = BTreeMap::new();
            let mut pending = BTreeMap::<usize, Socket>::new();
            for _ in 0..2 * count {
                let (socket, _) = std::future::poll_fn(|cx| {
                    for sock in listener {
                        if let std::task::Poll::Ready(result) = sock.poll_accept(cx) {
                            return std::task::Poll::Ready(result);
                        }
                    }
                    std::task::Poll::Pending
                })
                .await?;
                socket.set_nodelay(true)?;
                let mut s = Socket::Server(tls.accept(socket).await?);
                let id = Self::identify(&s, route)?;
                ensure!(
                    id != plan.rank as usize && !peers.contains_key(&id),
                    "duplicate rank"
                );
                let mut proof = [0; 32];
                s.read_exact(&mut proof).await?;
                if let Some(data) = pending.remove(&id) {
                    ensure!(proof == Self::binding(&data)?, "control lane mismatch");
                    s.write_u8(1).await?;
                    s.flush().await?;
                    peers.insert(id, Connection::new(data, s)?);
                } else {
                    ensure!(
                        proof == Self::hello(plan, id, plan.rank as usize),
                        "unexpected plan or epoch"
                    );
                    pending.insert(id, s);
                }
            }
            ensure!(peers.len() == count, "incomplete TCP pairs");
            Ok::<_, anyhow::Error>(peers)
        })
        .await?
    }
}

struct Half<T> {
    io: T,
    seq: u64,
    scratch: Vec<u8>,
}
struct Lane {
    tx: Arc<Mutex<Half<io::WriteHalf<Socket>>>>,
    rx: Arc<Mutex<Half<io::ReadHalf<Socket>>>>,
    limit: usize,
}
impl Lane {
    fn new(socket: Socket, limit: usize) -> Self {
        let (rx, tx) = io::split(socket);
        Self {
            tx: Arc::new(Mutex::new(Half {
                io: tx,
                seq: 0,
                scratch: Vec::new(),
            })),
            rx: Arc::new(Mutex::new(Half {
                io: rx,
                seq: 0,
                scratch: Vec::new(),
            })),
            limit,
        }
    }
}
#[derive(Default)]
struct State {
    failed: AtomicBool,
    tx: AtomicU64,
    rx: AtomicU64,
}
pub(super) struct Connection {
    lanes: [Lane; 2],
    state: Arc<State>,
    local: SocketAddr,
    remote: SocketAddr,
}
impl Connection {
    fn new(data: Socket, ctrl: Socket) -> Result<Self> {
        let local = data.get_ref().0.local_addr()?;
        let remote = data.get_ref().0.peer_addr()?;
        ensure!(
            ctrl.get_ref().0.peer_addr()?.ip() == remote.ip()
                && ctrl.get_ref().0.local_addr()?.ip() == local.ip(),
            "TCP route mismatch"
        );
        Ok(Self {
            lanes: [Lane::new(data, MAX + MAX / 4), Lane::new(ctrl, CONTROL)],
            state: Arc::default(),
            local,
            remote,
        })
    }
    pub fn local_ip(&self) -> Option<std::net::IpAddr> {
        Some(self.local.ip())
    }
    pub fn remote_address(&self) -> SocketAddr {
        self.remote
    }
    pub fn bytes(&self) -> (u64, u64) {
        (
            self.state.tx.load(Ordering::Relaxed),
            self.state.rx.load(Ordering::Relaxed),
        )
    }
    pub async fn open_uni(&self) -> Result<SendStream> {
        self.send(0).await
    }
    pub async fn accept_uni(&self) -> Result<RecvStream> {
        self.recv(0).await
    }
    pub async fn send(&self, index: usize) -> Result<SendStream> {
        let lane = &self.lanes[index];
        let tx = lane.tx.clone().lock_owned().await;
        ensure!(
            !self.state.failed.load(Ordering::Acquire),
            "aborted TCP session"
        );
        Ok(SendStream {
            tx,
            state: self.state.clone(),
            left: lane.limit,
            started: false,
            done: false,
        })
    }
    pub async fn recv(&self, index: usize) -> Result<RecvStream> {
        let lane = &self.lanes[index];
        let rx = lane.rx.clone().lock_owned().await;
        ensure!(
            !self.state.failed.load(Ordering::Acquire),
            "aborted TCP session"
        );
        Ok(RecvStream {
            rx,
            state: self.state.clone(),
            left: lane.limit,
            remaining: 0,
            started: false,
            done: false,
        })
    }
    pub async fn verify(&self, hub: bool) -> Result<()> {
        if hub {
            let mut s = self.send(1).await?;
            s.write_all(b"verified").await?;
            s.finish().await?;
        } else {
            ensure!(
                self.recv(1).await?.read_to_end(8).await? == b"verified",
                "missing verification"
            );
        }
        Ok(())
    }
}

// Exactly one outstanding writer and reader per lane. A cancelled partial
// message poisons both lanes. A new authenticated session must replace them.
pub(super) struct SendStream {
    tx: OwnedMutexGuard<Half<io::WriteHalf<Socket>>>,
    state: Arc<State>,
    left: usize,
    started: bool,
    done: bool,
}
impl SendStream {
    pub fn scratch(&mut self) -> &mut Vec<u8> {
        &mut self.tx.scratch
    }

    /// Write framing and borrowed payload together. Advance all slices on
    /// partial TLS writes, without rebuilding or flattening a tensor.
    pub async fn block(&mut self, header: &[u8], body: &[u8], last: bool) -> Result<()> {
        use std::io::IoSlice;
        ensure!(!self.done, "message already finished");
        let size = header
            .len()
            .checked_add(body.len())
            .context("oversize block")?;
        self.left = self.left.checked_sub(size).context("oversize TCP frame")?;
        ensure!(size > 0 || last, "empty non-final block");
        let mut prefix = [0; 12];
        let start = if self.started {
            8
        } else {
            self.started = true;
            let seq = self.tx.seq;
            self.tx.seq = seq.checked_add(1).context("sequence overflow")?;
            prefix[..8].copy_from_slice(&seq.to_be_bytes());
            0
        };
        prefix[8..].copy_from_slice(&(size as u32).to_be_bytes());
        let end = if last && size != 0 {
            &[0u8; 4][..]
        } else {
            &[]
        };
        let mut parts = [
            IoSlice::new(&prefix[start..]),
            IoSlice::new(header),
            IoSlice::new(body),
            IoSlice::new(end),
        ];
        let mut rest = &mut parts[..];
        timeout(LIMIT, async {
            while !rest.is_empty() {
                IoSlice::advance_slices(&mut rest, 0);
                if rest.is_empty() {
                    break;
                }
                let n = self.tx.io.write_vectored(rest).await?;
                ensure!(n != 0, "TCP write stalled");
                IoSlice::advance_slices(&mut rest, n);
            }
            if last {
                self.tx.io.flush().await?;
            }
            Ok::<_, anyhow::Error>(())
        })
        .await??;
        self.state.tx.fetch_add(size as u64, Ordering::Relaxed);
        self.done = last;
        Ok(())
    }
    pub async fn write_all(&mut self, b: &[u8]) -> Result<()> {
        if b.is_empty() {
            return Ok(());
        }
        self.block(&[], b, false).await
    }
    #[cfg(test)]
    pub async fn write_chunk(&mut self, b: Bytes) -> Result<()> {
        self.write_all(&b).await
    }
    pub async fn finish(mut self) -> Result<()> {
        if !self.done {
            self.block(&[], &[], true).await?;
        }
        Ok(())
    }
}
pub(super) struct RecvStream {
    rx: OwnedMutexGuard<Half<io::ReadHalf<Socket>>>,
    state: Arc<State>,
    left: usize,
    remaining: usize,
    started: bool,
    done: bool,
}
pub(super) struct Chunk {
    pub bytes: Bytes,
}
impl RecvStream {
    /// No request deadline is active while a server waits for a new job.
    /// Once the first byte arrives even the remaining prefix is time bounded.
    pub async fn wait_request(&mut self) -> Result<()> {
        ensure!(!self.started, "request already started");
        self.started = true;
        let mut raw = [0; 8];
        raw[0] = self.rx.io.read_u8().await?;
        timeout(LIMIT, self.rx.io.read_exact(&mut raw[1..])).await??;
        ensure!(
            u64::from_be_bytes(raw) == self.rx.seq,
            "unexpected request sequence"
        );
        self.rx.seq = self.rx.seq.checked_add(1).context("sequence overflow")?;
        Ok(())
    }
    pub async fn end(&mut self) -> Result<()> {
        ensure!(self.next().await? == 0, "trailing payload");
        Ok(())
    }
    async fn next(&mut self) -> Result<usize> {
        if self.done || self.remaining > 0 {
            return Ok(self.remaining);
        }
        if !self.started {
            self.started = true;
            let seq = timeout(LIMIT, self.rx.io.read_u64()).await??;
            ensure!(seq == self.rx.seq, "unexpected frame sequence");
            self.rx.seq = seq.checked_add(1).context("sequence overflow")?;
        }
        let n = timeout(LIMIT, self.rx.io.read_u32()).await?? as usize;
        self.left = self.left.checked_sub(n).context("oversize TCP frame")?;
        self.remaining = n;
        self.done = n == 0;
        Ok(n)
    }
    pub async fn read_exact(&mut self, mut b: &mut [u8]) -> Result<()> {
        while !b.is_empty() {
            let n = self.next().await?.min(b.len());
            ensure!(n > 0, "truncated message");
            timeout(LIMIT, self.rx.io.read_exact(&mut b[..n])).await??;
            self.state.rx.fetch_add(n as u64, Ordering::Relaxed);
            self.remaining -= n;
            b = &mut b[n..];
        }
        Ok(())
    }
    pub async fn read_chunk(&mut self, max: usize, _ordered: bool) -> Result<Option<Chunk>> {
        let n = self.next().await?.min(max);
        if n == 0 {
            return Ok(None);
        }
        let mut b = vec![0; n];
        self.read_exact(&mut b).await?;
        Ok(Some(Chunk { bytes: b.into() }))
    }
    pub async fn read_to_end(&mut self, max: usize) -> Result<Vec<u8>> {
        let mut out = Vec::new();
        loop {
            let n = self.next().await?;
            if n == 0 {
                return Ok(out);
            }
            let pos = out.len();
            ensure!(n <= max - pos, "oversize message");
            out.resize(pos + n, 0);
            self.read_exact(&mut out[pos..]).await?;
        }
    }
}
impl Drop for RecvStream {
    fn drop(&mut self) {
        if self.started && !self.done {
            self.state.failed.store(true, Ordering::Release)
        }
    }
}
impl Drop for SendStream {
    fn drop(&mut self) {
        if self.started && !self.done {
            self.state.failed.store(true, Ordering::Release)
        }
    }
}
