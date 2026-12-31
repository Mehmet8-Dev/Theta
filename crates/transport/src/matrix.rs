//! Pinned star. Persistent TCP lanes, with bounded, numbered chunks.
use super::tcp::Connection;
use super::{
    Channel,
    activation::{self, Mode},
    frame,
};
use anyhow::{Context, Result, ensure};
use futures_util::future::try_join_all;
use infer_core::TransferPlan;
use std::{collections::BTreeMap, time::Instant};

const CHUNK: usize = 4096; // F32 elements
pub struct MatrixLink {
    relay: tokio::sync::Mutex<Vec<f32>>,
    pub(super) partial: tokio::sync::Mutex<Vec<f32>>,
    mode: Mode,
    stats: activation::Stats,
    block: usize,
    pub(super) sum_algorithm: Option<super::collective::Algorithm>,
    channel: Channel,
    peers: BTreeMap<usize, Connection>,
    rdma: BTreeMap<usize, super::rdma::Lane>,
    sequence_dma: bool,
}

pub struct EncodedSequence<'a> {
    pub values: usize,
    pub tag: u8,
    pub bytes: &'a [u8],
}

/// Transport observations for one directed peer connection.
#[derive(Debug, Clone, Copy)]
pub struct PeerPath {
    pub local: Option<std::net::IpAddr>,
    pub remote: std::net::SocketAddr,
}

impl Channel {
    pub async fn matrix_link(self) -> Result<MatrixLink> {
        let count = self.plan.peers.len();
        ensure!(
            (2..=5).contains(&count) && self.route.rounds == 1,
            "invalid matrix group"
        );
        let peers = if self.plan.rank == 0 {
            self.endpoint
                .accept(&self.plan, &self.route, count - 1)
                .await?
        } else {
            BTreeMap::from([(
                0,
                self.endpoint
                    .connect(self.route.hub, &self.plan, &self.route, 0)
                    .await?,
            )])
        };
        Ok(MatrixLink {
            partial: tokio::sync::Mutex::new(if count > 2 && self.plan.rank == 0 {
                vec![0.; self.plan.payload_bytes as usize / 4]
            } else {
                Vec::new()
            }),
            relay: Default::default(),
            rdma: BTreeMap::new(),
            sequence_dma: false,
            mode: Mode::Full,
            stats: Default::default(),
            block: CHUNK,
            sum_algorithm: None,
            channel: self,
            peers,
        })
    }
}

pub(super) fn elements(plan: &TransferPlan, step: u32, shape: [usize; 2]) -> Result<usize> {
    let n = shape[0].checked_mul(shape[1]).context("shape overflow")?;
    ensure!(
        step > 0 && n > 0 && n as u64 <= plan.payload_bytes / 4,
        "matrix exceeds reservation"
    );
    Ok(n)
}

fn header(
    plan: &TransferPlan,
    peer: usize,
    step: u32,
    reply: bool,
    shape: [usize; 2],
    index: usize,
    len: usize,
) -> [u8; 72] {
    let leaf = plan.rank.max(peer as u32);
    let mut h = frame::build_header::<72>(plan, leaf, index as u64 + 1, reply);
    h[6] = 2;
    h[7] = 2;
    h[32..40].copy_from_slice(&u64::from(step).to_be_bytes());
    h[56..64].copy_from_slice(&((len * 4) as u64).to_be_bytes());
    h[64..68].copy_from_slice(&(shape[0] as u32).to_be_bytes());
    h[68..].copy_from_slice(&(shape[1] as u32).to_be_bytes());
    h
}

// Token control uses a distinct type from U8 and F32. Acknowledgements bind
// the sender, run, epoch, manifest, exact KV cursor and selected vocabulary ID.
#[cfg(test)]
fn token_frame(p: &TransferPlan, leaf: u32, position: u32, token: u32, ack: bool) -> [u8; 104] {
    token_header(p, leaf, position, token, ack)
}
fn token_header<const N: usize>(
    p: &TransferPlan,
    leaf: u32,
    position: u32,
    token: u32,
    ack: bool,
) -> [u8; N] {
    let mut out = frame::build_header::<N>(p, leaf, position.into(), ack);
    out[6] = 3;
    out[56..64].copy_from_slice(&4u64.to_be_bytes());
    out[64..68].copy_from_slice(&1u32.to_be_bytes());
    out[68..100].copy_from_slice(&p.plan_hash);
    out[100..104].copy_from_slice(&token.to_be_bytes());
    out
}

fn scoped_frame(
    p: &TransferPlan,
    leaf: u32,
    step: u32,
    token: u32,
    ack: bool,
    key: [u32; 2],
) -> [u8; 112] {
    let mut row = token_header::<112>(p, leaf, step, token, ack);
    row[104..108].copy_from_slice(&key[0].to_be_bytes());
    row[108..].copy_from_slice(&key[1].to_be_bytes());
    row
}

/// Most control messages occupy a single decrypted fragment. Preserve that
/// allocation and coalesce only when a contiguous parser needs several.
async fn bounded_bytes(mut stream: super::tcp::RecvStream, limit: usize) -> Result<bytes::Bytes> {
    let Some(first) = stream.read_chunk(limit + 1, true).await? else {
        return Ok(bytes::Bytes::new());
    };
    let first = first.bytes;
    ensure!(first.len() <= limit, "oversize control");
    let mut joined = None;
    let mut used = first.len();
    while let Some(next) = stream.read_chunk(limit - used + 1, true).await? {
        used += next.bytes.len();
        ensure!(used <= limit, "oversize control");
        let out = joined.get_or_insert_with(|| {
            let mut v = bytes::BytesMut::with_capacity(used);
            v.extend_from_slice(&first);
            v
        });
        out.extend_from_slice(&next.bytes);
    }
    Ok(joined.map_or(first, bytes::BytesMut::freeze))
}

pub(super) enum Fold<'a> {
    Local(&'a mut [f32]),
    Incoming(&'a [f32]),
}

impl MatrixLink {
    /// Enable a dedicated FP32 RDMA data lane. The existing mTLS
    /// connection continues to carry lifecycle control and receive credits.
    pub async fn enable_thunderbolt(
        &mut self,
        peer: usize,
        port: &str,
        direct: bool,
    ) -> Result<()> {
        self.enable_rdma(peer, port, direct, false).await
    }

    pub async fn enable_sequence_dma(&mut self, peer: usize, port: &str) -> Result<()> {
        self.enable_rdma(peer, port, true, true).await
    }

    async fn enable_rdma(
        &mut self,
        peer: usize,
        port: &str,
        direct: bool,
        sequence: bool,
    ) -> Result<()> {
        let plan = self.transfer_plan();
        ensure!(
            (!direct || plan.peers.len() == 2)
                && (if sequence {
                    self.mode == Mode::Int8
                } else {
                    !self.compact()
                })
                && self.peers.contains_key(&peer)
                && !self.rdma.contains_key(&peer),
            "Thunderbolt RDMA requires an authenticated peer and matching activation mode"
        );
        let timeout = std::time::Duration::from_millis(u64::from(plan.timeout_ms));
        let capacity = super::rdma::capacity(plan.payload_bytes as usize)?;
        let (lane, local) = super::rdma::Lane::open(port, capacity, timeout, direct)?;
        let mut offer = [0; 38];
        offer[..32].copy_from_slice(&local);
        offer[32] = if sequence { 2 } else { u8::from(direct) };
        offer[33] = super::rdma::WIRE_VERSION;
        offer[34..].copy_from_slice(&u32::try_from(capacity)?.to_be_bytes());
        self.send_control(peer, super::rdma::HELLO_TAG, &offer)
            .await?;
        let mut remote = [0; 38];
        self.control_exact(peer, super::rdma::HELLO_TAG, &mut remote)
            .await?;
        ensure!(
            remote[32..] == offer[32..],
            "Thunderbolt mode, version or capacity disagrees"
        );
        lane.connect(remote[..32].try_into()?)?;
        // Bind this QP to the authenticated peer by exchanging a fresh
        // challenge over mTLS and receiving the peer's challenge over Verbs.
        let mut challenge = [0; 16];
        getrandom::getrandom(&mut challenge)
            .map_err(|_| anyhow::anyhow!("Thunderbolt probe randomness unavailable"))?;
        let receive = lane.begin_receive(challenge.len()).await?;
        self.send_control(peer, super::rdma::PROBE_TAG, &challenge)
            .await?;
        let mut expected = [0; 16];
        self.control_exact(peer, super::rdma::PROBE_TAG, &mut expected)
            .await?;
        let mut received = [0; 16];
        let send = lane.begin_send().await?;
        tokio::try_join!(
            send.send(&[], &challenge),
            receive.receive(&mut [], &mut received),
        )?;
        ensure!(received == expected, "Thunderbolt peer probe did not match");
        self.sequence_dma = sequence;
        self.rdma.insert(peer, lane);
        Ok(())
    }

    pub fn sequence_dma(&self) -> bool {
        self.sequence_dma
    }

    pub fn data_transport(&self) -> &'static str {
        if self.sequence_dma {
            return "tb-rdma-sequence";
        }
        match self.rdma.values().next() {
            Some(lane) if lane.direct => "tb-rdma-direct",
            Some(_) => "tb-rdma-staged",
            None => "tcp-mtls",
        }
    }

    /// Application payload bytes only. The direct tag describes the
    /// forward pipeline edge; its return edge uses authenticated TCP.
    pub fn rdma_bytes(&self) -> Option<[u64; 2]> {
        use std::sync::atomic::Ordering;
        (!self.rdma.is_empty()).then(|| {
            self.rdma.values().fold([0, 0], |[tx, rx], lane| {
                [
                    tx + lane.sent.load(Ordering::Relaxed),
                    rx + lane.received.load(Ordering::Relaxed),
                ]
            })
        })
    }

    pub fn rdma_observations(
        &self,
    ) -> impl Iterator<Item = (usize, [super::rdma::Observation; 2])> + '_ {
        self.rdma
            .iter()
            .map(|(&peer, lane)| (peer, *lane.observations.lock().unwrap()))
    }

    fn rdma_for(&self, peer: usize, step: u32, outgoing: bool) -> Option<&super::rdma::Lane> {
        let lane = self.rdma.get(&peer)?;
        if self.sequence_dma {
            return None;
        }
        if !lane.direct || (step % 16 == 3 && (self.channel.plan.rank == 0) == outgoing) {
            Some(lane)
        } else {
            None
        }
    }

    async fn send_rdma(
        &self,
        lane: &super::rdma::Lane,
        peer: usize,
        step: u32,
        shape: [usize; 2],
        bytes: &[u8],
    ) -> Result<()> {
        let transfer = lane.begin_send().await?;
        let plan = self.transfer_plan();
        let frame = header(plan, peer, step, plan.rank != 0, shape, 0, bytes.len() / 4);
        let mut credit = [0; 72];
        self.control_exact(peer, super::rdma::CREDIT_TAG, &mut credit)
            .await?;
        ensure!(
            credit == frame,
            "RDMA credit does not match the outgoing activation"
        );
        if lane.direct {
            transfer.send_direct(bytes).await?;
            // One SGE in Apple's Verbs provider. Keep all metadata on the
            // authenticated control lane so the GPU span is sent verbatim.
            self.send_control(peer, super::rdma::RECEIPT_TAG, &frame)
                .await?;
        } else {
            transfer.send(&frame, bytes).await?;
        }
        lane.observe(0, step, bytes)?;
        lane.sent
            .fetch_add(bytes.len() as u64, std::sync::atomic::Ordering::Relaxed);
        self.stats.record(0, bytes.len() / 4, bytes.len());
        Ok(())
    }

    /// Give TCP ownership of the original aligned allocation, including for
    /// a batch whose rows are acknowledged independently.
    #[cfg(target_endian = "little")]
    pub fn owned_f32(values: Vec<f32>) -> bytes::Bytes {
        struct Payload(Vec<f32>);
        impl AsRef<[u8]> for Payload {
            fn as_ref(&self) -> &[u8] {
                bytemuck::cast_slice(&self.0)
            }
        }
        bytes::Bytes::from_owner(Payload(values))
    }

    pub fn peer_path(&self, rank: usize) -> Result<PeerPath> {
        let conn = self.peers.get(&rank).context("unknown peer")?;
        Ok(PeerPath {
            local: conn.local_ip(),
            remote: conn.remote_address(),
        })
    }

    pub fn check_peer(&self, rank: usize, expected: std::net::IpAddr) -> Result<()> {
        let peer = self.peers.get(&rank).context("missing USB peer")?;
        ensure!(
            peer.remote_address().ip() == expected,
            "unexpected USB peer address"
        );
        Ok(())
    }
    pub fn set_activation_mode(&mut self, mode: &str) -> Result<()> {
        self.mode = Mode::parse(mode)?;
        Ok(())
    }
    pub fn compact(&self) -> bool {
        self.mode != Mode::Full
    }
    pub fn activation_stats(&self) -> [u64; 7] {
        self.stats.snapshot()
    }

    /// Receive a single block directly into the mapped GPU slot. Never
    /// release the slot to the decoder until both the payload and FIN pass.
    pub async fn receive_encoded(&self, peer: usize, step: u32, dst: &mut [f32]) -> Result<u8> {
        let p = &self.channel.plan;
        let width = dst.len();
        let shape = [1, width];
        ensure!(
            width <= self.block && elements(p, step, shape)? == width,
            "invalid encoded row"
        );
        let mut stream = self
            .peers
            .get(&peer)
            .context("unknown rank")?
            .accept_uni()
            .await?;
        let mut h = [0; 72];
        stream.read_exact(&mut h).await?;
        let n = self.mode.size(h[6], width)?;
        let mut expected = header(p, peer, step, peer != 0, shape, 0, width);
        expected[6] = h[6];
        expected[56..64].copy_from_slice(&(n as u64).to_be_bytes());
        ensure!(h == expected, "wrong encoded header");
        let bytes = &mut bytemuck::cast_slice_mut(dst)[..n];
        stream.read_exact(bytes).await?;
        activation::validate_wire(h[6], bytes)?;
        ensure!(
            stream.read_chunk(1, true).await?.is_none(),
            "trailing encoded data"
        );
        Ok(h[6])
    }
    pub async fn send_encoded(
        &self,
        peer: usize,
        step: u32,
        width: usize,
        tag: u8,
        data: bytes::Bytes,
    ) -> Result<()> {
        self.send_encoded_borrowed(peer, step, width, tag, &data)
            .await
    }

    pub async fn send_encoded_borrowed(
        &self,
        peer: usize,
        step: u32,
        width: usize,
        tag: u8,
        data: &[u8],
    ) -> Result<()> {
        let plan = &self.channel.plan;
        let shape = [1, width];
        ensure!(
            width <= self.block
                && elements(plan, step, shape)? == width
                && self.mode.size(tag, width)? == data.len(),
            "invalid GPU activation frame"
        );
        activation::validate_wire(tag, data)?;
        let mut h = header(plan, peer, step, plan.rank != 0, shape, 0, width);
        h[6] = tag;
        h[56..64].copy_from_slice(&(data.len() as u64).to_be_bytes());
        let mut stream = self
            .peers
            .get(&peer)
            .context("unknown tensor rank")?
            .open_uni()
            .await?;
        let len = data.len();
        stream.block(&h, data, true).await?;
        self.stats.record(tag, width, len);
        Ok(())
    }
    /// Exchange both directions in the ordered control lane before posting
    /// payload DMA. Credits attest that the peer's registered RX is posted.
    pub async fn exchange_sequence_dma(
        &self,
        peer: usize,
        step: u32,
        packet: EncodedSequence<'_>,
        target: &mut [f32],
        fp32: bool,
    ) -> Result<u8> {
        let EncodedSequence {
            values: outgoing,
            tag,
            bytes: data,
        } = packet;
        use super::rdma::{CREDIT_TAG, RECEIPT_TAG, SEQUENCE_OFFER_TAG};
        use std::sync::atomic::Ordering;

        let plan = self.transfer_plan();
        let lane = self.rdma.get(&peer).context("missing sequence DMA peer")?;
        let incoming = target.len();
        let tx_shape = [1, outgoing];
        let rx_shape = [1, incoming];
        ensure!(
            self.sequence_dma
                && lane.direct
                && step >= (1 << 30)
                && outgoing <= self.block
                && incoming <= self.block
                && elements(plan, step, tx_shape)? == outgoing
                && elements(plan, step, rx_shape)? == incoming
                && (!fp32 || tag == activation::F32)
                && self.mode.size(tag, outgoing)? == data.len(),
            "invalid sequence DMA exchange"
        );
        activation::validate_wire(tag, data)?;
        let frame = |shape, n, tag, bytes: usize, reply| {
            let mut h = header(plan, peer, step, reply, shape, 0, n);
            h[6] = tag;
            h[56..64].copy_from_slice(&(bytes as u64).to_be_bytes());
            h
        };
        let outgoing_frame = frame(tx_shape, outgoing, tag, data.len(), plan.rank != 0);
        let exchange_control = |kind, outgoing: [u8; 72]| async move {
            let mut incoming = [0; 72];
            tokio::try_join!(
                self.send_control(peer, kind, &outgoing),
                self.control_exact(peer, kind, &mut incoming),
            )?;
            Ok::<_, anyhow::Error>(incoming)
        };
        let offer = exchange_control(SEQUENCE_OFFER_TAG, outgoing_frame).await?;
        let received_tag = offer[6];
        let bytes = self.mode.size(received_tag, incoming)?;
        ensure!(
            (!fp32 || received_tag == activation::F32)
                && offer == frame(rx_shape, incoming, received_tag, bytes, peer != 0),
            "wrong sequence DMA offer"
        );
        let target = &mut bytemuck::cast_slice_mut(target)[..bytes];
        let rx = lane.begin_receive_direct(target).await?;
        let tx = lane.begin_send().await?;
        ensure!(
            exchange_control(CREDIT_TAG, offer).await? == outgoing_frame,
            "wrong sequence DMA credit"
        );
        tokio::try_join!(tx.send_direct(data), rx.receive_direct(bytes))?;
        ensure!(
            exchange_control(RECEIPT_TAG, outgoing_frame).await? == offer,
            "wrong sequence DMA receipt"
        );
        activation::validate_wire(received_tag, target)?;
        lane.observe(0, step, data)?;
        lane.observe(1, step, target)?;
        lane.sent.fetch_add(data.len() as u64, Ordering::Relaxed);
        lane.received.fetch_add(bytes as u64, Ordering::Relaxed);
        self.stats.record(tag, outgoing, data.len());
        Ok(received_tag)
    }

    // For tensor SUM both ranks must add the same two decoded values.
    // Return a sender-local reconstruction only for lossy transmission.
    pub async fn send_contribution(
        &self,
        peer: usize,
        step: u32,
        shape: [usize; 2],
        part: &mut [f32],
    ) -> Result<bool> {
        self.submit_contribution(peer, step, shape, part, None)
            .await
    }

    pub(super) async fn submit_contribution(
        &self,
        peer: usize,
        step: u32,
        shape: [usize; 2],
        part: &mut [f32],
        accepted: Option<&mut Instant>,
    ) -> Result<bool> {
        let p = &self.channel.plan;
        ensure!(
            elements(p, step, shape)? == part.len() && part.iter().all(|v| v.is_finite()),
            "invalid contribution"
        );
        if let Some(lane) = self.rdma_for(peer, step, true) {
            self.send_rdma(lane, peer, step, shape, bytemuck::cast_slice(part))
                .await?;
            if let Some(accepted) = accepted {
                *accepted = Instant::now();
            }
            return Ok(false);
        }
        let mut stream = self
            .peers
            .get(&peer)
            .context("unknown rank")?
            .open_uni()
            .await?;
        let mut changed = false;
        let mut scratch = std::mem::take(stream.scratch());
        let length = part.len();
        for (i, chunk) in part.chunks_mut(self.block).enumerate() {
            let h = header(p, peer, step, p.rank != 0, shape, i, chunk.len());
            if let Some(tag) = self
                .write_block(
                    &mut stream,
                    h,
                    chunk,
                    &mut scratch,
                    (i + 1) * self.block >= length,
                    self.mode,
                )
                .await?
            {
                activation::decode(tag, &scratch, chunk)?;
                changed = true;
            }
        }
        *stream.scratch() = scratch;
        if let Some(at) = accepted {
            *at = Instant::now();
        }
        stream.finish().await?;
        Ok(changed)
    }

    async fn write_block(
        &self,
        stream: &mut super::tcp::SendStream,
        mut h: [u8; 72],
        part: &[f32],
        scratch: &mut Vec<u8>,
        last: bool,
        mode: Mode,
    ) -> Result<Option<u8>> {
        let packed = mode.encode_into(part.iter().copied(), scratch);
        if let Some(tag) = packed {
            h[6] = tag;
            h[56..64].copy_from_slice(&(scratch.len() as u64).to_be_bytes());
            stream.block(&h, scratch, last).await?;
            self.stats.record(tag, part.len(), scratch.len());
        } else {
            #[cfg(target_endian = "little")]
            stream.block(&h, bytemuck::cast_slice(part), last).await?;
            #[cfg(target_endian = "big")]
            stream.write_all(&h).await?;
            #[cfg(target_endian = "big")]
            stream
                .write_all(
                    &part
                        .iter()
                        .flat_map(|v| v.to_le_bytes())
                        .collect::<Vec<_>>(),
                )
                .await?;
            self.stats
                .record(activation::F32, part.len(), part.len() * 4);
        }
        Ok(packed)
    }

    pub fn set_reduction_block(&mut self, bytes: usize) -> Result<()> {
        ensure!(
            matches!(bytes, 512 | 1024 | 2048 | 4096 | 8192),
            "invalid reduction block"
        );
        self.block = bytes / 4;
        Ok(())
    }
    pub fn incremental(&self) -> bool {
        self.block != CHUNK
    }

    pub fn sum_algorithm(&self) -> Option<super::collective::Algorithm> {
        self.sum_algorithm
    }

    /// Configure the TCP collective before any model traffic starts.
    pub async fn configure_sum(
        &mut self,
        requested: super::collective::Algorithm,
        pem: &[u8],
    ) -> Result<()> {
        use super::collective::Algorithm;
        let plan = self.transfer_plan();
        let n = plan.peers.len();
        let me = plan.rank as usize;
        ensure!(
            (2..=4).contains(&n)
                && me < n
                && (!self.compact() || requested == Algorithm::Ring)
                && !self.incremental()
                && self.rdma.is_empty()
                && self.sum_algorithm.is_none(),
            "alternate SUM requires two to four TCP ranks and allows compact encoding on ring only"
        );
        let algorithm = if requested == Algorithm::Recursive && !n.is_power_of_two() {
            Algorithm::Ring
        } else {
            requested
        };
        match algorithm {
            Algorithm::Ring if n > 2 => self.pipeline(pem).await?,
            // Hub links already cover XOR pairs (0,1) and (0,2).
            Algorithm::Tree if n == 4 => self.connect_leaves(pem, 1, 3).await?,
            Algorithm::Recursive if n == 4 => {
                self.connect_leaves(pem, 1, 3).await?;
                self.connect_leaves(pem, 2, 3).await?;
            }
            _ => {}
        }
        self.sum_algorithm = Some(algorithm);
        Ok(())
    }

    /// Set up consecutive leaf connections using the same pinned TCP endpoints.
    pub async fn pipeline(&mut self, pem: &[u8]) -> Result<()> {
        let n = self.channel.plan.peers.len();
        ensure!(
            n >= 3 && self.channel.plan.epoch.get() == 1,
            "invalid pipeline group"
        );
        for dest in 2..n {
            self.connect_leaves(pem, dest - 1, dest).await?;
        }
        Ok(())
    }

    /// The hub forwards observed socket addresses only. Never forward a private key.
    async fn connect_leaves(&mut self, pem: &[u8], source: usize, dest: usize) -> Result<()> {
        use rustls::pki_types::{CertificateDer, PrivateKeyDer, pem::PemObject};
        let me = self.channel.plan.rank as usize;
        if me == 0 {
            let port = u16::from_be_bytes(
                self.control(dest, 10)
                    .await?
                    .try_into()
                    .map_err(|_| anyhow::anyhow!("invalid port"))?,
            );
            let mut addr = self.peers[&dest].remote_address();
            addr.set_port(port);
            self.send_control_owned(source, 11, addr.to_string().into())
                .await?;
        } else if me == dest {
            let certs = CertificateDer::pem_slice_iter(pem).collect::<Result<Vec<_>, _>>()?;
            ensure!(certs.len() == 2, "expected leaf and root");
            let mut roots = rustls::RootCertStore::empty();
            roots.add(certs[1].clone())?;
            let config = super::server_config(
                roots,
                vec![certs[0].clone()],
                PrivateKeyDer::from_pem_slice(pem)?,
            )?;
            let addr = std::net::SocketAddr::new(
                self.peers[&0].local_ip().context("no local address")?,
                0,
            );
            let listener = super::Endpoint::server(config, addr)?;
            self.send_control(0, 10, &listener.local_addr()?.port().to_be_bytes())
                .await?;
            let incoming = listener
                .accept(&self.channel.plan, &self.channel.route, 1)
                .await?
                .remove(&source)
                .context("unexpected predecessor")?;
            self.peers.insert(source, incoming);
        } else if me == source {
            let addr = String::from_utf8(self.control(0, 11).await?)?.parse()?;
            let next = self
                .channel
                .endpoint
                .connect(addr, &self.channel.plan, &self.channel.route, dest)
                .await?;
            self.peers.insert(dest, next);
        }
        Ok(())
    }
    /// Confirm a window of independent decode rows in one round trip.
    /// The entire ordered list must match before either side publishes a token.
    pub async fn agree_window(
        &self,
        first: u32,
        scopes: &[[u32; 2]],
        choices: Option<Vec<u32>>,
        vocab: u32,
    ) -> Result<Vec<u32>> {
        let mut rows = [0; 16];
        ensure!(scopes.len() <= rows.len(), "invalid token window");
        let rows = &mut rows[..scopes.len()];
        self.agree_window_into(first, scopes, choices.as_deref(), vocab, rows)
            .await?;
        Ok(rows.to_vec())
    }

    pub async fn agree_window_into(
        &self,
        first: u32,
        scopes: &[[u32; 2]],
        choices: Option<&[u32]>,
        vocab: u32,
        output: &mut [u32],
    ) -> Result<()> {
        let p = &self.channel.plan;
        ensure!(
            (2..=4).contains(&p.peers.len())
                && first > 0
                && (2..=16).contains(&scopes.len())
                && scopes
                    .iter()
                    .enumerate()
                    .all(|(i, k)| scopes[..i].iter().all(|old| old[0] != k[0]))
                && output.len() == scopes.len()
                && (p.rank == 0) == choices.is_some(),
            "invalid token window"
        );
        let frame = |leaf: u32, index: usize, token: u32, ack: bool| -> Result<[u8; 112]> {
            ensure!(token < vocab, "invalid token");
            let step = first
                .checked_add(index as u32)
                .context("token step overflow")?;
            Ok(scoped_frame(p, leaf, step, token, ack, scopes[index]))
        };
        let len = 112 * scopes.len();
        if let Some(ids) = choices {
            ensure!(ids.len() == scopes.len(), "incomplete token window");
            let confirm = async |peer: usize| {
                let mut payload = [0; 112 * 16];
                for (i, &id) in ids.iter().enumerate() {
                    payload[112 * i..112 * (i + 1)].copy_from_slice(&frame(
                        peer as u32,
                        i,
                        id,
                        false,
                    )?);
                }
                self.send_control(peer, 14, &payload[..len]).await?;
                self.control_exact(peer, 15, &mut payload[..len]).await?;
                for (i, row) in payload[..len].chunks_exact(112).enumerate() {
                    ensure!(
                        row == frame(peer as u32, i, ids[i], true)?,
                        "window acknowledgement mismatch"
                    );
                }
                Ok::<_, anyhow::Error>(())
            };
            match p.peers.len() {
                2 => confirm(1).await?,
                3 => {
                    tokio::try_join!(confirm(1), confirm(2))?;
                }
                _ => {
                    tokio::try_join!(confirm(1), confirm(2), confirm(3))?;
                }
            }
            output.copy_from_slice(ids);
        } else {
            let mut payload = [0; 112 * 16];
            self.control_exact(0, 14, &mut payload[..len]).await?;
            for (i, row) in payload[..len].chunks_exact_mut(112).enumerate() {
                let id = u32::from_be_bytes(row[100..104].try_into()?);
                ensure!(row == frame(p.rank, i, id, false)?, "token window mismatch");
                output[i] = id;
                row.copy_from_slice(&frame(p.rank, i, id, true)?);
            }
            self.send_control(0, 15, &payload[..len]).await?;
        }
        Ok(())
    }

    async fn control_exact(&self, peer: usize, tag: u32, payload: &mut [u8]) -> Result<()> {
        let mut stream = self
            .peers
            .get(&peer)
            .context("unknown peer")?
            .recv(1)
            .await?;
        let mut header = [0; 68];
        stream.read_exact(&mut header).await?;
        ensure!(
            header == self.control_header(peer, tag, peer != 0),
            "unexpected stage control"
        );
        stream.read_exact(payload).await?;
        stream.end().await
    }

    /// The hub proposes one token. Leaves echo it only at their own KV cursor.
    pub async fn agree_token(&self, position: u32, choice: Option<u32>, vocab: u32) -> Result<u32> {
        self.agree_scoped(position, choice, vocab, None).await
    }
    /// Optional (sequence, KV position) extends the existing run, epoch,
    /// manifest and global step identity without changing legacy frames.
    pub async fn agree_scoped(
        &self,
        position: u32,
        choice: Option<u32>,
        vocab: u32,
        scope: Option<[u32; 2]>,
    ) -> Result<u32> {
        self.agree_and_seal(position, choice, vocab, scope, false)
            .await
    }
    /// The final confirmed ACK can occupy the ordered data seal. Never
    /// postpone an ACK behind a computation that depends on this token.
    pub async fn agree_and_seal(
        &self,
        position: u32,
        choice: Option<u32>,
        vocab: u32,
        scope: Option<[u32; 2]>,
        seal: bool,
    ) -> Result<u32> {
        let p = &self.channel.plan;
        let frame = |leaf, token, ack| {
            scoped_frame(p, leaf, position, token, ack, scope.unwrap_or_default())
        };
        let size = if scope.is_some() { 112 } else { 104 };
        async fn receive(conn: &Connection, size: usize) -> Result<[u8; 112]> {
            let mut stream = conn.recv(1).await?;
            let mut buf = [0; 112];
            stream.read_exact(&mut buf[..size]).await?;
            stream.end().await?;
            Ok(buf)
        }
        ensure!(
            position > 0 && (p.rank == 0) == choice.is_some(),
            "invalid token role or position"
        );
        if let Some(token) = choice {
            ensure!(token < vocab, "invalid token");
            let propose = async |leaf: usize, conn: &Connection| {
                let mut stream = conn.send(1).await?;
                stream
                    .block(&[], &frame(leaf as u32, token, false)[..size], true)
                    .await?;
                stream.finish().await?;
                let ack = if seal {
                    let mut stream = conn.recv(0).await?;
                    let mut ack = [0; 112];
                    stream.read_exact(&mut ack[..size]).await?;
                    let mut marker = [0];
                    stream.read_exact(&mut marker).await?;
                    ensure!(marker == [1], "invalid terminal receipt");
                    stream.end().await?;
                    ack
                } else {
                    receive(conn, size).await?
                };
                ensure!(
                    ack == frame(leaf as u32, token, true),
                    "incorrect token acknowledgement"
                );
                Ok::<_, anyhow::Error>(())
            };
            if self.peers.len() == 1 {
                propose(1, &self.peers[&1]).await?;
            } else {
                try_join_all(self.peers.iter().map(|(&peer, c)| propose(peer, c))).await?;
            }
            Ok(token)
        } else {
            let conn = &self.peers[&0];
            let data = receive(conn, size).await?;
            let token = u32::from_be_bytes(data[100..104].try_into()?);
            ensure!(
                token < vocab && data == frame(p.rank, token, false),
                "token or KV position mismatch"
            );
            let mut stream = conn.send(usize::from(!seal)).await?;
            stream
                .block(
                    &frame(p.rank, token, true)[..size],
                    if seal { &[1] } else { &[] },
                    true,
                )
                .await?;
            stream.finish().await?;
            Ok(token)
        }
    }

    /// Authenticated control messages use their own frame type. Request
    /// boundaries advance only after all ranks have sealed the prior pass.
    pub fn advance(&mut self, epoch: u64) -> Result<()> {
        let p = &mut self.channel.plan;
        ensure!(
            p.epoch.get().checked_add(1) == Some(epoch),
            "stale or skipped stage epoch"
        );
        p.epoch = infer_core::Epoch::new(epoch)?;
        self.stats = Default::default();
        for lane in self.rdma.values() {
            *lane.observations.lock().unwrap() = Default::default();
        }
        Ok(())
    }
    fn control_header(&self, peer: usize, tag: u32, reply: bool) -> [u8; 68] {
        let p = &self.channel.plan;
        let mut h = frame::header(p, p.rank.max(peer as u32), u64::from(tag), reply);
        h[6] = 4;
        h
    }
    pub async fn send_control(&self, peer: usize, tag: u32, data: &[u8]) -> Result<()> {
        ensure!(data.len() <= 131072, "oversize control");
        let mut stream = self
            .peers
            .get(&peer)
            .context("unknown control peer")?
            .send(1)
            .await?;
        stream
            .block(
                &self.control_header(peer, tag, self.channel.plan.rank != 0),
                data,
                true,
            )
            .await
    }
    pub async fn send_control_owned(
        &self,
        peer: usize,
        tag: u32,
        data: bytes::Bytes,
    ) -> Result<()> {
        self.send_control(peer, tag, &data).await
    }
    pub async fn control(&self, peer: usize, tag: u32) -> Result<Vec<u8>> {
        Ok(self.control_bytes(peer, tag).await?.into())
    }
    pub async fn control_bytes(&self, peer: usize, tag: u32) -> Result<bytes::Bytes> {
        let mut stream = self
            .peers
            .get(&peer)
            .context("unknown peer")?
            .recv(1)
            .await?;
        if tag == 2 && peer == 0 {
            stream.wait_request().await?;
        }
        let mut header = [0; 68];
        stream.read_exact(&mut header).await?;
        ensure!(
            header == self.control_header(peer, tag, peer != 0),
            "unexpected stage control"
        );
        bounded_bytes(stream, 131072).await
    }

    pub fn transfer_plan(&self) -> &infer_core::TransferPlan {
        &self.channel.plan
    }

    /// Plaintext application bytes, excluding TLS and TCP framing.
    pub fn tcp_bytes(&self) -> (u64, u64) {
        self.peers
            .values()
            .map(Connection::bytes)
            .fold((0, 0), |(a, b), (c, d)| (a + c, b + d))
    }
    pub async fn send(&self, step: u32, shape: [usize; 2], values: &[f32]) -> Result<()> {
        self.check_send(step, shape, values)?;
        let mut peers = self.peers.iter();
        let send = |(&peer, conn)| self.send_peer(peer, conn, step, shape, values, self.mode);
        let first = peers.next();
        let second = peers.next();
        let third = peers.next();
        ensure!(peers.next().is_none(), "oversize broadcast group");
        if let Some(first) = first {
            match (second, third) {
                (Some(b), Some(c)) => {
                    tokio::try_join!(send(first), send(b), send(c))?;
                }
                (Some(b), None) => {
                    tokio::try_join!(send(first), send(b))?;
                }
                _ => send(first).await?,
            }
        }
        Ok(())
    }
    /// A pipeline sends one activation to exactly one stage.
    pub async fn send_to(
        &self,
        peer: usize,
        step: u32,
        shape: [usize; 2],
        values: &[f32],
    ) -> Result<()> {
        self.check_send(step, shape, values)?;
        let conn = self.peers.get(&peer).context("unknown stage")?;
        self.send_peer(peer, conn, step, shape, values, self.mode)
            .await
    }
    pub(super) async fn send_fp32(
        &self,
        peer: usize,
        step: u32,
        shape: [usize; 2],
        values: &[f32],
    ) -> Result<()> {
        self.check_send(step, shape, values)?;
        let conn = self.peers.get(&peer).context("unknown collective peer")?;
        self.send_peer(peer, conn, step, shape, values, Mode::Full)
            .await
    }

    pub async fn send_vec(
        &self,
        peer: usize,
        step: u32,
        shape: [usize; 2],
        values: Vec<f32>,
    ) -> Result<()> {
        #[cfg(target_endian = "little")]
        return self
            .send_owned(peer, step, shape, Self::owned_f32(values))
            .await;
        #[cfg(target_endian = "big")]
        self.send_to(peer, step, shape, &values).await
    }
    /// Retain the activation lease through the final TLS write.
    /// Headers and block boundaries are identical to the borrowed send path.
    #[cfg(target_endian = "little")]
    pub async fn send_owned(
        &self,
        peer: usize,
        step: u32,
        shape: [usize; 2],
        payload: bytes::Bytes,
    ) -> Result<()> {
        self.send_shared(peer, step, shape, payload, false).await?;
        Ok(())
    }

    #[cfg(target_endian = "little")]
    pub fn values(data: &bytes::Bytes) -> Result<&[f32]> {
        bytemuck::try_cast_slice(data).map_err(|_| anyhow::anyhow!("unaligned local projection"))
    }

    /// Preserve the receiver's rounding for SUM without mutating any TX lease.
    #[cfg(target_endian = "little")]
    pub async fn send_shared(
        &self,
        peer: usize,
        step: u32,
        shape: [usize; 2],
        payload: bytes::Bytes,
        mirror: bool,
    ) -> Result<Option<Vec<f32>>> {
        let mut rounded: Option<Vec<f32>> = None;
        if mirror {
            Self::values(&payload)?;
        }
        let p = &self.channel.plan;
        let n = elements(p, step, shape)?;
        ensure!(
            n.checked_mul(4) == Some(payload.len()),
            "wrong owned matrix length"
        );
        ensure!(
            payload
                .chunks_exact(4)
                .all(|b| f32::from_le_bytes(b.try_into().unwrap()).is_finite()),
            "invalid matrix value"
        );
        if let Some(lane) = self.rdma_for(peer, step, true) {
            self.send_rdma(lane, peer, step, shape, &payload).await?;
            return Ok(None);
        }
        let mut stream = self
            .peers
            .get(&peer)
            .context("unknown stage")?
            .open_uni()
            .await?;
        let mut scratch = std::mem::take(stream.scratch());
        for (index, start) in (0..n).step_by(self.block).enumerate() {
            let end = (start + self.block).min(n);
            let mut h = header(p, peer, step, p.rank != 0, shape, index, end - start);
            let raw = &payload[start * 4..end * 4];
            let encoded = self.mode.encode_into(
                raw.chunks_exact(4)
                    .map(|b| f32::from_le_bytes(b.try_into().unwrap())),
                &mut scratch,
            );
            let bytes = if let Some(tag) = encoded {
                if mirror {
                    let dst = rounded.get_or_insert_with(|| Vec::with_capacity(n));
                    if dst.len() < start {
                        dst.extend_from_slice(&Self::values(&payload)?[dst.len()..start]);
                    }
                    dst.resize(end, 0.);
                    activation::decode(tag, &scratch, &mut dst[start..end])?;
                }
                h[6] = tag;
                h[56..64].copy_from_slice(&(scratch.len() as u64).to_be_bytes());
                scratch.as_slice()
            } else {
                raw
            };
            self.stats.record(h[6], end - start, bytes.len());
            stream.block(&h, bytes, end == n).await?;
        }
        *stream.scratch() = scratch;
        stream.finish().await?;
        if let Some(dst) = &mut rounded {
            dst.extend_from_slice(&Self::values(&payload)?[dst.len()..]);
        }
        Ok(rounded)
    }

    fn check_send(&self, step: u32, shape: [usize; 2], values: &[f32]) -> Result<()> {
        ensure!(
            elements(&self.channel.plan, step, shape)? == values.len(),
            "wrong matrix length"
        );
        ensure!(values.iter().all(|v| v.is_finite()), "invalid matrix value");
        Ok(())
    }

    async fn send_peer(
        &self,
        peer: usize,
        conn: &super::tcp::Connection,
        step: u32,
        shape: [usize; 2],
        values: &[f32],
        mode: Mode,
    ) -> Result<()> {
        if let Some(lane) = self.rdma_for(peer, step, true) {
            return self
                .send_rdma(lane, peer, step, shape, bytemuck::cast_slice(values))
                .await;
        }
        let plan = &self.channel.plan;
        let mut stream = conn.open_uni().await?;
        let mut scratch = std::mem::take(stream.scratch());
        for (index, part) in values.chunks(self.block).enumerate() {
            let h = header(plan, peer, step, plan.rank != 0, shape, index, part.len());
            self.write_block(
                &mut stream,
                h,
                part,
                &mut scratch,
                (index + 1) * self.block >= values.len(),
                mode,
            )
            .await?;
        }
        *stream.scratch() = scratch;
        stream.finish().await?;
        Ok(())
    }

    /// Verify a complete incoming activation before forwarding it on the
    /// next lane. Hold the bounded relay slot through the outgoing completion.
    pub async fn relay_f32(
        &self,
        source: usize,
        target: usize,
        rx_step: u32,
        tx_step: u32,
        shape: [usize; 2],
    ) -> Result<()> {
        let p = &self.channel.plan;
        ensure!(
            p.rank == 0 && source != target && !self.compact(),
            "invalid relay"
        );
        let n = elements(p, rx_step, shape)?;
        elements(p, tx_step, shape)?;
        let dest = self.peers.get(&target).context("unknown relay target")?;
        let mut payload = self.relay.lock().await;
        payload.resize(n, 0.);
        self.receive_into(source, rx_step, shape, payload.as_mut_slice(), None)
            .await?;
        self.send_peer(target, dest, tx_step, shape, &payload, self.mode)
            .await
    }

    pub async fn receive_from(
        &self,
        peer: usize,
        step: u32,
        shape: [usize; 2],
    ) -> Result<Vec<f32>> {
        let n = elements(&self.channel.plan, step, shape)?;
        self.receive_into(peer, step, shape, vec![0.; n], None)
            .await
    }
    /// Optional receiver-local application timestamps. The first byte is
    /// from the matrix header, the last is from the final payload chunk.
    /// The future owns the buffer until every chunk and FIN are verified.
    /// Cancellation or failure discards partial data instead of publishing it.
    pub async fn receive_into<B: AsMut<[f32]>>(
        &self,
        peer: usize,
        step: u32,
        shape: [usize; 2],
        buffer: B,
        stamps: Option<&mut [Instant; 2]>,
    ) -> Result<B> {
        self.receive_chunks(peer, step, shape, buffer, stamps, None)
            .await
    }
    /// Fold verified blocks into a private projection. The caller must discard
    /// that projection on any error and commit the residual only after FIN.
    pub async fn receive_chunks<B: AsMut<[f32]>>(
        &self,
        peer: usize,
        step: u32,
        shape: [usize; 2],
        buffer: B,
        stamps: Option<&mut [Instant; 2]>,
        projection: Option<&mut [f32]>,
    ) -> Result<B> {
        self.receive_fold(
            peer,
            step,
            shape,
            buffer,
            stamps,
            projection.map(Fold::Local),
        )
        .await
    }
    pub(super) async fn receive_fold<B: AsMut<[f32]>>(
        &self,
        peer: usize,
        step: u32,
        shape: [usize; 2],
        mut buffer: B,
        mut stamps: Option<&mut [Instant; 2]>,
        mut projection: Option<Fold<'_>>,
    ) -> Result<B> {
        let p = &self.channel.plan;
        let n = elements(p, step, shape)?;
        if let Some(local) = projection.as_ref() {
            ensure!(
                match local {
                    Fold::Local(v) => v.len(),
                    Fold::Incoming(v) => v.len(),
                } == n,
                "wrong reduction length"
            );
        }
        let values = buffer.as_mut();
        ensure!(values.len() == n, "incorrect receive buffer size");
        if let Some(lane) = self.rdma_for(peer, step, false) {
            let expected = header(p, peer, step, peer != 0, shape, 0, n);
            let mut frame = [0; 72];
            let start = Instant::now();
            if lane.direct {
                let transfer = lane
                    .begin_receive_direct(bytemuck::cast_slice_mut(values))
                    .await?;
                self.send_control(peer, super::rdma::CREDIT_TAG, &expected)
                    .await?;
                transfer.receive_direct(n * 4).await?;
                self.control_exact(peer, super::rdma::RECEIPT_TAG, &mut frame)
                    .await?;
            } else {
                let transfer = lane.begin_receive(frame.len() + n * 4).await?;
                self.send_control(peer, super::rdma::CREDIT_TAG, &expected)
                    .await?;
                transfer
                    .receive(&mut frame, bytemuck::cast_slice_mut(values))
                    .await?;
            }
            ensure!(
                frame == expected && values.iter().all(|v| v.is_finite()),
                "invalid Thunderbolt activation"
            );
            lane.observe(1, step, bytemuck::cast_slice(values))?;
            if let Some(stamps) = stamps {
                *stamps = [start, Instant::now()];
            }
            if let Some(fold) = projection {
                match fold {
                    Fold::Local(local) => {
                        for (dst, v) in local.iter_mut().zip(values.iter()) {
                            *dst += v;
                            ensure!(dst.is_finite(), "nonfinite SUM");
                        }
                    }
                    Fold::Incoming(local) => {
                        for (dst, v) in values.iter_mut().zip(local) {
                            *dst += v;
                            ensure!(dst.is_finite(), "nonfinite SUM");
                        }
                    }
                }
            }
            lane.received
                .fetch_add((n * 4) as u64, std::sync::atomic::Ordering::Relaxed);
            return Ok(buffer);
        }
        let mut stream = self
            .peers
            .get(&peer)
            .context("unknown rank")?
            .accept_uni()
            .await?;
        for (index, chunk) in values.chunks_mut(self.block).enumerate() {
            let len = chunk.len();
            let mut expected = header(p, peer, step, peer != 0, shape, index, len);
            let mut h = [0; 72];
            if let Some(times) = stamps.as_deref_mut().filter(|_| index == 0) {
                stream.read_exact(&mut h[..1]).await?;
                times[0] = Instant::now();
                stream.read_exact(&mut h[1..]).await?;
            } else {
                stream.read_exact(&mut h).await?;
            }
            let bytes = self.mode.size(h[6], len)?;
            expected[6] = h[6];
            expected[56..64].copy_from_slice(&(bytes as u64).to_be_bytes());
            ensure!(h == expected, "wrong matrix header");
            if h[6] == activation::F32 {
                stream.read_exact(bytemuck::cast_slice_mut(chunk)).await?;
                #[cfg(target_endian = "big")]
                for v in chunk.iter_mut() {
                    *v = f32::from_bits(u32::from_le(v.to_bits()));
                }
            } else {
                stream
                    .read_exact(&mut bytemuck::cast_slice_mut(chunk)[..bytes])
                    .await?;
                activation::expand(h[6], chunk)?;
            }
            if let Some(times) = stamps
                .as_deref_mut()
                .filter(|_| index * self.block + len == n)
            {
                times[1] = Instant::now();
            }
            ensure!(chunk.iter().all(|v| v.is_finite()), "invalid matrix value");
            if let Some(fold) = projection.as_mut() {
                let offset = index * self.block;
                let (target, source): (&mut [f32], &[f32]) = match fold {
                    Fold::Local(local) => (&mut local[offset..offset + len], chunk),
                    Fold::Incoming(local) => (chunk, &local[offset..offset + len]),
                };
                for (dst, &src) in target.iter_mut().zip(source) {
                    *dst += src;
                    ensure!(dst.is_finite(), "nonfinite partial reduction");
                }
            }
        }
        ensure!(
            stream.read_chunk(1, true).await?.is_none(),
            "trailing matrix data"
        );
        Ok(buffer)
    }

    /// A leaf seals its contribution after its last step. A second matrix
    /// instead of this marker fails the run. Wait before closing the broadcast.
    pub async fn seal(&self) -> Result<()> {
        for (&peer, conn) in &self.peers {
            if self.channel.plan.rank != 0 && peer != 0 {
                continue;
            }
            if self.channel.plan.rank == 0 {
                let mut stream = conn.recv(0).await?;
                ensure!(
                    stream.read_to_end(1).await? == [1],
                    "missing rank confirmation"
                );
            } else {
                let mut stream = conn.send(0).await?;
                stream.write_all(&[1]).await?;
                stream.finish().await?;
            }
        }
        Ok(())
    }
    pub async fn verified(self) -> Result<()> {
        if self.channel.plan.rank == 0 {
            for conn in self.peers.values() {
                conn.verify(true).await?;
            }
        } else {
            self.peers[&0].verify(false).await?;
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::tests::cluster;

    #[cfg(not(theta_tb_verbs))]
    #[tokio::test]
    async fn sequence_dma_exchanges_fp32_and_uneven_encoded_payloads() -> Result<()> {
        use super::super::rdma::Lane;
        use crate::SharedRegion;

        let (mut channels, _pool) = crate::tests::cluster(2, 4096, 1);
        let (mut a, mut b) = tokio::try_join!(
            channels.remove(0).matrix_link(),
            channels.remove(0).matrix_link(),
        )?;
        let [left, right] = Lane::mock_direct_pair(4096);
        a.rdma.insert(1, left);
        b.rdma.insert(0, right);
        for link in [&mut a, &mut b] {
            link.set_activation_mode("int8")?;
            link.sequence_dma = true;
        }
        let tx_a_owner = SharedRegion::allocate(4096, 4096)?;
        let tx_b_owner = SharedRegion::allocate(4096, 4096)?;
        let rx_a_owner = SharedRegion::allocate(4096, 4096)?;
        let rx_b_owner = SharedRegion::allocate(4096, 4096)?;
        // SAFETY: these four allocations do not alias. The transfer tickets
        // preserve exclusive ownership of the receive slices through completion.
        let (tx_a, tx_b, rx_a, rx_b) = unsafe {
            (
                std::slice::from_raw_parts_mut(tx_a_owner.address().add(4), 32),
                std::slice::from_raw_parts_mut(tx_b_owner.address(), 16),
                std::slice::from_raw_parts_mut(rx_a_owner.address().cast::<f32>(), 4),
                std::slice::from_raw_parts_mut(rx_b_owner.address().cast::<f32>(), 8),
            )
        };
        let rows_a = [1., -2., 3., 4., 5., 6., -7., 8.];
        let rows_b = [9., 10., -11., 12.];
        tx_a.copy_from_slice(bytemuck::cast_slice(&rows_a));
        tx_b.copy_from_slice(bytemuck::cast_slice(&rows_b));
        let step = 1 << 30;
        let (left, right) = tokio::try_join!(
            a.exchange_sequence_dma(
                1,
                step,
                EncodedSequence {
                    values: 8,
                    tag: 2,
                    bytes: tx_a
                },
                rx_a,
                true
            ),
            b.exchange_sequence_dma(
                0,
                step,
                EncodedSequence {
                    values: 4,
                    tag: 2,
                    bytes: tx_b
                },
                rx_b,
                true
            ),
        )?;
        assert_eq!((left, right), (2, 2));
        assert_eq!(&*rx_b, &rows_a);
        assert_eq!(&*rx_a, &rows_b);

        let (tag, encoded) = Mode::Int8.encode(&rows_a).unwrap();
        tx_a[..encoded.len()].copy_from_slice(&encoded);
        let (left, right) = tokio::try_join!(
            a.exchange_sequence_dma(
                1,
                step + 1,
                EncodedSequence {
                    values: 8,
                    tag,
                    bytes: &tx_a[..encoded.len()]
                },
                rx_a,
                false
            ),
            b.exchange_sequence_dma(
                0,
                step + 1,
                EncodedSequence {
                    values: 4,
                    tag: 2,
                    bytes: tx_b
                },
                rx_b,
                false
            ),
        )?;
        assert_eq!((left, right), (2, 7));
        assert_eq!(a.rdma_bytes(), Some([44, 32]));
        assert_eq!(
            &bytemuck::cast_slice::<f32, u8>(rx_b)[..encoded.len()],
            &encoded
        );
        let (_, [tx, rx]) = a.rdma_observations().next().unwrap();
        assert_eq!((tx.completions, rx.completions), (2, 2));
        assert_eq!((tx.host_copy_bytes, rx.host_copy_bytes), (0, 0));
        assert_eq!(tx.last_shared_span.unwrap().offset, 4);

        let (left, right) = tokio::join!(
            a.exchange_sequence_dma(
                1,
                step + 2,
                EncodedSequence {
                    values: 8,
                    tag,
                    bytes: &tx_a[..encoded.len()]
                },
                rx_a,
                false
            ),
            b.exchange_sequence_dma(
                0,
                step + 3,
                EncodedSequence {
                    values: 4,
                    tag: 2,
                    bytes: tx_b
                },
                rx_b,
                false
            ),
        );
        assert!(left.is_err() && right.is_err());
        assert_eq!(a.rdma_bytes(), Some([44, 32]));
        Ok(())
    }

    #[cfg(not(theta_tb_verbs))]
    #[tokio::test]
    async fn staged_rdma_star_preserves_rank_order_and_token_acknowledgement() -> Result<()> {
        use crate::{collective, rdma::Lane};
        let (mut channels, _) = cluster(3, 128, 1);
        let (mut hub, mut a, mut b) = tokio::try_join!(
            channels.remove(0).matrix_link(),
            channels.remove(0).matrix_link(),
            channels.remove(0).matrix_link()
        )?;
        for (rank, leaf) in [(1, &mut a), (2, &mut b)] {
            let [tx, rx] = Lane::mock_pair(128 + 72);
            hub.rdma.insert(rank, tx);
            leaf.rdma.insert(0, rx);
        }
        let shape = [1, 1];
        let call = collective::Call::new(hub.transfer_plan(), 3, shape);
        let (mut hub_rx, mut a_rx, mut b_rx) = ([0.], [0.], [0.]);
        let (h, x, y) = tokio::try_join!(
            collective::sum_into(
                &hub,
                call,
                MatrixLink::owned_f32(vec![16777216.]),
                &mut hub_rx,
                false
            ),
            collective::sum_into(
                &a,
                call,
                MatrixLink::owned_f32(vec![-16777216.]),
                &mut a_rx,
                false
            ),
            collective::sum_into(&b, call, MatrixLink::owned_f32(vec![1.]), &mut b_rx, false),
        )?;
        assert_eq!([h.sum, x.sum, y.sum], [&[1.][..]; 3]);
        assert_eq!(hub.rdma_bytes(), Some([8, 8]));
        let (_, _, relayed) = tokio::try_join!(
            a.send_to(0, 20, shape, &[7.]),
            hub.relay_f32(1, 2, 20, 19, shape),
            b.receive_from(0, 19, shape)
        )?;
        assert_eq!(relayed, [7.]);
        assert_eq!(hub.rdma_bytes(), Some([12, 12]));
        let scopes = [[0, 4], [1, 7]];
        let (h, x, y) = tokio::try_join!(
            hub.agree_window(4, &scopes, Some(vec![9, 2]), 10),
            a.agree_window(4, &scopes, None, 10),
            b.agree_window(4, &scopes, None, 10),
        )?;
        assert_eq!([h, x, y], [vec![9, 2], vec![9, 2], vec![9, 2]]);
        Ok(())
    }

    #[cfg(not(theta_tb_verbs))]
    #[tokio::test]
    async fn short_rdma_completion_aborts_the_lane_before_publication() -> Result<()> {
        use crate::rdma::{CREDIT_TAG, Lane};
        let (mut channels, _) = cluster(2, 128, 1);
        let (mut hub, mut leaf) = tokio::try_join!(
            channels.remove(0).matrix_link(),
            channels.remove(0).matrix_link()
        )?;
        let [rx, tx] = Lane::mock_pair(128 + 72);
        hub.rdma.insert(1, rx);
        leaf.rdma.insert(0, tx);
        let send_short = async {
            let mut expected = [0; 72];
            leaf.control_exact(0, CREDIT_TAG, &mut expected).await?;
            leaf.rdma[&0]
                .begin_send()
                .await?
                .send(&expected, &[0; 2])
                .await
        };
        let (receive, send) = tokio::join!(hub.receive_from(1, 3, [1, 1]), send_short);
        send?;
        assert!(receive.is_err());
        assert_eq!(hub.rdma_bytes(), Some([0, 0]));
        assert!(hub.receive_from(1, 4, [1, 1]).await.is_err());
        Ok(())
    }

    #[tokio::test]
    async fn relay_preserves_original_fragments_and_rejects_trailing_bytes() -> Result<()> {
        let (mut channels, _pool) = cluster(3, 65536, 1);
        let (hub, a, b) = tokio::try_join!(
            channels.remove(0).matrix_link(),
            channels.remove(0).matrix_link(),
            channels.remove(0).matrix_link()
        )?;
        let row: Vec<_> = (0..CHUNK + 3).map(|i| i as f32 - 100.).collect();
        let shape = [1, row.len()];
        let (_, _, result) = tokio::try_join!(
            a.send_to(0, 4, shape, &row),
            hub.relay_f32(1, 2, 4, 3, shape),
            b.receive_from(0, 3, shape)
        )?;
        assert_eq!(result, row);
        let mut bad = a.peers[&0].open_uni().await?;
        bad.write_all(&header(&a.channel.plan, 0, 5, true, [1, 1], 0, 1))
            .await?;
        bad.write_all(&[0; 5]).await?;
        bad.finish().await?;
        assert!(hub.relay_f32(1, 2, 5, 6, [1, 1]).await.is_err());
        Ok(())
    }

    #[tokio::test]
    async fn ack_window_binds_order_positions_and_every_token() -> Result<()> {
        let (mut channels, _) = cluster(2, 65536, 1);
        let (a, b) = tokio::try_join!(
            channels.remove(0).matrix_link(),
            channels.remove(0).matrix_link()
        )?;
        let scopes = [[3, 11], [7, 2], [1, 5]];
        let ids = vec![99, 0, 1];
        let (left, right) = tokio::try_join!(
            a.agree_window(11, &scopes, Some(ids.clone()), 100),
            b.agree_window(11, &scopes, None, 100)
        )?;
        assert_eq!(left, ids);
        assert_eq!(right, ids);
        assert!(
            a.agree_window(11, &scopes[..2], Some(ids), 100)
                .await
                .is_err()
        );
        assert!(
            b.agree_window(11, &[[3, 11], [3, 12]], None, 100)
                .await
                .is_err()
        );
        let mut bad = Vec::new();
        for (i, scope) in scopes.iter().enumerate() {
            bad.extend(token_frame(
                &a.channel.plan,
                1,
                14 + i as u32,
                i as u32,
                false,
            ));
            for v in scope {
                bad.extend(v.to_be_bytes());
            }
        }
        *bad.last_mut().unwrap() ^= 1;
        a.send_control(1, 14, &bad).await?;
        assert!(b.agree_window(14, &scopes, None, 100).await.is_err());
        b.send_control(0, 15, &bad).await?;
        assert!(
            a.agree_window(14, &scopes, Some(vec![0, 1, 2]), 100)
                .await
                .is_err()
        );
        Ok(())
    }

    #[tokio::test]
    async fn encoded_slots_validate_before_gpu_dispatch() -> Result<()> {
        let (mut channels, _) = cluster(2, 65536, 1);
        let (mut a, mut b) = tokio::try_join!(
            channels.remove(0).matrix_link(),
            channels.remove(0).matrix_link()
        )?;
        a.set_activation_mode("auto")?;
        b.set_activation_mode("auto")?;
        let mut slot = [0f32; 8];
        for (id, mode) in ["fp16", "bf16", "int8"].into_iter().enumerate() {
            let (tag, bytes) = Mode::parse(mode)?.encode(&[1.25; 8]).unwrap();
            let step = id as u32 + 1;
            a.send_encoded(1, step, 8, tag, bytes.clone().into())
                .await?;
            assert_eq!(b.receive_encoded(0, step, &mut slot).await?, tag);
            assert_eq!(&bytemuck::cast_slice::<_, u8>(&slot)[..bytes.len()], bytes);
        }
        for payload in [vec![255u8; 16], vec![0; 17], vec![0; 15]] {
            let mut h = header(&a.channel.plan, 1, 4, false, [1, 8], 0, 8);
            h[6] = 5;
            h[56..64].copy_from_slice(&16u64.to_be_bytes());
            let mut stream = a.peers[&1].open_uni().await?;
            stream.write_chunk(bytes::Bytes::from_owner(h)).await?;
            stream.write_all(&payload).await?;
            stream.finish().await?;
            assert!(b.receive_encoded(0, 4, &mut slot).await.is_err());
        }
        Ok(())
    }

    #[tokio::test]
    async fn compact_contributions_match_local_mirror_including_tail() {
        let (mut channels, _) = cluster(2, 65536, 1);
        let (mut a, mut b) = tokio::try_join!(
            channels.remove(0).matrix_link(),
            channels.remove(0).matrix_link()
        )
        .unwrap();
        a.check_peer(1, "127.0.0.1".parse().unwrap()).unwrap();
        assert!(a.check_peer(1, "192.0.2.1".parse().unwrap()).is_err());
        for (i, mode) in ["auto", "fp16", "bf16", "int8"].into_iter().enumerate() {
            a.set_activation_mode(mode).unwrap();
            b.set_activation_mode(mode).unwrap();
            let mut part = vec![1.2345; CHUNK + 1];
            part[0] = 0.12;
            let shape = [1, part.len()];
            let step = i as u32 + 1;
            assert!(
                a.send_contribution(1, step, shape, &mut part)
                    .await
                    .unwrap()
            );
            assert_eq!(part, b.receive_from(0, step, shape).await.unwrap());
        }
        let [_, _, _, _, bytes, raw, _] = a.activation_stats();
        assert!(bytes > 0 && bytes < raw);
    }

    #[cfg(target_endian = "little")]
    #[test]
    fn owned_rows_retain_original_allocation() {
        let values = vec![1.0, 2.0, 3.0, 4.0];
        let ptr = values[2..].as_ptr().cast::<u8>();
        let bytes = super::MatrixLink::owned_f32(values);
        let second = bytes.slice(8..);
        drop(bytes);
        assert_eq!(ptr, second.as_ptr());
        assert_eq!(&second[..4], &3f32.to_le_bytes());
    }

    #[cfg(target_endian = "little")]
    #[tokio::test]
    async fn auto_owned_accepts_unaligned_bytes_and_fp32_tail() {
        let (mut channels, _) = cluster(2, 65536, 1);
        let (mut a, mut b) = tokio::try_join!(
            channels.remove(0).matrix_link(),
            channels.remove(0).matrix_link()
        )
        .unwrap();
        a.set_activation_mode("auto").unwrap();
        b.set_activation_mode("auto").unwrap();
        let mut data = vec![1.0f32; CHUNK];
        data.push(f32::MAX);
        let mut raw = vec![0u8];
        raw.extend_from_slice(bytemuck::cast_slice(&data));
        let shape = [1, data.len()];
        a.send_owned(1, 1, shape, bytes::Bytes::from(raw).slice(1..))
            .await
            .unwrap();
        assert_eq!(b.receive_from(0, 1, shape).await.unwrap(), data);
        assert_eq!(a.activation_stats()[..4], [1, 0, 0, 1]);
    }

    #[cfg(target_endian = "little")]
    #[tokio::test]
    async fn owned_chunks_match_borrowed_wire_format_and_release_after_ack() {
        use std::sync::Arc;
        struct Owner(Arc<Vec<f32>>);
        impl AsRef<[u8]> for Owner {
            fn as_ref(&self) -> &[u8] {
                bytemuck::cast_slice(self.0.as_slice())
            }
        }
        let (mut channels, _) = cluster(2, 65536, 1);
        let (hub, leaf) = tokio::try_join!(
            channels.remove(0).matrix_link(),
            channels.remove(0).matrix_link()
        )
        .unwrap();
        let data = Arc::new(vec![1.25; CHUNK + 1]);
        let bytes = bytes::Bytes::from_owner(Owner(data.clone()));
        let shape = [1, data.len()];
        assert!(hub.send_owned(1, 1, shape, bytes.slice(4..)).await.is_err());
        assert!(
            hub.send_owned(
                1,
                1,
                [1, 1],
                bytes::Bytes::copy_from_slice(&f32::NAN.to_le_bytes())
            )
            .await
            .is_err()
        );
        hub.send_owned(1, 1, shape, bytes).await.unwrap();
        assert_eq!(leaf.receive_from(0, 1, shape).await.unwrap(), *data);
        tokio::time::timeout(std::time::Duration::from_secs(5), async {
            while Arc::strong_count(&data) > 1 {
                tokio::time::sleep(std::time::Duration::from_millis(5)).await;
            }
        })
        .await
        .unwrap();
    }

    #[tokio::test]
    async fn stage_control_rejects_replay_and_cross_rank_traffic() {
        let (mut channels, _) = cluster(2, 256, 1);
        let (mut hub, mut leaf) = tokio::try_join!(
            channels.remove(0).matrix_link(),
            channels.remove(0).matrix_link()
        )
        .unwrap();
        let epoch = hub.transfer_plan().epoch.get();
        assert!(hub.advance(epoch).is_err());
        assert!(hub.advance(epoch + 2).is_err());
        assert!(hub.send_to(0, 1, [1, 1], &[0.]).await.is_err());
        hub.send_control(1, 11, b"first").await.unwrap();
        assert_eq!(leaf.control(0, 11).await.unwrap(), b"first");
        hub.send_control(1, 11, b"stale").await.unwrap();
        leaf.advance(epoch + 1).unwrap();
        assert!(leaf.control(0, 11).await.is_err());
    }

    #[tokio::test]
    async fn chunks_bind_identity_shape_length_and_sequence() {
        let (mut channels, _) = cluster(2, 65536, 1);
        let (hub, leaf) = tokio::try_join!(
            channels.remove(0).matrix_link(),
            channels.remove(0).matrix_link()
        )
        .unwrap();
        let data = vec![1.25; CHUNK + 1];
        let shape = [1, data.len()];
        hub.send(1, shape, &data).await.unwrap();
        assert_eq!(leaf.receive_from(0, 1, shape).await.unwrap(), data);
        // Corrupt each binding independently on the final chunk.
        for offset in [6, 8, 24, 32, 47, 48, 52, 63, 64, 68] {
            let mut stream = hub.peers[&1].open_uni().await.unwrap();
            let p = &hub.channel.plan;
            stream
                .write_all(&header(p, 1, 1, false, shape, 0, CHUNK))
                .await
                .unwrap();
            stream.write_all(&vec![0; 4 * CHUNK]).await.unwrap();
            let mut last = header(p, 1, 1, false, shape, 1, 1);
            last[offset] ^= 1;
            stream.write_all(&last).await.unwrap();
            stream.write_all(&[0; 4]).await.unwrap();
            stream.finish().await.unwrap();
            assert!(leaf.receive_from(0, 1, shape).await.is_err());
        }
    }

    #[tokio::test]
    async fn reused_storage_is_published_only_after_valid_fin() {
        let (mut channels, _) = cluster(2, 65536, 1);
        let (hub, leaf) = tokio::try_join!(
            channels.remove(0).matrix_link(),
            channels.remove(0).matrix_link()
        )
        .unwrap();
        let mut buffer = vec![0f32; CHUNK + 1];
        let address = buffer.as_ptr() as usize;
        for step in 1..=2 {
            let data = vec![-1.25 * step as f32; CHUNK + 1];
            let shape = [1, data.len()];
            hub.send(step, shape, &data).await.unwrap();
            buffer = leaf
                .receive_into(0, step, shape, buffer, None)
                .await
                .unwrap();
            assert_eq!(buffer, data);
            assert_eq!(buffer.as_ptr() as usize, address);
        }
        for bytes in [vec![1, 2], vec![0; 5], f32::NAN.to_le_bytes().to_vec()] {
            let mut stream = hub.peers[&1].open_uni().await.unwrap();
            stream
                .write_all(&header(&hub.channel.plan, 1, 3, false, [1, 1], 0, 1))
                .await
                .unwrap();
            stream.write_all(&bytes).await.unwrap();
            stream.finish().await.unwrap();
            assert!(
                leaf.receive_into(0, 3, [1, 1], vec![1.], None)
                    .await
                    .is_err()
            );
        }
    }

    #[tokio::test]
    async fn duplicate_contribution_cannot_seal_a_rank() {
        let (mut channels, _) = cluster(2, 128, 1);
        let (hub, leaf) = tokio::try_join!(
            channels.remove(0).matrix_link(),
            channels.remove(0).matrix_link()
        )
        .unwrap();
        leaf.send(3, [4, 7], &[0.; 28]).await.unwrap();
        hub.receive_from(1, 3, [4, 7]).await.unwrap();
        leaf.send(3, [4, 7], &[0.; 28]).await.unwrap();
        assert!(hub.seal().await.is_err());
    }

    #[tokio::test]
    async fn late_contribution_from_old_run_or_epoch_cannot_enter_new_sum() {
        use infer_core::{Epoch, RunId};
        for stale_epoch in [true, false] {
            let (mut channels, pool) = cluster(2, 128, 1);
            let (hub, leaf) = tokio::try_join!(
                channels.remove(0).matrix_link(),
                channels.remove(0).matrix_link()
            )
            .unwrap();
            let mut old = leaf.channel.plan.clone();
            if stale_epoch {
                old.epoch = Epoch::new(3).unwrap();
            } else {
                old.run_id = RunId::try_from(&[7; 16][..]).unwrap();
            }
            let mut stream = leaf.peers[&0].open_uni().await.unwrap();
            stream
                .write_all(&header(&old, 0, 3, true, [4, 7], 0, 28))
                .await
                .unwrap();
            stream.write_all(&[0; 112]).await.unwrap();
            stream.finish().await.unwrap();
            assert!(hub.receive_from(1, 3, [4, 7]).await.is_err());
            assert!(hub.peers[&1].accept_uni().await.is_err());
            drop((hub, leaf));
            assert_eq!(pool.available(), 256);
        }
        let (mut channels, pool) = cluster(2, 128, 1);
        let (hub, leaf) = tokio::try_join!(
            channels.remove(0).matrix_link(),
            channels.remove(0).matrix_link()
        )
        .unwrap();
        leaf.send(3, [4, 7], &[1.; 28]).await.unwrap();
        assert_eq!(hub.receive_from(1, 3, [4, 7]).await.unwrap(), [1.; 28]);
        drop((hub, leaf));
        assert_eq!(pool.available(), 256);
    }

    #[tokio::test]
    async fn token_requires_current_position_run_manifest_and_exact_ack() {
        let (mut channels, _) = cluster(2, 256, 1);
        let (hub, leaf) = tokio::try_join!(
            channels.remove(0).matrix_link(),
            channels.remove(0).matrix_link()
        )
        .unwrap();
        assert!(leaf.agree_token(3, Some(4), 512).await.is_err());
        assert!(hub.agree_token(3, Some(512), 512).await.is_err());
        for offset in [6, 8, 24, 47, 52, 68, 100] {
            let mut frame = token_frame(&hub.channel.plan, 1, 3, 42, false);
            frame[offset] ^= 1;
            let mut s = hub.peers[&1].send(1).await.unwrap();
            s.write_all(&frame).await.unwrap();
            s.finish().await.unwrap();
            assert!(leaf.agree_token(3, None, 512).await.is_err());
        }
        let (a, b) = tokio::try_join!(
            hub.agree_token(3, Some(42), 512),
            leaf.agree_token(3, None, 512)
        )
        .unwrap();
        assert_eq!((a, b), (42, 42));
        let wrong = async {
            leaf.peers[&0]
                .recv(1)
                .await
                .unwrap()
                .read_to_end(104)
                .await
                .unwrap();
            let mut s = leaf.peers[&0].send(1).await.unwrap();
            s.write_all(&token_frame(&leaf.channel.plan, 1, 4, 41, true))
                .await
                .unwrap();
            s.finish().await.unwrap();
        };
        let (result, _) = tokio::join!(hub.agree_token(4, Some(42), 512), wrong);
        assert!(result.is_err());
    }

    #[tokio::test]
    async fn incremental_reduction_checks_offsets_tail_and_order() -> Result<()> {
        let (mut channels, _) = cluster(2, 65536, 1);
        let (mut hub, mut leaf) = tokio::try_join!(
            channels.remove(0).matrix_link(),
            channels.remove(0).matrix_link()
        )?;
        assert!(hub.set_reduction_block(513).is_err());
        let n = 2053;
        let shape = [1, n];
        let data: Vec<_> = (0..n).map(|v| v as f32 * 0.25).collect();
        for bytes in [8192, 4096, 2048, 1024, 512] {
            hub.set_reduction_block(bytes)?;
            leaf.set_reduction_block(bytes)?;
            let mut part = vec![2.; n];
            hub.send(bytes as u32, shape, &data).await?;
            leaf.receive_chunks(0, bytes as u32, shape, vec![0.; n], None, Some(&mut part))
                .await?;
            assert!(part.iter().zip(&data).all(|(v, d)| *v == 2. + d));
        }
        for indexes in [&[0][..], &[0, 0], &[1, 0]] {
            let mut stream = hub.peers[&1].open_uni().await?;
            for &index in indexes {
                stream
                    .write_all(&header(
                        &hub.channel.plan,
                        1,
                        7,
                        false,
                        [1, 256],
                        index,
                        128,
                    ))
                    .await?;
                stream.write_all(&[0; 512]).await?;
            }
            stream.finish().await?;
            let mut private = vec![1.; 256];
            assert!(
                leaf.receive_chunks(0, 7, [1, 256], vec![0.; 256], None, Some(&mut private))
                    .await
                    .is_err()
            );
        }
        Ok(())
    }

    #[tokio::test]
    async fn scoped_ack_rejects_late_duplicate_and_wrong_sequence() -> Result<()> {
        let (mut channels, _) = cluster(2, 256, 1);
        let (hub, leaf) = tokio::try_join!(
            channels.remove(0).matrix_link(),
            channels.remove(0).matrix_link()
        )?;
        let scope = Some([1, 3]);
        let result = tokio::try_join!(
            hub.agree_scoped(1, Some(7), 10, scope),
            leaf.agree_scoped(1, None, 10, scope)
        )?;
        assert_eq!(result, (7, 7));
        for (step, seq, pos) in [(1, 1u32, 3u32), (2, 2, 3), (2, 1, 2)] {
            let wrong = async {
                leaf.peers[&0].recv(1).await?.read_to_end(112).await?;
                let mut ack = token_frame(&leaf.channel.plan, 1, step, 7, true).to_vec();
                ack.extend(seq.to_be_bytes());
                ack.extend(pos.to_be_bytes());
                let mut stream = leaf.peers[&0].send(1).await?;
                stream.write_all(&ack).await?;
                stream.finish().await?;
                Ok::<_, anyhow::Error>(())
            };
            let (ack, sent) = tokio::join!(hub.agree_scoped(2, Some(7), 10, scope), wrong);
            sent?;
            assert!(ack.is_err());
        }
        Ok(())
    }
}
