//! Pinned star. One QUIC stream per matrix, with bounded, numbered chunks.
use super::{
    Channel,
    activation::{self, Mode},
    frame, rank,
};
use anyhow::{Context, Result, ensure};
use futures_util::future::try_join_all;
use infer_core::TransferPlan;
use quinn::Connection;
use std::{collections::BTreeMap, time::Instant};

const CHUNK: usize = 4096; // F32 elements
pub struct MatrixLink {
    mode: Mode,
    stats: activation::Stats,
    block: usize,
    channel: Channel,
    peers: BTreeMap<usize, Connection>,
}

impl Channel {
    pub async fn matrix_link(self) -> Result<MatrixLink> {
        let count = self.plan.peers.len();
        ensure!(
            (2..=5).contains(&count) && self.route.rounds == 1,
            "invalid matrix group"
        );
        let mut peers = BTreeMap::new();
        if self.plan.rank == 0 {
            for _ in 1..count {
                let conn = self
                    .endpoint
                    .accept()
                    .await
                    .context("listener closed")?
                    .await?;
                let id = rank(&conn, &self.route.pins)?;
                ensure!(
                    id != 0 && peers.insert(id, conn).is_none(),
                    "unexpected or duplicate rank"
                );
            }
            self.endpoint.set_server_config(None);
        } else {
            let conn = self
                .endpoint
                .connect(self.route.hub, "worker.infer")?
                .await?;
            ensure!(rank(&conn, &self.route.pins)? == 0, "unexpected hub");
            peers.insert(0, conn);
        }
        Ok(MatrixLink {
            mode: Mode::Full,
            stats: Default::default(),
            block: CHUNK,
            channel: self,
            peers,
        })
    }
}

fn elements(plan: &TransferPlan, step: u32, shape: [usize; 2]) -> Result<usize> {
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
    let mut h = [0; 72];
    let leaf = plan.rank.max(peer as u32);
    h[..64].copy_from_slice(&frame::header(plan, leaf, index as u64 + 1, reply)[..64]);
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
fn token_frame(p: &TransferPlan, leaf: u32, position: u32, token: u32, ack: bool) -> [u8; 104] {
    let mut out = [0; 104];
    out[..68].copy_from_slice(&frame::header(p, leaf, position.into(), ack));
    out[6] = 3;
    out[56..64].copy_from_slice(&4u64.to_be_bytes());
    out[64..68].copy_from_slice(&1u32.to_be_bytes());
    out[68..100].copy_from_slice(&p.plan_hash);
    out[100..].copy_from_slice(&token.to_be_bytes());
    out
}

impl MatrixLink {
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
    pub fn activation_stats(&self) -> [u64; 6] {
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
        let plan = &self.channel.plan;
        let shape = [1, width];
        ensure!(
            width <= self.block
                && elements(plan, step, shape)? == width
                && self.mode.size(tag, width)? == data.len(),
            "invalid GPU activation frame"
        );
        activation::validate_wire(tag, &data)?;
        let mut h = header(plan, peer, step, plan.rank != 0, shape, 0, width);
        h[6] = tag;
        h[56..64].copy_from_slice(&(data.len() as u64).to_be_bytes());
        let mut stream = self
            .peers
            .get(&peer)
            .context("unknown tensor rank")?
            .open_uni()
            .await?;
        stream.write_all(&h).await?;
        let len = data.len();
        stream.write_chunk(data).await?;
        stream.finish()?;
        self.stats.record(tag, width, len);
        Ok(())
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
        if !self.compact() {
            self.send_to(peer, step, shape, part).await?;
            return Ok(false);
        }
        let p = &self.channel.plan;
        ensure!(
            elements(p, step, shape)? == part.len() && part.iter().all(|v| v.is_finite()),
            "invalid contribution"
        );
        let mut stream = self
            .peers
            .get(&peer)
            .context("unknown rank")?
            .open_uni()
            .await?;
        let mut changed = false;
        for (i, chunk) in part.chunks_mut(self.block).enumerate() {
            let h = header(p, peer, step, p.rank != 0, shape, i, chunk.len());
            if let Some((tag, bytes)) = self.write_block(&mut stream, h, chunk).await? {
                activation::decode(tag, &bytes, chunk)?;
                changed = true;
            }
        }
        stream.finish()?;
        Ok(changed)
    }

    async fn write_block(
        &self,
        stream: &mut quinn::SendStream,
        mut h: [u8; 72],
        part: &[f32],
    ) -> Result<Option<(u8, Vec<u8>)>> {
        let packed = self.mode.encode(part);
        if let Some((tag, bytes)) = &packed {
            h[6] = *tag;
            h[56..64].copy_from_slice(&(bytes.len() as u64).to_be_bytes());
            stream.write_all(&h).await?;
            stream.write_all(bytes).await?;
            self.stats.record(*tag, part.len(), bytes.len());
        } else {
            stream.write_all(&h).await?;
            #[cfg(target_endian = "little")]
            stream.write_all(bytemuck::cast_slice(part)).await?;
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

    /// Set up consecutive leaf connections using the same pinned QUIC endpoints.
    /// The hub forwards observed socket addresses only. Never forward a private key.
    pub async fn pipeline(&mut self, pem: &[u8]) -> Result<()> {
        use rustls::pki_types::{CertificateDer, PrivateKeyDer, pem::PemObject};
        let me = self.channel.plan.rank as usize;
        let n = self.channel.plan.peers.len();
        ensure!(
            n >= 3 && self.channel.plan.epoch.get() == 1,
            "invalid pipeline group"
        );
        if me == 0 {
            for dest in 2..n {
                ensure!(
                    self.control(dest, 10).await? == b"listen",
                    "missing pipeline listener"
                );
                let addr = self.peers[&dest].remote_address().to_string();
                self.send_control(dest - 1, 11, addr.as_bytes()).await?;
            }
            return Ok(());
        }
        if me > 1 {
            let certs = CertificateDer::pem_slice_iter(pem).collect::<Result<Vec<_>, _>>()?;
            ensure!(certs.len() == 2, "expected leaf and root");
            let mut roots = rustls::RootCertStore::empty();
            roots.add(certs[1].clone())?;
            let config = super::server_config(
                roots,
                vec![certs[0].clone()],
                PrivateKeyDer::from_pem_slice(pem)?,
            )?;
            self.channel.endpoint.set_server_config(Some(config));
            self.send_control(0, 10, b"listen").await?;
            let incoming = self
                .channel
                .endpoint
                .accept()
                .await
                .context("pipeline closed")?
                .await?;
            self.channel.endpoint.set_server_config(None);
            ensure!(
                rank(&incoming, &self.channel.route.pins)? == me - 1,
                "unexpected predecessor"
            );
            self.peers.insert(me - 1, incoming);
        }
        if me + 1 < n {
            let addr = String::from_utf8(self.control(0, 11).await?)?.parse()?;
            let next = self.channel.endpoint.connect(addr, "worker.infer")?.await?;
            ensure!(
                rank(&next, &self.channel.route.pins)? == me + 1,
                "unexpected successor"
            );
            self.peers.insert(me + 1, next);
        }
        Ok(())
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
        let p = &self.channel.plan;
        let frame = |leaf, token, ack| {
            let mut bytes = token_frame(p, leaf, position, token, ack).to_vec();
            if let Some(key) = scope {
                for v in key {
                    bytes.extend(v.to_be_bytes());
                }
            }
            bytes
        };
        let size = if scope.is_some() { 112 } else { 104 };
        ensure!(
            position > 0 && (p.rank == 0) == choice.is_some(),
            "invalid token role or position"
        );
        if let Some(token) = choice {
            ensure!(token < vocab, "invalid token");
            try_join_all(self.peers.iter().map(|(&leaf, conn)| async move {
                let mut stream = conn.open_uni().await?;
                stream.write_all(&frame(leaf as u32, token, false)).await?;
                stream.finish()?;
                let ack = conn.accept_uni().await?.read_to_end(size).await?;
                ensure!(
                    ack == frame(leaf as u32, token, true),
                    "incorrect token acknowledgement"
                );
                Ok::<_, anyhow::Error>(())
            }))
            .await?;
            Ok(token)
        } else {
            let conn = &self.peers[&0];
            let data = conn.accept_uni().await?.read_to_end(size).await?;
            ensure!(data.len() == size, "truncated token");
            let token = u32::from_be_bytes(data[100..104].try_into()?);
            ensure!(
                token < vocab && data == frame(p.rank, token, false),
                "token or KV position mismatch"
            );
            let mut stream = conn.open_uni().await?;
            stream.write_all(&frame(p.rank, token, true)).await?;
            stream.finish()?;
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
            .context("unknown peer")?
            .open_uni()
            .await?;
        stream
            .write_all(&self.control_header(peer, tag, self.channel.plan.rank != 0))
            .await?;
        stream.write_all(data).await?;
        stream.finish()?;
        Ok(())
    }
    pub async fn control(&self, peer: usize, tag: u32) -> Result<Vec<u8>> {
        let mut stream = self
            .peers
            .get(&peer)
            .context("unknown peer")?
            .accept_uni()
            .await?;
        let mut header = [0; 68];
        stream.read_exact(&mut header).await?;
        ensure!(
            header == self.control_header(peer, tag, peer != 0),
            "unexpected stage control"
        );
        Ok(stream.read_to_end(131072).await?)
    }

    pub fn transfer_plan(&self) -> &infer_core::TransferPlan {
        &self.channel.plan
    }

    /// Cumulative QUIC datagram payload across this rank's connections.
    pub fn udp_bytes(&self) -> (u64, u64) {
        self.peers
            .values()
            .map(|c| c.stats())
            .fold((0, 0), |(tx, rx), s| {
                (tx + s.udp_tx.bytes, rx + s.udp_rx.bytes)
            })
    }

    pub async fn send(&self, step: u32, shape: [usize; 2], values: &[f32]) -> Result<()> {
        self.send_subset(None, step, shape, values).await
    }
    /// A pipeline sends one activation to exactly one stage.
    pub async fn send_to(
        &self,
        peer: usize,
        step: u32,
        shape: [usize; 2],
        values: &[f32],
    ) -> Result<()> {
        ensure!(self.peers.contains_key(&peer), "unknown stage");
        self.send_subset(Some(peer), step, shape, values).await
    }
    /// Retain the activation lease through Quinn's retransmission queue.
    /// Headers and block boundaries are identical to the borrowed send path.
    #[cfg(target_endian = "little")]
    pub async fn send_owned(
        &self,
        peer: usize,
        step: u32,
        shape: [usize; 2],
        payload: bytes::Bytes,
    ) -> Result<()> {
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
        let mut stream = self
            .peers
            .get(&peer)
            .context("unknown stage")?
            .open_uni()
            .await?;
        for (index, start) in (0..n).step_by(self.block).enumerate() {
            let end = (start + self.block).min(n);
            let mut h = header(p, peer, step, p.rank != 0, shape, index, end - start);
            let raw = payload.slice(start * 4..end * 4);
            let bytes = if self.compact() {
                let aligned;
                let values = match bytemuck::try_cast_slice(&raw) {
                    Ok(values) => values,
                    Err(_) => {
                        aligned = raw
                            .chunks_exact(4)
                            .map(|b| f32::from_le_bytes(b.try_into().unwrap()))
                            .collect::<Vec<_>>();
                        &aligned
                    }
                };
                if let Some((tag, data)) = self.mode.encode(values) {
                    h[6] = tag;
                    h[56..64].copy_from_slice(&(data.len() as u64).to_be_bytes());
                    bytes::Bytes::from(data)
                } else {
                    raw
                }
            } else {
                raw
            };
            self.stats.record(h[6], end - start, bytes.len());
            stream.write_all(&h).await?;
            stream.write_chunk(bytes).await?;
        }
        stream.finish()?;
        Ok(())
    }

    async fn send_subset(
        &self,
        target: Option<usize>,
        step: u32,
        shape: [usize; 2],
        values: &[f32],
    ) -> Result<()> {
        let p = &self.channel.plan;
        ensure!(
            elements(p, step, shape)? == values.len(),
            "wrong matrix length"
        );
        ensure!(values.iter().all(|v| v.is_finite()), "invalid matrix value");
        try_join_all(
            self.peers
                .iter()
                .filter(|(id, _)| target.is_none_or(|t| t == **id))
                .map(|(&peer, conn)| async move {
                    let mut stream = conn.open_uni().await?;
                    for (index, part) in values.chunks(self.block).enumerate() {
                        let h = header(p, peer, step, p.rank != 0, shape, index, part.len());
                        self.write_block(&mut stream, h, part).await?;
                    }
                    stream.finish()?;
                    Ok::<_, anyhow::Error>(())
                }),
        )
        .await?;
        Ok(())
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
        mut buffer: B,
        mut stamps: Option<&mut [Instant; 2]>,
        mut projection: Option<&mut [f32]>,
    ) -> Result<B> {
        let p = &self.channel.plan;
        let n = elements(p, step, shape)?;
        if let Some(local) = projection.as_ref() {
            ensure!(local.len() == n, "wrong reduction length");
        }
        let values = buffer.as_mut();
        ensure!(values.len() == n, "incorrect receive buffer size");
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
                let mut packed = vec![0u8; bytes];
                stream.read_exact(&mut packed).await?;
                activation::decode(h[6], &packed, chunk)?;
            }
            if let Some(times) = stamps
                .as_deref_mut()
                .filter(|_| index * self.block + len == n)
            {
                times[1] = Instant::now();
            }
            ensure!(chunk.iter().all(|v| v.is_finite()), "invalid matrix value");
            if let Some(local) = projection.as_deref_mut() {
                let offset = index * self.block;
                for (dst, &src) in local[offset..offset + len].iter_mut().zip(chunk.iter()) {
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
                let mut stream = conn.accept_uni().await?;
                ensure!(
                    stream.read_to_end(1).await? == [1],
                    "missing rank confirmation"
                );
            } else {
                let mut stream = conn.open_uni().await?;
                stream.write_all(&[1]).await?;
                stream.finish()?;
            }
        }
        Ok(())
    }
    pub async fn verified(self) -> Result<()> {
        if self.channel.plan.rank == 0 {
            for conn in self.peers.values() {
                conn.close(0u32.into(), b"matrix verified");
            }
            self.channel.endpoint.wait_idle().await;
        } else {
            ensure!(
                matches!(self.peers[&0].closed().await,quinn::ConnectionError::ApplicationClosed(ref c)
                if c.error_code==0u32.into() && c.reason.as_ref()==b"matrix verified"),
                "missing verification"
            );
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::tests::cluster;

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
            stream.write_all(&h).await?;
            stream.write_all(&payload).await?;
            stream.finish()?;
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
        let [_, _, _, _, bytes, raw] = a.activation_stats();
        assert!(bytes > 0 && bytes < raw);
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
            stream.finish().unwrap();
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
            stream.finish().unwrap();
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
        let (mut channels, pool) = cluster(2, 128, 1);
        let (hub, leaf) = tokio::try_join!(
            channels.remove(0).matrix_link(),
            channels.remove(0).matrix_link()
        )
        .unwrap();
        for old in [
            TransferPlan {
                run_id: RunId::try_from(&[7; 16][..]).unwrap(),
                ..leaf.channel.plan.clone()
            },
            TransferPlan {
                epoch: Epoch::new(3).unwrap(),
                ..leaf.channel.plan.clone()
            },
        ] {
            let mut stream = leaf.peers[&0].open_uni().await.unwrap();
            stream
                .write_all(&header(&old, 0, 3, true, [4, 7], 0, 28))
                .await
                .unwrap();
            stream.write_all(&[0; 112]).await.unwrap();
            stream.finish().unwrap();
            assert!(hub.receive_from(1, 3, [4, 7]).await.is_err());
        }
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
            let mut s = hub.peers[&1].open_uni().await.unwrap();
            s.write_all(&frame).await.unwrap();
            s.finish().unwrap();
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
                .accept_uni()
                .await
                .unwrap()
                .read_to_end(104)
                .await
                .unwrap();
            let mut s = leaf.peers[&0].open_uni().await.unwrap();
            s.write_all(&token_frame(&leaf.channel.plan, 1, 4, 41, true))
                .await
                .unwrap();
            s.finish().unwrap();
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
            stream.finish()?;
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
                leaf.peers[&0].accept_uni().await?.read_to_end(112).await?;
                let mut ack = token_frame(&leaf.channel.plan, 1, step, 7, true).to_vec();
                ack.extend(seq.to_be_bytes());
                ack.extend(pos.to_be_bytes());
                let mut stream = leaf.peers[&0].open_uni().await?;
                stream.write_all(&ack).await?;
                stream.finish()?;
                Ok::<_, anyhow::Error>(())
            };
            let (ack, sent) = tokio::join!(hub.agree_scoped(2, Some(7), 10, scope), wrong);
            sent?;
            assert!(ack.is_err());
        }
        Ok(())
    }
}
