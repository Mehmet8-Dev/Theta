//! Pinned star. One QUIC stream per matrix, with bounded, numbered chunks.
use super::{Channel, frame, rank};
use anyhow::{Context, Result, ensure};
use futures_util::future::try_join_all;
use infer_core::TransferPlan;
use quinn::Connection;
use std::collections::BTreeMap;

const CHUNK: usize = 4096; // F32 elements
pub struct MatrixLink {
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
        let p = &self.channel.plan;
        ensure!(
            position > 0 && (p.rank == 0) == choice.is_some(),
            "invalid token role or position"
        );
        if let Some(token) = choice {
            ensure!(token < vocab, "invalid token");
            try_join_all(self.peers.iter().map(|(&leaf, conn)| async move {
                let mut stream = conn.open_uni().await?;
                stream
                    .write_all(&token_frame(p, leaf as u32, position, token, false))
                    .await?;
                stream.finish()?;
                let ack = conn.accept_uni().await?.read_to_end(104).await?;
                ensure!(
                    ack == token_frame(p, leaf as u32, position, token, true),
                    "incorrect token acknowledgement"
                );
                Ok::<_, anyhow::Error>(())
            }))
            .await?;
            Ok(token)
        } else {
            let conn = &self.peers[&0];
            let data = conn.accept_uni().await?.read_to_end(104).await?;
            ensure!(data.len() == 104, "truncated token");
            let token = u32::from_be_bytes(data[100..].try_into()?);
            ensure!(
                token < vocab && data == token_frame(p, p.rank, position, token, false),
                "token or KV position mismatch"
            );
            let mut stream = conn.open_uni().await?;
            stream
                .write_all(&token_frame(p, p.rank, position, token, true))
                .await?;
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
                    let mut buf = Vec::with_capacity(CHUNK.min(values.len()) * 4);
                    for (index, part) in values.chunks(CHUNK).enumerate() {
                        let h = header(p, peer, step, p.rank != 0, shape, index, part.len());
                        buf.clear();
                        for v in part {
                            buf.extend_from_slice(&v.to_le_bytes());
                        }
                        stream.write_all(&h).await?;
                        stream.write_all(&buf).await?;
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
        let p = &self.channel.plan;
        let n = elements(p, step, shape)?;
        let mut stream = self
            .peers
            .get(&peer)
            .context("unknown rank")?
            .accept_uni()
            .await?;
        let mut values = Vec::with_capacity(n);
        let mut bytes = vec![0; CHUNK.min(n) * 4];
        for index in 0..n.div_ceil(CHUNK) {
            let len = (n - values.len()).min(CHUNK);
            let expected = header(p, peer, step, peer != 0, shape, index, len);
            let mut h = [0; 72];
            stream.read_exact(&mut h).await?;
            ensure!(h == expected, "wrong matrix header");
            stream.read_exact(&mut bytes[..len * 4]).await?;
            for b in bytes[..len * 4].chunks_exact(4) {
                let v = f32::from_le_bytes(b.try_into()?);
                ensure!(v.is_finite(), "invalid matrix value");
                values.push(v);
            }
        }
        ensure!(
            stream.read_chunk(1, true).await?.is_none(),
            "trailing matrix data"
        );
        Ok(values)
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
}
