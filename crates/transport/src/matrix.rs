//! One pinned peer, one input broadcast and one output shard per B3 plan.
use super::{Channel, frame, rank};
use anyhow::{Context, Result, ensure};
use infer_core::TransferPlan;
use quinn::Connection;

pub struct MatrixLink {
    channel: Channel,
    conn: Connection,
}

impl Channel {
    pub async fn matrix_link(self) -> Result<MatrixLink> {
        ensure!(
            self.plan.peers.len() == 2 && self.route.rounds == 1,
            "expected a pair"
        );
        let conn = if self.plan.rank == 0 {
            let conn = self
                .endpoint
                .accept()
                .await
                .context("listener closed")?
                .await?;
            self.endpoint.set_server_config(None);
            conn
        } else {
            self.endpoint
                .connect(self.route.hub, "worker.infer")?
                .await?
        };
        ensure!(
            rank(&conn, &self.route.pins)? == 1 - self.plan.rank as usize,
            "unexpected peer"
        );
        Ok(MatrixLink {
            channel: self,
            conn,
        })
    }
}

fn header(plan: &TransferPlan, step: u32, reply: bool, shape: [usize; 2]) -> Result<[u8; 72]> {
    let [m, n] = shape;
    let len = m
        .checked_mul(n)
        .and_then(|v| v.checked_mul(4))
        .context("shape overflow")?;
    ensure!(
        step > 0 && len > 0 && len as u64 <= plan.payload_bytes,
        "matrix exceeds reservation"
    );
    let mut h = [0; 72];
    h[..64].copy_from_slice(&frame::header(plan, 1, 1, reply)[..64]);
    h[6] = 2; // F32, little-endian payload
    h[7] = 2;
    h[32..40].copy_from_slice(&u64::from(step).to_be_bytes());
    h[56..64].copy_from_slice(&(len as u64).to_be_bytes());
    h[64..68].copy_from_slice(&(m as u32).to_be_bytes());
    h[68..].copy_from_slice(&(n as u32).to_be_bytes());
    Ok(h)
}

impl MatrixLink {
    pub async fn send(&self, step: u32, shape: [usize; 2], values: &[f32]) -> Result<()> {
        let p = &self.channel.plan;
        let h = header(p, step, p.rank == 1, shape)?;
        ensure!(values.len() == shape[0] * shape[1], "wrong matrix length");
        let mut buf = Vec::with_capacity(size_of_val(values));
        for v in values {
            ensure!(v.is_finite(), "invalid matrix value");
            buf.extend_from_slice(&v.to_le_bytes());
        }
        let mut stream = self.conn.open_uni().await?;
        stream.write_all(&h).await?;
        stream.write_all(&buf).await?;
        stream.finish()?;
        Ok(())
    }
    pub async fn receive(&self, step: u32, shape: [usize; 2]) -> Result<Vec<f32>> {
        let p = &self.channel.plan;
        let expected = header(p, step, p.rank == 0, shape)?;
        let mut stream = self.conn.accept_uni().await?;
        let mut h = [0; 72];
        stream.read_exact(&mut h).await?;
        ensure!(h == expected, "wrong matrix header");
        let mut bytes = vec![0; shape[0] * shape[1] * 4];
        stream.read_exact(&mut bytes).await?;
        ensure!(
            stream.read_chunk(1, true).await?.is_none(),
            "trailing matrix data"
        );
        bytes
            .chunks_exact(4)
            .map(|b| {
                let v = f32::from_le_bytes(b.try_into()?);
                ensure!(v.is_finite(), "invalid matrix value");
                Ok(v)
            })
            .collect()
    }
    pub async fn verified(self) -> Result<()> {
        if self.channel.plan.rank == 0 {
            self.conn.close(0u32.into(), b"matrix verified");
            self.channel.endpoint.wait_idle().await;
        } else {
            ensure!(
                matches!(self.conn.closed().await,quinn::ConnectionError::ApplicationClosed(ref c)
                if c.error_code==0u32.into() && c.reason.as_ref()==b"matrix verified"),
                "missing verification"
            );
        }
        Ok(())
    }
}
