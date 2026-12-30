//! Duplex two-rank and deterministic star SUM. The operation and dtype are fixed by the API.
//! A cancelled future discards its private projection. Abort that epoch
//! before reuse: a stream already submitted cannot be recalled.
use crate::MatrixLink;
use anyhow::{Result, ensure};
use infer_core::{Epoch, RunId, TransferPlan};
use std::time::Instant;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Call {
    pub group: RunId,
    pub epoch: Epoch,
    pub sequence: u32,
    pub shape: [usize; 2],
}
impl Call {
    pub fn new(plan: &TransferPlan, sequence: u32, shape: [usize; 2]) -> Self {
        Self {
            group: plan.run_id,
            epoch: plan.epoch,
            sequence,
            shape,
        }
    }
}

pub struct Completion<T = Vec<f32>> {
    pub sum: T,
    pub accepted: Option<Instant>,
    pub sent: Instant,
    pub received: Instant,
    pub bytes_at: Option<[Instant; 2]>,
}

pub trait Direct {
    fn plan(&self) -> &TransferPlan;
    fn incremental(&self) -> bool {
        false
    }
    fn send(
        &self,
        call: Call,
        local: &mut [f32],
        accepted: Option<&mut Instant>,
    ) -> impl Future<Output = Result<()>> + Send;
    fn receive(
        &self,
        call: Call,
        scratch: &mut [f32],
        stamps: Option<&mut [Instant; 2]>,
        partial: Option<&mut [f32]>,
    ) -> impl Future<Output = Result<()>> + Send;
}
impl Direct for MatrixLink {
    fn plan(&self) -> &TransferPlan {
        self.transfer_plan()
    }
    fn incremental(&self) -> bool {
        MatrixLink::incremental(self)
    }
    async fn send(
        &self,
        call: Call,
        local: &mut [f32],
        accepted: Option<&mut Instant>,
    ) -> Result<()> {
        self.submit_contribution(
            1 - self.plan().rank as usize,
            call.sequence,
            call.shape,
            local,
            accepted,
        )
        .await?;
        Ok(())
    }
    async fn receive(
        &self,
        call: Call,
        scratch: &mut [f32],
        stamps: Option<&mut [Instant; 2]>,
        partial: Option<&mut [f32]>,
    ) -> Result<()> {
        self.receive_chunks(
            1 - self.plan().rank as usize,
            call.sequence,
            call.shape,
            scratch,
            stamps,
            partial,
        )
        .await?;
        Ok(())
    }
}

/// Keep the original FP32 allocation alive until the last write completes. The
/// receive arena keeps each partial sum private until authenticated FIN.
#[cfg(target_endian = "little")]
pub async fn sum_into<'a>(
    link: &MatrixLink,
    call: Call,
    bytes: bytes::Bytes,
    scratch: &'a mut [f32],
    trace: bool,
) -> Result<Completion<&'a [f32]>> {
    let p = link.plan();
    ensure!(
        (2..=4).contains(&p.peers.len())
            && (p.rank as usize) < p.peers.len()
            && call.group == p.run_id
            && call.epoch == p.epoch,
        "invalid shared SUM contract"
    );
    let n = super::matrix::elements(p, call.sequence, call.shape)?;
    ensure!(
        bytes.len() == n * 4 && scratch.len() == n,
        "invalid shared SUM input"
    );
    let mut bytes_at = trace.then(|| [Instant::now(); 2]);
    let sent;
    if p.peers.len() > 2 {
        // Add contributions in rank order, independent of their arrival order.
        // A lossy broadcast would change the result on just the leaves.
        ensure!(!link.compact(), "star SUM requires FP32");
        if p.rank == 0 {
            let values = MatrixLink::values(&bytes)?;
            sent = Instant::now();
            link.receive_fold(
                1,
                call.sequence,
                call.shape,
                &mut *scratch,
                bytes_at.as_mut(),
                Some(super::matrix::Fold::Incoming(values)),
            )
            .await?;
            let mut partial = link.partial.lock().await;
            for peer in 2..p.peers.len() {
                link.receive_chunks(
                    peer,
                    call.sequence,
                    call.shape,
                    &mut partial[..n],
                    None,
                    Some(scratch),
                )
                .await?;
            }
            link.send(call.sequence, call.shape, scratch).await?;
        } else {
            link.send_shared(0, call.sequence, call.shape, bytes, false)
                .await?;
            sent = Instant::now();
            link.receive_into(
                0,
                call.sequence,
                call.shape,
                &mut *scratch,
                bytes_at.as_mut(),
            )
            .await?;
        }
    } else {
        let peer = 1 - p.rank as usize;
        let push = async {
            let rounded = link
                .send_shared(peer, call.sequence, call.shape, bytes.clone(), true)
                .await?;
            Ok::<_, anyhow::Error>((rounded, Instant::now()))
        };
        // Poll RX even when both TCP send buffers are full.
        let fold =
            (!link.compact()).then_some(super::matrix::Fold::Incoming(MatrixLink::values(&bytes)?));
        let ((rounded, at), _) = tokio::try_join!(
            push,
            link.receive_fold(
                peer,
                call.sequence,
                call.shape,
                &mut *scratch,
                bytes_at.as_mut(),
                fold
            )
        )?;
        sent = at;
        if link.compact() {
            let values = rounded.as_deref().unwrap_or(MatrixLink::values(&bytes)?);
            for (dst, v) in scratch.iter_mut().zip(values) {
                *dst += v;
                ensure!(dst.is_finite(), "nonfinite SUM");
            }
        }
    }
    let received = Instant::now();
    Ok(Completion {
        sum: scratch,
        accepted: trace.then_some(sent),
        sent,
        received,
        bytes_at,
    })
}

pub async fn all_reduce_sum(
    link: &impl Direct,
    call: Call,
    mut local: Vec<f32>,
    scratch: &mut [f32],
    trace: bool,
) -> Result<Completion> {
    let done = duplex(link, call, &mut local, scratch, trace, true).await?;
    let (accepted, sent, received, bytes_at) =
        (done.accepted, done.sent, done.received, done.bytes_at);
    Ok(Completion {
        sum: local,
        accepted,
        sent,
        received,
        bytes_at,
    })
}

/// Borrow both rows through the collective. Compact duplex updates the local
/// row to the encoded precision before the sum, preserving peer agreement.
pub async fn sum_borrowed<'a>(
    link: &MatrixLink,
    call: Call,
    local: &'a mut [f32],
    scratch: &'a mut [f32],
    trace: bool,
) -> Result<Completion<&'a [f32]>> {
    let plan = link.plan();
    if plan.peers.len() == 2 {
        return duplex(link, call, local, scratch, trace, false).await;
    }
    ensure!(
        (3..=4).contains(&plan.peers.len())
            && (plan.rank as usize) < plan.peers.len()
            && call.group == plan.run_id
            && call.epoch == plan.epoch
            && !link.compact(),
        "invalid borrowed SUM contract"
    );
    let n = super::matrix::elements(plan, call.sequence, call.shape)?;
    ensure!(
        local.len() == n && scratch.len() == n && local.iter().all(|v| v.is_finite()),
        "invalid borrowed SUM input"
    );
    let mut bytes_at = trace.then(|| [Instant::now(); 2]);
    let sent;
    if plan.rank == 0 {
        sent = Instant::now();
        link.receive_fold(
            1,
            call.sequence,
            call.shape,
            &mut *scratch,
            bytes_at.as_mut(),
            Some(super::matrix::Fold::Incoming(local)),
        )
        .await?;
        let mut partial = link.partial.lock().await;
        for peer in 2..plan.peers.len() {
            link.receive_chunks(
                peer,
                call.sequence,
                call.shape,
                &mut partial[..n],
                None,
                Some(scratch),
            )
            .await?;
        }
        link.send(call.sequence, call.shape, scratch).await?;
    } else {
        link.send_to(0, call.sequence, call.shape, local).await?;
        sent = Instant::now();
        link.receive_into(
            0,
            call.sequence,
            call.shape,
            &mut *scratch,
            bytes_at.as_mut(),
        )
        .await?;
    }
    Ok(Completion {
        sum: scratch,
        accepted: trace.then_some(sent),
        sent,
        received: Instant::now(),
        bytes_at,
    })
}

async fn duplex<'a>(
    link: &impl Direct,
    call: Call,
    local: &'a mut [f32],
    scratch: &mut [f32],
    trace: bool,
    allow_incremental: bool,
) -> Result<Completion<&'a [f32]>> {
    let p = link.plan();
    ensure!(
        p.peers.len() == 2 && p.rank < 2 && call.group == p.run_id && call.epoch == p.epoch,
        "wrong collective group or epoch"
    );
    let n = super::matrix::elements(p, call.sequence, call.shape)?;
    ensure!(
        local.len() == n && scratch.len() == n && local.iter().all(|v| v.is_finite()),
        "invalid SUM input"
    );
    let mut accepted = trace.then(Instant::now);
    let mut bytes_at = trace.then(|| [Instant::now(); 2]);
    let incremental = allow_incremental && link.incremental() && n <= 4096;
    let sent = if incremental {
        link.send(call, local, accepted.as_mut()).await?;
        let at = Instant::now();
        link.receive(call, scratch, bytes_at.as_mut(), Some(local))
            .await?;
        at
    } else {
        let push = async {
            link.send(call, local, accepted.as_mut()).await?;
            Ok::<_, anyhow::Error>(Instant::now())
        };
        tokio::try_join!(push, link.receive(call, scratch, bytes_at.as_mut(), None))?.0
    };
    let received = Instant::now();
    if !incremental {
        for (dst, src) in local.iter_mut().zip(scratch) {
            *dst += *src;
            ensure!(dst.is_finite(), "nonfinite SUM");
        }
    }
    Ok(Completion {
        sum: local,
        accepted,
        sent,
        received,
        bytes_at,
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use tokio::sync::{Mutex, mpsc};
    type Packet = (Call, Vec<f32>);
    struct Loop(
        TransferPlan,
        mpsc::Sender<Packet>,
        Mutex<mpsc::Receiver<Packet>>,
    );
    impl Direct for Loop {
        fn plan(&self) -> &TransferPlan {
            &self.0
        }
        async fn send(&self, c: Call, x: &mut [f32], accepted: Option<&mut Instant>) -> Result<()> {
            self.1.send((c, x.to_vec())).await?;
            if let Some(t) = accepted {
                *t = Instant::now();
            }
            Ok(())
        }
        async fn receive(
            &self,
            c: Call,
            x: &mut [f32],
            times: Option<&mut [Instant; 2]>,
            _: Option<&mut [f32]>,
        ) -> Result<()> {
            let (id, data) = self.2.lock().await.recv().await.unwrap();
            ensure!(id == c, "wrong call");
            x.copy_from_slice(&data);
            if let Some(t) = times {
                *t = [Instant::now(); 2];
            }
            Ok(())
        }
    }
    async fn contract(a: &impl Direct, b: &impl Direct) -> Result<()> {
        let c = Call::new(a.plan(), 1, [1, 2]);
        let (mut x, mut y) = ([0.; 2], [0.; 2]);
        let mut stale = c;
        stale.epoch = Epoch::new(c.epoch.get() + 1)?;
        assert!(
            all_reduce_sum(a, stale, vec![1., 2.], &mut x, false)
                .await
                .is_err()
        );
        assert!(all_reduce_sum(a, c, vec![1.], &mut x, false).await.is_err());
        let (left, right) = tokio::try_join!(
            all_reduce_sum(a, c, vec![1., -2.], &mut x, true),
            all_reduce_sum(b, c, vec![3., 1.], &mut y, false)
        )?;
        assert_eq!(left.sum, [4., -1.]);
        assert_eq!(left.sum, right.sum);
        assert!(left.bytes_at.is_some() && right.bytes_at.is_none());
        assert!(left.accepted.unwrap() <= left.sent && left.sent <= left.received);
        let mut old = c;
        old.sequence = 2;
        let mut new = old;
        new.sequence = 3;
        let (l, r) = tokio::join!(
            all_reduce_sum(a, old, vec![1.; 2], &mut x, false),
            all_reduce_sum(b, new, vec![1.; 2], &mut y, false)
        );
        assert!(l.is_err() && r.is_err());
        Ok(())
    }
    #[tokio::test]
    async fn cancellation_does_not_publish_a_partial_result() -> Result<()> {
        let (mut channels, _pool) = crate::tests::cluster(2, 65536, 1);
        let (a, _b) = tokio::try_join!(
            channels.remove(0).matrix_link(),
            channels.remove(0).matrix_link()
        )?;
        let mut x = [0.; 2];
        // Cancel while waiting for the absent peer. The caller still owns
        // the residual; no completion can be consumed after dropping the future.
        let cancelled = Call::new(a.plan(), 4, [1, 2]);
        x.fill(42.);
        {
            let pending = all_reduce_sum(&a, cancelled, vec![1.; 2], &mut x, false);
            tokio::pin!(pending);
            assert!(futures_util::poll!(pending).is_pending());
        }
        assert_eq!(x, [42.; 2]);
        Ok(())
    }
    #[cfg(target_endian = "little")]
    #[tokio::test]
    async fn shared_sum_reuses_rx_and_matches_rounded_peer_across_blocks() -> Result<()> {
        let (mut channels, _pool) = crate::tests::cluster(2, 65536, 1);
        let (mut a, mut b) = tokio::try_join!(
            channels.remove(0).matrix_link(),
            channels.remove(0).matrix_link()
        )?;
        for link in [&mut a, &mut b] {
            link.set_reduction_block(512)?;
            link.set_activation_mode("int8")?;
        }
        let mut x = [0.; 257];
        let mut y = [0.; 257];
        let ptr = x.as_ptr() as usize;
        let call = Call::new(a.plan(), 1, [1, 257]);
        let mut stale = call;
        stale.sequence = 0;
        assert!(
            sum_into(
                &a,
                stale,
                MatrixLink::owned_f32(vec![1.; 257]),
                &mut x,
                false
            )
            .await
            .is_err()
        );
        let local = MatrixLink::owned_f32(vec![1.25; 257]);
        let peer = MatrixLink::owned_f32(vec![-0.25; 257]);
        let (left, right) = tokio::try_join!(
            sum_into(&a, call, local, &mut x, true),
            sum_into(&b, call, peer, &mut y, true)
        )?;
        assert_eq!(left.sum.as_ptr() as usize, ptr);
        assert_eq!(left.sum, right.sum);
        assert!(left.sum.iter().all(|v| (*v - 1.).abs() < 1e-6));
        assert_eq!(a.activation_stats()[0], 1);
        assert_eq!(a.activation_stats()[3], 2);
        Ok(())
    }

    #[tokio::test]
    async fn same_sum_on_loopback_and_pinned_tcp() -> Result<()> {
        let (mut channels, _pool) = crate::tests::cluster(2, 65536, 1);
        let (a, b) = tokio::try_join!(
            channels.remove(0).matrix_link(),
            channels.remove(0).matrix_link()
        )?;
        let (tx, rx) = mpsc::channel(1);
        let (ty, ry) = mpsc::channel(1);
        contract(
            &Loop(a.plan().clone(), tx, Mutex::new(ry)),
            &Loop(b.plan().clone(), ty, Mutex::new(rx)),
        )
        .await?;
        contract(&a, &b).await
    }
}
