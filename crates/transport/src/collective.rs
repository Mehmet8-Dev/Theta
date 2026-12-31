//! Duplex two-rank and deterministic star SUM. The operation and dtype are fixed by the API.
//! A cancelled future discards its private projection. Abort that epoch
//! before reuse: a stream already submitted cannot be recalled.
use crate::MatrixLink;
use anyhow::{Context, Result, ensure};
use infer_core::{Epoch, RunId, TransferPlan};
use std::time::Instant;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Algorithm {
    Ring,
    Recursive,
    Tree,
}
impl Algorithm {
    pub fn name(self) -> &'static str {
        match self {
            Self::Ring => "ring",
            Self::Recursive => "recursive",
            Self::Tree => "tree",
        }
    }
}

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
    match link.sum_algorithm {
        Some(Algorithm::Ring) => return ring_sum(link, call, local, scratch).await,
        Some(Algorithm::Recursive) => return recursive_sum(link, call, local, scratch).await,
        Some(Algorithm::Tree) => return tree_sum(link, call, local, scratch).await,
        None => {}
    }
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

async fn tree_sum<'a>(
    link: &MatrixLink,
    call: Call,
    local: &'a mut [f32],
    scratch: &mut [f32],
) -> Result<Completion<&'a [f32]>> {
    let plan = link.plan();
    let len = super::matrix::elements(plan, call.sequence, call.shape)?;
    ensure!(
        call.group == plan.run_id
            && call.epoch == plan.epoch
            && local.len() == len
            && scratch.len() == len
            && local.iter().all(|v| v.is_finite()),
        "invalid tree SUM input"
    );
    let me = plan.rank as usize;
    let children = (2 * me + 1..=2 * me + 2).filter(|&rank| rank < plan.peers.len());
    let up = call
        .sequence
        .checked_mul(8)
        .filter(|s| *s <= u32::MAX - 6)
        .context("tree step overflow")?
        + 1;
    let down = up + 1;
    for child in children.clone() {
        link.receive_into(child, up, call.shape, &mut *scratch, None)
            .await?;
        for (dst, src) in local.iter_mut().zip(&mut *scratch) {
            *dst += *src;
            ensure!(dst.is_finite(), "nonfinite tree SUM");
        }
    }
    if me > 0 {
        let parent = (me - 1) / 2;
        link.send_to(parent, up, call.shape, local).await?;
        link.receive_into(parent, down, call.shape, &mut *local, None)
            .await?;
    }
    for child in children {
        link.send_to(child, down, call.shape, local).await?;
    }
    let done = Instant::now();
    Ok(Completion {
        sum: local,
        accepted: None,
        sent: done,
        received: done,
        bytes_at: None,
    })
}

async fn recursive_sum<'a>(
    link: &MatrixLink,
    call: Call,
    local: &'a mut [f32],
    scratch: &mut [f32],
) -> Result<Completion<&'a [f32]>> {
    let plan = link.plan();
    let len = super::matrix::elements(plan, call.sequence, call.shape)?;
    ensure!(
        call.group == plan.run_id
            && call.epoch == plan.epoch
            && local.len() == len
            && scratch.len() == len
            && local.iter().all(|v| v.is_finite()),
        "invalid recursive SUM input"
    );
    let base = call
        .sequence
        .checked_mul(8)
        .filter(|s| *s <= u32::MAX - 6)
        .context("recursive step overflow")?;
    for round in 0..plan.peers.len().ilog2() {
        let peer = plan.rank as usize ^ (1usize << round);
        let step = base + round + 1;
        tokio::try_join!(
            link.send_to(peer, step, call.shape, local),
            link.receive_into(peer, step, call.shape, &mut *scratch, None),
        )?;
        for (dst, src) in local.iter_mut().zip(&mut *scratch) {
            *dst += *src;
            ensure!(dst.is_finite(), "nonfinite recursive SUM");
        }
    }
    let done = Instant::now();
    Ok(Completion {
        sum: local,
        accepted: None,
        sent: done,
        received: done,
        bytes_at: None,
    })
}

/// Contiguous token rows assigned to this rank. Each row retains its
/// complete hidden dimension for normalization and residual addition.
pub fn sequence_extent(shape: [usize; 2], rank: usize) -> std::ops::Range<usize> {
    let first = shape[0].div_ceil(2) * shape[1];
    if rank == 0 {
        0..first
    } else {
        first..shape[0] * shape[1]
    }
}

fn sequence_peer(link: &MatrixLink, call: Call, rows: &[f32]) -> Result<usize> {
    let plan = link.plan();
    ensure!(
        plan.peers.len() == 2
            && plan.rank < 2
            && (2..=4).contains(&call.shape[0])
            && call.group == plan.run_id
            && call.epoch == plan.epoch
            && super::matrix::elements(plan, call.sequence, call.shape)? == rows.len(),
        "invalid sequence collective"
    );
    Ok(1 - plan.rank as usize)
}

/// Publish sequence-owned rows to both tensor ranks. Each row has exactly
/// one writer. FP32 gather preserves the owner's output on both replicas.
pub async fn sequence_all_gather(link: &MatrixLink, call: Call, rows: &mut [f32]) -> Result<()> {
    let peer = sequence_peer(link, call, rows)?;
    let cut = sequence_extent(call.shape, 0).end;
    let (left, right) = rows.split_at_mut(cut);
    let (owned, incoming) = if peer == 1 {
        (left, right)
    } else {
        (right, left)
    };
    tokio::try_join!(
        link.send_fp32(peer, call.sequence, [1, owned.len()], owned),
        link.receive_into(peer, call.sequence, [1, incoming.len()], incoming, None),
    )?;
    Ok(())
}

/// Receive only this rank's token rows. A contribution may be encoded at
/// low precision, but the owner adds the FP32 sum directly to its residual.
/// The projection can be borrowed from a completed GPU mapping.
pub async fn sequence_reduce_scatter(
    link: &MatrixLink,
    call: Call,
    partial: &[f32],
    residual: &mut [f32],
    scratch: &mut [f32],
) -> Result<()> {
    let peer = sequence_peer(link, call, partial)?;
    let cut = sequence_extent(call.shape, 0).end;
    let (left, right) = partial.split_at(cut);
    let (owned, outgoing) = if peer == 1 {
        (left, right)
    } else {
        (right, left)
    };
    ensure!(residual.len() == owned.len(), "invalid sequence residual");
    let incoming = scratch
        .get_mut(..owned.len())
        .context("missing sequence receive workspace")?;
    tokio::try_join!(
        link.send_to(peer, call.sequence, [1, outgoing.len()], outgoing),
        link.receive_into(
            peer,
            call.sequence,
            [1, incoming.len()],
            &mut *incoming,
            None
        ),
    )?;
    for ((dst, local), remote) in residual.iter_mut().zip(owned).zip(incoming) {
        *dst += *local + *remote;
        ensure!(dst.is_finite(), "nonfinite sequence residual");
    }
    Ok(())
}

/// Reduce one shard at each rank, then circulate the reduced shards. Each
/// round has its own authenticated step, even when two shards have equal size.
async fn ring_sum<'a>(
    link: &MatrixLink,
    call: Call,
    local: &'a mut [f32],
    scratch: &mut [f32],
) -> Result<Completion<&'a [f32]>> {
    let plan = link.plan();
    let n = plan.peers.len();
    let me = plan.rank as usize;
    let len = super::matrix::elements(plan, call.sequence, call.shape)?;
    ensure!(
        call.group == plan.run_id
            && call.epoch == plan.epoch
            && len >= n
            && local.len() == len
            && scratch.len() >= len.div_ceil(n)
            && local.iter().all(|v| v.is_finite()),
        "invalid ring SUM input"
    );
    let base = call
        .sequence
        .checked_mul(8)
        .filter(|s| *s <= u32::MAX - 6)
        .context("ring step overflow")?;
    let next = (me + 1) % n;
    let prev = (me + n - 1) % n;
    let shard = |i| {
        let start = |j: usize| j * (len / n) + j.min(len % n);
        start(i)..start(i + 1)
    };
    for gather in [false, true] {
        for round in 0..n - 1 {
            let tx = (me + n - round + usize::from(gather)) % n;
            let rx = (tx + n - 1) % n;
            let (tx, rx) = (shard(tx), shard(rx));
            let input = &local[tx];
            let out = &mut scratch[..rx.len()];
            let step = base + 1 + (round + usize::from(gather) * (n - 1)) as u32;
            let send = async {
                if gather {
                    link.send_fp32(next, step, [1, input.len()], input).await
                } else {
                    link.send_to(next, step, [1, input.len()], input).await
                }
            };
            tokio::try_join!(
                send,
                link.receive_into(prev, step, [1, out.len()], &mut *out, None)
            )?;
            if gather {
                local[rx].copy_from_slice(out);
            } else {
                for (dst, src) in local[rx].iter_mut().zip(out) {
                    *dst += *src;
                    ensure!(dst.is_finite(), "nonfinite ring SUM");
                }
            }
        }
    }
    let done = Instant::now();
    Ok(Completion {
        sum: local,
        accepted: None,
        sent: done,
        received: done,
        bytes_at: None,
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
    async fn alternate_sums_match_on_pinned_tcp() -> Result<()> {
        use futures_util::future::try_join_all;
        for (algorithm, ranks) in [Algorithm::Ring, Algorithm::Recursive, Algorithm::Tree]
            .into_iter()
            .flat_map(|algorithm| (2..=4).map(move |n| (algorithm, n)))
        {
            let (channels, bundles, _pool) =
                crate::tests::cluster_credentials(ranks, 65536, 1, None, 1);
            let peers = try_join_all(channels.into_iter().zip(bundles).map(
                |(channel, pem)| async move {
                    let mut link = channel.matrix_link().await?;
                    link.configure_sum(algorithm, pem.as_bytes()).await?;
                    assert_eq!(
                        link.sum_algorithm,
                        Some(if ranks == 3 && algorithm == Algorithm::Recursive {
                            Algorithm::Ring
                        } else {
                            algorithm
                        })
                    );
                    Ok::<_, anyhow::Error>(link)
                },
            ))
            .await?;
            let result = try_join_all(peers.iter().enumerate().map(|(rank, link)| async move {
                let mut scratch = vec![0.; 11];
                for sequence in 1..=2 {
                    let call = Call::new(link.plan(), sequence, [1, 11]);
                    let mut local = (0..11)
                        .map(|i| (i * sequence as usize + rank) as f32)
                        .collect::<Vec<_>>();
                    let done = sum_borrowed(link, call, &mut local, &mut scratch, false).await?;
                    let expected = (0..11)
                        .map(|i| ((0..ranks).sum::<usize>() + i * sequence as usize * ranks) as f32)
                        .collect::<Vec<_>>();
                    assert_eq!(done.sum, expected);
                }
                link.seal().await
            }))
            .await;
            result?;
        }
        Ok(())
    }

    #[tokio::test]
    async fn compact_ring_publishes_the_same_sum_to_every_rank() -> Result<()> {
        use futures_util::future::try_join_all;

        for (mode, counter, tolerance) in [("int8", 3, 0.1), ("int4", 6, 1.5)] {
            let (channels, bundles, _pool) =
                crate::tests::cluster_credentials(3, 65536, 1, None, 1);
            let peers = try_join_all(channels.into_iter().zip(bundles).map(
                |(channel, pem)| async move {
                    let mut link = channel.matrix_link().await?;
                    link.set_activation_mode(mode)?;
                    link.configure_sum(Algorithm::Ring, pem.as_bytes()).await?;
                    Ok::<_, anyhow::Error>(link)
                },
            ))
            .await?;
            let results = try_join_all(peers.iter().enumerate().map(|(rank, link)| async move {
                let mut row = std::array::from_fn::<_, 11, _>(|i| (i + rank) as f32);
                let mut scratch = [0.; 4];
                let call = Call::new(link.plan(), 1, [1, row.len()]);
                sum_borrowed(link, call, &mut row, &mut scratch, false).await?;
                let stats = link.activation_stats();
                assert_eq!(stats[counter], 2);
                assert_eq!(stats[0], 2);
                assert!(stats[4] < stats[5]);
                link.seal().await?;
                Ok::<_, anyhow::Error>(row)
            }))
            .await?;
            for result in &results {
                assert_eq!(result, &results[0]);
                for (i, value) in result.iter().enumerate() {
                    assert!((*value - (3 * i + 3) as f32).abs() <= tolerance);
                }
            }
        }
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
