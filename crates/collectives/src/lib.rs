//! Deterministic F32 column gather and inner-axis SUM.
use anyhow::{Context, Result, ensure};
use infer_backend::{Backend, Kernel, Op, Projection};
#[cfg(test)]
use infer_coordinator::TENSOR_BUDGET;
use infer_coordinator::{K, M, Mode, N, Program};
use infer_device::Device;
use infer_protocol::worker::v1::{GraphResult, Operator};
use infer_tensor::{Layout, Pool, Tensor};
use infer_transport::Channel;
use sha2::{Digest, Sha256};
use std::{
    ops::Range,
    sync::{Arc, Mutex},
};

// Worker matrices arrive in K x N layout. Both GPU kernels consume packed N x K.
fn multiply(device: &mut Device, pool: &Pool, x: &Tensor, w: &Tensor) -> Result<Vec<f32>> {
    if !device.is_cpu() {
        let (m, k) = x.layout().matrix()?;
        let (wk, n) = w.layout().matrix()?;
        ensure!(k == wk, "matrix shape mismatch");
        let mut packed = Tensor::zeros(pool, Layout::contiguous(&[n, k])?)?;
        for (i, &value) in w.data().iter().enumerate() {
            packed.data_mut()[i % n * k + i / n] = value;
        }
        let _output = Tensor::zeros(pool, Layout::contiguous(&[m, n])?)?;
        if let Some(y) = device.gpu(Projection::new(x.data(), packed.data(), k)?)? {
            return Ok(y);
        }
    }
    Ok(infer_cpu::matmul(pool, x, w)?.data().to_vec())
}

/// Only the local process harness can arm a checkpoint. The test kills the
/// process after seeing the marker, so no timer has to race a small matrix.
#[cfg(feature = "fault-injection")]
pub fn checkpoint(stage: &str) {
    if std::env::var("THETA_TEST_PAUSE").as_deref() == Ok(stage) {
        eprintln!("B6 checkpoint {stage}");
        std::thread::sleep(std::time::Duration::from_secs(20));
    }
}

// Same row-major LCG stream used by the B1 reference test.
fn values(mut seed: u32) -> impl Iterator<Item = f32> {
    std::iter::repeat_with(move || {
        seed = seed.wrapping_mul(1664525).wrapping_add(1013904223);
        2. * (seed as f32 / u32::MAX as f32) - 1.
    })
}

fn local_product(
    device: &mut Device,
    pool: &Pool,
    x: &[f32],
    seed: u32,
    columns: Range<usize>,
) -> Result<Vec<f32>> {
    let x = Tensor::from_slice(pool, Layout::contiguous(&[M, K])?, x)?;
    let mut w = Tensor::zeros(pool, Layout::contiguous(&[K, columns.len()])?)?;
    let weights = values(seed)
        .skip(M * K)
        .take(K * N)
        .enumerate()
        .filter(|(i, _)| columns.contains(&(i % N)));
    for (v, (_, weight)) in w.data_mut().iter_mut().zip(weights) {
        *v = weight;
    }
    multiply(device, pool, &x, &w)
}

fn partial(
    device: &mut Device,
    pool: &Pool,
    x: &[f32],
    seed: u32,
    inner: Range<usize>,
) -> Result<Vec<f32>> {
    let width = inner.len();
    let mut a = Tensor::zeros(pool, Layout::contiguous(&[M, width])?)?;
    for (dst, row) in a.data_mut().chunks_exact_mut(width).zip(x.chunks_exact(K)) {
        dst.copy_from_slice(&row[inner.clone()]);
    }
    let mut b = Tensor::zeros(pool, Layout::contiguous(&[width, N])?)?;
    for (dst, v) in b
        .data_mut()
        .iter_mut()
        .zip(values(seed).skip(M * K + inner.start * N))
    {
        *dst = v;
    }
    #[cfg(feature = "fault-injection")]
    checkpoint("matmul");
    multiply(device, pool, &a, &b)
}

#[cfg(test)]
fn reduce(
    count: usize,
    parts: impl IntoIterator<Item = (usize, Vec<f32>)>,
) -> Result<[f32; M * N]> {
    let mut y = [0.; M * N];
    reduce_into(count, parts, &mut y)?;
    Ok(y)
}

/// Sum complete, equally sized contributions in rank order.
pub fn reduce_into(
    count: usize,
    parts: impl IntoIterator<Item = (usize, Vec<f32>)>,
    y: &mut [f32],
) -> Result<()> {
    reduce_with(None, count, parts, y)
}

pub fn reduce_with(
    mut device: Option<&mut Device>,
    count: usize,
    parts: impl IntoIterator<Item = (usize, Vec<f32>)>,
    y: &mut [f32],
) -> Result<()> {
    ensure!(count > 0 && !y.is_empty(), "empty reduction");
    let mut slots = vec![None; count];
    for (rank, part) in parts {
        ensure!(part.len() == y.len(), "wrong contribution size");
        let slot = slots.get_mut(rank).context("rank outside group")?;
        ensure!(slot.is_none(), "duplicate contribution");
        *slot = Some(part);
    }
    y.fill(0.);
    for slot in slots {
        let part = slot.context("missing contribution")?;
        if let Some(dev) = device.as_deref_mut() {
            if let Some(sum) = dev.kernel(Kernel::new(Op::Add, y, &part)?)? {
                y.copy_from_slice(&sum);
                continue;
            }
        }
        for (acc, value) in y.iter_mut().zip(part) {
            *acc += value;
            ensure!(acc.is_finite(), "non-finite sum");
        }
    }
    Ok(())
}

fn gather(shards: impl IntoIterator<Item = (Range<usize>, Vec<f32>)>) -> Result<[f32; M * N]> {
    let mut y = [0.; M * N];
    let mut seen = [false; N];
    for (cols, data) in shards {
        ensure!(
            !cols.is_empty() && cols.end <= N && data.len() == M * cols.len(),
            "invalid shard"
        );
        ensure!(!seen[cols.clone()].contains(&true), "overlap");
        seen[cols.clone()].fill(true);
        for (row, part) in y.chunks_exact_mut(N).zip(data.chunks_exact(cols.len())) {
            row[cols.clone()].copy_from_slice(part);
        }
    }
    ensure!(seen.iter().all(|v| *v), "missing columns");
    Ok(y)
}

fn verify(seed: u32, y: &[f32; M * N]) -> Result<f64> {
    let all: Vec<_> = values(seed).take(M * K + K * N).map(f64::from).collect();
    let (x, w) = all.split_at(M * K);
    let mut max_error = 0_f64;
    for i in 0..M {
        for j in 0..N {
            let reference: f64 = (0..K).map(|k| x[i * K + k] * w[k * N + j]).sum();
            let error = (f64::from(y[i * N + j]) - reference).abs();
            ensure!(
                error <= 1e-5 + 1e-5 * reference.abs(),
                "mismatch at ({i},{j})"
            );
            max_error = max_error.max(error);
        }
    }
    Ok(max_error)
}

fn checksum(values: &[f32]) -> Vec<u8> {
    let mut hash = Sha256::new();
    for v in values {
        hash.update(v.to_le_bytes());
    }
    hash.finalize().to_vec()
}

pub async fn execute(
    channel: Channel,
    program: Program,
    plan_hash: [u8; 32],
    pool: Pool,
    device: Arc<Mutex<Device>>,
) -> Result<GraphResult> {
    let link = channel.matrix_link().await?;
    let hub = program.rank == 0;
    let seed = program.seed;
    let mut total: Option<[f32; M * N]> = None;
    let mode = program.mode;
    let mut input = None;
    let mut shard = None;
    let mut report = GraphResult {
        plan_hash: plan_hash.to_vec(),

        ..Default::default()
    };
    let bounds = (program.slice.start as u32, program.slice.end as u32);
    if mode == Mode::Gather {
        (report.column_start, report.column_end) = bounds;
    } else {
        (report.inner_start, report.inner_end) = bounds;
    }
    for step in program.steps() {
        match step.op() {
            Operator::Broadcast if step.inputs != [1] => {
                if hub {
                    link.send(step.id, [M, N], &total.context("missing sum")?)
                        .await?;
                } else {
                    let y: [f32; M * N] = link
                        .receive_from(0, step.id, [M, N])
                        .await?
                        .try_into()
                        .map_err(|_| anyhow::anyhow!("invalid output length"))?;
                    #[cfg(feature = "fault-injection")]
                    checkpoint("distribution");
                    report.max_abs_error = Some(verify(seed, &y)?);
                    report.output_sha256 = checksum(&y);
                }
            }
            Operator::Broadcast => {
                input = Some(if hub {
                    let x: Vec<_> = values(seed).take(M * K).collect();
                    link.send(step.id, [M, K], &x).await?;
                    x
                } else {
                    link.receive_from(0, step.id, [M, K]).await?
                });
            }
            Operator::Matmul => {
                let x = input.take().context("missing X")?;
                let slice = program.slice.clone();
                let product = if mode == Mode::Gather {
                    local_product
                } else {
                    partial
                };
                // Both worker runtimes are multithreaded. Keep the native call
                // inside this task so abort + join cannot detach its buffers.
                shard = Some(tokio::task::block_in_place(|| {
                    let mut dev = device
                        .lock()
                        .map_err(|_| anyhow::anyhow!("device unavailable"))?;
                    product(&mut dev, &pool, &x, seed, slice)
                })?);
            }
            Operator::Gather => {
                let local = shard.take().context("missing product")?;
                if hub {
                    let remote = program.slice.end..N;
                    let data = link.receive_from(1, step.id, [M, remote.len()]).await?;
                    let y = gather([(program.slice.clone(), local), (remote, data)])?;
                    report.max_abs_error = Some(verify(seed, &y)?);
                    report.output_sha256 = checksum(&y);
                } else {
                    link.send(step.id, [M, program.slice.len()], &local).await?;
                    report.output_sha256 = checksum(&local);
                }
            }
            Operator::ReduceSum => {
                let local = shard.take().context("missing product")?;
                if hub {
                    let mut parts = vec![(0, local)];
                    for peer in 1..program.count {
                        parts.push((peer, link.receive_from(peer, step.id, [M, N]).await?));
                        #[cfg(feature = "fault-injection")]
                        if peer == 1 {
                            checkpoint("reduce");
                        }
                    }
                    let mut y = [0.; M * N];
                    tokio::task::block_in_place(|| {
                        let mut dev = device
                            .lock()
                            .map_err(|_| anyhow::anyhow!("device unavailable"))?;
                        reduce_with(Some(&mut dev), program.count, parts, &mut y)
                    })?;
                    report.max_abs_error = Some(verify(seed, &y)?);
                    report.output_sha256 = checksum(&y);
                    total = Some(y);
                } else {
                    link.send(step.id, [M, N], &local).await?;
                    report.output_sha256 = checksum(&local);
                }
            }
            Operator::Unspecified => anyhow::bail!("unsupported step"),
        }
        report.completed_steps.push(step.id);
    }
    if mode != Mode::Gather {
        link.seal().await?;
    }
    link.verified().await?;
    let usage = pool.usage();
    report.peak_bytes = usage.peak_active_bytes as u64;
    report.remaining_bytes = usage.active_bytes as u64;
    ensure!(report.remaining_bytes == 0, "tensor reservation leaked");
    Ok(report)
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn reversed_shards_match_local_and_corruption_fails() {
        let pool = Pool::new(TENSOR_BUDGET);
        let x: Vec<_> = values(42).take(M * K).collect();
        let shard = |cols: Range<usize>| {
            local_product(&mut Device::new("cpu").unwrap(), &pool, &x, 42, cols).unwrap()
        };
        let mut y = gather([(3..7, shard(3..7)), (0..3, shard(0..3))]).unwrap();
        assert!(verify(42, &y).is_ok());
        for (a, b) in y.iter().zip(shard(0..7)) {
            assert!((a - b).abs() < 1e-5);
        }
        y[27] += 0.1;
        assert!(verify(42, &y).is_err());
        assert_eq!(pool.usage().active_bytes, 0);
    }
    #[test]
    fn missing_overlapping_or_truncated_shards_fail() {
        assert!(gather([(0..3, vec![0.; 12])]).is_err());
        assert!(gather([(0..4, vec![0.; 16]), (3..7, vec![0.; 16])]).is_err());
        assert!(gather([(0..7, vec![0.; 27])]).is_err());
    }

    #[test]
    fn sum_orders_by_rank_and_rejects_incomplete_or_invalid_parts() {
        let part = |r, v| (r, vec![v; M * N]);
        assert_eq!(
            reduce(3, [part(2, 1.), part(0, 1e10), part(1, -1e10)]).unwrap(),
            [1.; M * N]
        );
        assert!(reduce(2, [part(0, 1.)]).is_err());
        assert!(reduce(2, [part(0, 1.), part(0, 1.)]).is_err());
        assert!(reduce(2, [part(0, 1.), part(2, 1.)]).is_err());
        assert!(reduce(2, [part(0, 1.), (1, vec![0.; 27])]).is_err());
        for invalid in [f32::NAN, f32::INFINITY, f32::MAX] {
            assert!(reduce(2, [part(0, invalid), part(1, invalid)]).is_err());
        }
    }
    #[test]
    fn inner_splits_match_f64_reference() {
        let pool = Pool::new(TENSOR_BUDGET);
        let x: Vec<_> = values(42).take(M * K).collect();
        for splits in [vec![0, 4, 8], vec![0, 3, 6, 8], vec![0, 2, 4, 6, 7, 8]] {
            let parts = splits.windows(2).enumerate().rev().map(|(i, w)| {
                (
                    i,
                    partial(&mut Device::new("cpu").unwrap(), &pool, &x, 42, w[0]..w[1]).unwrap(),
                )
            });
            verify(42, &reduce(splits.len() - 1, parts).unwrap()).unwrap();
            assert_eq!(pool.usage().active_bytes, 0);
        }
    }
}
