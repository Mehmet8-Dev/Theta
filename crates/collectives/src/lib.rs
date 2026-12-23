//! Two-rank deterministic F32 demo. Only X and the remote Y slice cross QUIC.
use anyhow::{Context, Result, ensure};
use infer_coordinator::{K, M, N, Program, TENSOR_BUDGET};
use infer_protocol::worker::v1::{GraphResult, Operator};
use infer_tensor::{Layout, Pool, Tensor};
use infer_transport::Channel;
use sha2::{Digest, Sha256};
use std::ops::Range;

// Same row-major LCG stream used by the B1 reference test.
fn values(mut seed: u32) -> impl Iterator<Item = f32> {
    std::iter::repeat_with(move || {
        seed = seed.wrapping_mul(1664525).wrapping_add(1013904223);
        2. * (seed as f32 / u32::MAX as f32) - 1.
    })
}

fn local_product(pool: &Pool, x: &[f32], seed: u32, columns: Range<usize>) -> Result<Vec<f32>> {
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
    Ok(infer_cpu::matmul(pool, &x, &w)?.data().to_vec())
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
) -> Result<GraphResult> {
    let link = channel.matrix_link().await?;
    let pool = Pool::new(TENSOR_BUDGET);
    let hub = program.rank == 0;
    let seed = program.seed;
    let mut input = None;
    let mut shard = None;
    let mut report = GraphResult {
        plan_hash: plan_hash.to_vec(),
        column_start: program.columns.start as u32,
        column_end: program.columns.end as u32,
        ..Default::default()
    };
    for step in program.steps() {
        match step.op() {
            Operator::Broadcast => {
                input = Some(if hub {
                    let x: Vec<_> = values(seed).take(M * K).collect();
                    link.send(step.id, [M, K], &x).await?;
                    x
                } else {
                    link.receive(step.id, [M, K]).await?
                });
            }
            Operator::Matmul => {
                let x = input.take().context("missing X")?;
                let columns = program.columns.clone();
                let storage = pool.clone();
                shard = Some(
                    tokio::task::spawn_blocking(move || local_product(&storage, &x, seed, columns))
                        .await??,
                );
            }
            Operator::Gather => {
                let local = shard.take().context("missing product")?;
                if hub {
                    let remote = program.columns.end..N;
                    let data = link.receive(step.id, [M, remote.len()]).await?;
                    let y = gather([(program.columns.clone(), local), (remote, data)])?;
                    report.max_abs_error = Some(verify(seed, &y)?);
                    report.output_sha256 = checksum(&y);
                } else {
                    link.send(step.id, [M, program.columns.len()], &local)
                        .await?;
                    report.output_sha256 = checksum(&local);
                }
            }
            Operator::Unspecified => anyhow::bail!("unsupported step"),
        }
        report.completed_steps.push(step.id);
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
        let shard = |cols: Range<usize>| local_product(&pool, &x, 42, cols).unwrap();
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
}
