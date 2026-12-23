//! One process per rank. See README.md for the argument order and timing boundaries.
use anyhow::{Context, Result, ensure};
use infer_collectives::reduce_into;
use infer_core::{Epoch, NodeId, RunId, TransferPlan};
use infer_transport::{Channel, Pool, Route};
use sha2::{Digest, Sha256};
use std::{
    env, fs,
    time::{Duration, Instant},
};

fn decode(s: &str) -> Result<Vec<u8>> {
    ensure!(s.is_ascii() && s.len() == 64, "expected SHA-256");
    (0..64)
        .step_by(2)
        .map(|i| Ok(u8::from_str_radix(&s[i..i + 2], 16)?))
        .collect()
}

#[tokio::main(worker_threads = 2)]
async fn main() -> Result<()> {
    let args: Vec<_> = env::args().skip(1).collect();
    ensure!(
        (9..=12).contains(&args.len()),
        "expected op bytes warmup samples rank address pem pin0 pin1 ..."
    );
    let op = args[0].as_str();
    let bytes: usize = args[1].parse()?;
    let warm: u32 = args[2].parse()?;
    let samples: u32 = args[3].parse()?;
    let rank: usize = args[4].parse()?;
    let count = args.len() - 7;
    ensure!(
        matches!(op, "broadcast" | "reduce" | "allreduce")
            && rank < count
            && bytes >= 4
            && bytes % 4 == 0
            && samples > 0
            && warm.saturating_add(samples) <= 100000,
        "invalid parameters"
    );
    let pins = args[7..]
        .iter()
        .map(|s| decode(s))
        .collect::<Result<Vec<_>>>()?;
    let hash: [u8; 32] = Sha256::digest([&args[..4], &args[7..]].concat().join(" ")).into();
    let plan = TransferPlan {
        run_id: RunId::try_from(&hash[..16])?,
        epoch: Epoch::new(1)?,
        plan_hash: hash,
        rank: rank as u32,
        peers: (1..=count)
            .map(|i| NodeId::try_from(&[i as u8; 16][..]))
            .collect::<Result<_, _>>()?,
        payload_bytes: bytes as u64,
        timeout_ms: 30000,
    };
    let budget = infer_transport::required(&plan)?;
    let pool = Pool::new(budget);
    let channel = Channel::prepare(
        plan,
        Route {
            hub: args[5].parse()?,
            pins,
            rounds: 1,
        },
        &fs::read(&args[6])?,
        &pool,
    )?;
    let limit = Duration::from_secs(30);
    let link = tokio::time::timeout(limit, channel.matrix_link()).await??;
    let hub = rank == 0;
    let n = bytes / 4;
    let shape = [1, n];
    let factor = if op == "broadcast" {
        1
    } else {
        count * (count + 1) / 2
    };
    let base = |i: usize| (i % 251 + 1) as f32;
    let input: Vec<_> = (0..n).map(|i| base(i) * (rank + 1) as f32).collect();
    let mut sum = if hub && op != "broadcast" {
        vec![0.; n]
    } else {
        Vec::new()
    };
    let check = |v: &[f32]| -> Result<()> {
        ensure!(
            v.len() == n
                && v.iter()
                    .enumerate()
                    .all(|(i, &x)| x == base(i) * factor as f32),
            "wrong result"
        );
        Ok(())
    };
    for round in 0..warm + samples {
        let step = round * 3 + 1;
        if hub {
            println!("begin {round}");
        }
        let (tx, rx) = link.udp_bytes();
        let start = Instant::now();
        tokio::time::timeout(limit, async {
            if op == "broadcast" {
                if hub {
                    link.send(step, shape, &input).await?;
                } else {
                    check(&link.receive_from(0, step, shape).await?)?;
                }
            } else if hub {
                link.send(step, [1, 1], &[1.]).await?;
                let mut parts = vec![(0, input.clone())];
                for peer in 1..count {
                    parts.push((peer, link.receive_from(peer, step + 1, shape).await?));
                }
                reduce_into(count, parts, &mut sum)?;
                check(&sum)?;
                if op == "allreduce" {
                    link.send(step + 2, shape, &sum).await?;
                }
            } else {
                ensure!(
                    link.receive_from(0, step, [1, 1]).await? == [1.],
                    "missing start"
                );
                link.send(step + 1, shape, &input).await?;
                if op == "allreduce" {
                    check(&link.receive_from(0, step + 2, shape).await?)?;
                }
            }
            if op != "reduce" {
                link.seal().await?;
            }
            Ok::<_, anyhow::Error>(())
        })
        .await??;
        let ns = start.elapsed().as_nanos();
        if hub {
            let (sent, received) = link.udp_bytes();
            println!("sample {round} {ns} {} {}", sent - tx, received - rx);
        }
    }
    tokio::time::timeout(limit, link.verified()).await??;
    ensure!(pool.available() == budget as usize, "reservation leaked");
    let status = fs::read_to_string("/proc/self/status")?;
    let kib: u64 = status
        .lines()
        .find(|s| s.starts_with("VmHWM:"))
        .and_then(|s| s.split_whitespace().nth(1))
        .context("missing VmHWM")?
        .parse()?;
    println!("peak {} {budget}", kib * 1024);
    Ok(())
}
