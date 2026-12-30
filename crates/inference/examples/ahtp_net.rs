//! Warm TCP probes on the stage transport, without model or inference kernels.
use anyhow::{Result, ensure};
use infer_core::{Epoch, NodeId, RunId, TransferPlan};
use infer_transport::{Channel, MatrixLink, Pool, Route};
use serde_json::json;
use sha2::{Digest, Sha256};
use std::{
    env, fs,
    time::{Duration, Instant},
};

async fn measure(link: &MatrixLink, samples: usize) -> Result<()> {
    let rank = link.transfer_plan().rank as usize;
    let peer = 1 - rank;
    let mut step = 0;
    let route = link.peer_path(peer)?;
    for bytes in [104, 1024, 4096, 8192, 16384, 32768] {
        let shape = [1, bytes / 4];
        let values = vec![rank as f32; shape[1]];
        for (mode, rounds, delay_ms) in [
            ("ping", 1, 0),
            ("duplex", 1, 0),
            ("chain", 44, 0),
            ("chain", 44, 1),
            ("chain", 44, 3),
            ("chain", 44, 5),
            ("chain", 22, 0),
            ("chain", 22, 1),
            ("chain", 22, 3),
            ("chain", 22, 5),
            ("duplex", 1, 1),
            ("duplex", 1, 3),
            ("duplex", 1, 5),
            ("ping", 1, 1),
            ("ping", 1, 3),
            ("ping", 1, 5),
        ] {
            if (rounds == 22 && bytes != 4096)
                || (bytes == 104 && mode != "ping")
                || (delay_ms > 0 && rounds != 22 && bytes != 8192)
            {
                continue;
            }
            for i in 0..=samples {
                // ACK barrier keeps an injected delay from drifting into the previous sample.
                step += 1;
                link.agree_token(step, (rank == 0).then_some(0), 1).await?;
                let before_path = link.peer_path(peer)?;
                let start = Instant::now();
                if rank == 1 && mode == "duplex" && delay_ms > 0 {
                    std::thread::sleep(Duration::from_millis(delay_ms));
                }
                let mut wait = 0;
                let mut injected_ns = 0;
                let mut tx_ns = 0;
                for _ in 0..rounds {
                    if rank == 1 && mode == "chain" && delay_ms > 0 {
                        let before = Instant::now();
                        std::thread::sleep(Duration::from_millis(delay_ms));
                        injected_ns += before.elapsed().as_nanos();
                    }
                    step += 1;
                    if bytes == 104 {
                        link.agree_token(step, (rank == 0).then_some(0), 1).await?;
                        continue;
                    }
                    let reply = mode == "ping" && rank == 1;
                    if !reply {
                        let tx = Instant::now();
                        link.send_to(peer, step, shape, &values).await?;
                        tx_ns += tx.elapsed().as_nanos();
                    }
                    let t = Instant::now();
                    let remote = link.receive_from(peer, step, shape).await?;
                    wait += t.elapsed().as_nanos();
                    ensure!(remote.iter().all(|&x| x == peer as f32), "wrong payload");
                    if reply {
                        // This delay begins only after the request has arrived, so
                        // even a slow Wi-Fi ACK cannot mask it.
                        if delay_ms > 0 {
                            std::thread::sleep(Duration::from_millis(delay_ms));
                        }
                        let tx = Instant::now();
                        link.send_to(peer, step, shape, &values).await?;
                        tx_ns += tx.elapsed().as_nanos();
                    }
                }
                let elapsed = start.elapsed().as_nanos();
                let path = link.peer_path(peer)?;
                ensure!(
                    [before_path, path]
                        .iter()
                        .all(|p| p.remote == route.remote && p.local == route.local),
                    "TCP endpoint changed during probe; discard this session"
                );
                if i > 0 {
                    println!(
                        "{}",
                        json!({
                            "rank":rank,"peer":peer,"mode":mode,"bytes":bytes,"sample":i,
                            "rounds":rounds,"delay_ms":delay_ms,"elapsed_ns":elapsed,
                            "tx_ns":tx_ns,"chain_injected_ns":injected_ns,"last_step":step,
                            "receive_ns":if bytes==104 {None} else {Some(wait)},
                            "epoch":link.transfer_plan().epoch.get(),
                            "local_ip":path.local,"remote":path.remote,"mtu":null,
                            "lost_packets":null,
                            "sent_packets":null,
                        })
                    );
                }
            }
        }
    }
    link.seal().await
}

#[tokio::main(worker_threads = 2)]
async fn main() -> Result<()> {
    let a: Vec<_> = env::args().collect();
    ensure!(a.len() == 7, "expected RANK HUB PEM PIN0 PIN1 SAMPLES");
    let samples: usize = a[6].parse()?;
    ensure!((1..=100).contains(&samples), "invalid samples");
    let hash: [u8; 32] = Sha256::digest(a[4..].join(":")).into();
    let tp = TransferPlan {
        run_id: RunId::try_from(&hash[..16])?,
        epoch: Epoch::new(1)?,
        rank: a[1].parse()?,
        plan_hash: hash,
        peers: (1..=2)
            .map(|i| NodeId::try_from(&[i; 16][..]))
            .collect::<Result<_, _>>()?,
        payload_bytes: 32768,
        timeout_ms: 30000,
    };
    let pool = Pool::new(infer_transport::required(&tp)?);
    let channel = Channel::prepare(
        tp,
        Route {
            hub: a[2].parse()?,
            pins: a[4..6].iter().map(hex::decode).collect::<Result<_, _>>()?,
            rounds: 1,
        },
        &fs::read(&a[3])?,
        &pool,
    )?;
    tokio::time::timeout(Duration::from_secs(300), async {
        let link = channel.matrix_link().await?;
        measure(&link, samples).await?;
        link.verified().await
    })
    .await?
}
