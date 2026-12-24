//! Persistent Theta decoder. One request uses one fresh cache and authenticated group.
mod math;
use anyhow::{Context, Result, ensure};
use infer_core::{Epoch, NodeId, RunId, TransferPlan};
use infer_cpu::packed;
use infer_transport::{Channel, MatrixLink, Pool, Route};
use math::{Cache, Plan, Stage, add};
use serde::Deserialize;
use serde_json::json;
use sha2::{Digest, Sha256};
use std::{
    env, fs,
    io::{self, BufRead, Read, Write},
    path::Path,
    time::{Duration, Instant},
};
#[derive(Deserialize)]
struct Request {
    epoch: u64,

    input: Vec<usize>,
    count: usize,
    window: usize,
}
#[derive(Default)]
struct Profile {
    network: u128,
    sync: u128,
    compute: u128,
    steps: u64,
    reduce: u64,
}
impl Stage {
    async fn generate(
        &mut self,
        req: &Request,
        link: Option<&MatrixLink>,
    ) -> Result<serde_json::Value> {
        let before = link.map(MatrixLink::udp_bytes).unwrap_or_default();
        let mut timing = Profile::default();
        let mut caches: Vec<Cache> = (0..self.plan.spec.layers)
            .map(|_| Cache::default())
            .collect();
        let rank = self.rank;
        let peers = self.plan.weights.len();
        let dim = self.plan.spec.dim;
        let shape = [1, dim];
        let hybrid = !self.plan.split.is_empty();
        let mut input = req.input.clone();
        let mut cursor = 0;
        let mut generated = Vec::new();
        self.gpu_ns = 0;
        let begin = Instant::now();
        for _ in 0..req.count {
            let mut last = vec![];
            for micro in input.chunks(if hybrid { 1 } else { req.window }) {
                // Enqueue a second prefill activation while the first is in flight.
                // A leaf never sees two concurrent writers to the same KV cache.
                for (j, &id) in micro.iter().enumerate() {
                    let pos = cursor + j;
                    let base = (pos * 16) as u32;
                    let t = Instant::now();
                    let mut x = if rank == 0 {
                        self.embedding(id)?
                    } else {
                        vec![]
                    };
                    timing.compute += t.elapsed().as_nanos();
                    if hybrid {
                        let conn = link.as_ref().context("hybrid needs peers")?;
                        if rank == 0 {
                            let t = Instant::now();
                            self.attention(0, &mut x, &mut caches[0], pos)?;
                            timing.compute += t.elapsed().as_nanos();
                        }
                        let t = Instant::now();
                        if rank == 0 {
                            conn.send(base + 1, shape, &x).await?
                        } else {
                            x = conn.receive_from(0, base + 1, shape).await?
                        }
                        timing.network += t.elapsed().as_nanos();
                        let t = Instant::now();
                        let part = self.ffn(0, &x)?;
                        timing.compute += t.elapsed().as_nanos();
                        let t = Instant::now();
                        if rank == 0 {
                            add(&mut x, &part)?;
                            for r in 1..peers {
                                add(&mut x, &conn.receive_from(r, base + 2, shape).await?)?;
                            }
                        } else {
                            conn.send_to(0, base + 2, shape, &part).await?
                        }
                        timing.reduce += 1;
                        timing.network += t.elapsed().as_nanos();
                    }
                    if rank != 0 {
                        let t = Instant::now();
                        x = link
                            .as_ref()
                            .unwrap()
                            .receive_from(0, base + 3, shape)
                            .await?;
                        timing.network += t.elapsed().as_nanos();
                    }
                    let t = Instant::now();
                    let start = self.plan.cuts[rank].max(usize::from(hybrid));
                    let end = self.plan.cuts[rank + 1];
                    for (l, cache) in caches.iter_mut().enumerate().take(end).skip(start) {
                        self.attention(l, &mut x, cache, pos)?;
                        let part = self.ffn(l, &x)?;
                        add(&mut x, &part)?;
                    }
                    timing.steps += (end - start) as u64;
                    timing.compute += t.elapsed().as_nanos();
                    if let Some(conn) = &link {
                        let t = Instant::now();
                        if rank == 0 {
                            conn.send_to(1, base + 3, shape, &x).await?
                        } else {
                            conn.send_to(0, base + 4, shape, &x).await?
                        }
                        timing.network += t.elapsed().as_nanos();
                    } else {
                        last = x;
                    }
                }
                if rank == 0 {
                    if let Some(conn) = &link {
                        let t = Instant::now();
                        for j in 0..micro.len() {
                            let base = ((cursor + j) * 16) as u32;
                            for r in 1..peers {
                                last = conn.receive_from(r, base + 4, shape).await?;
                                if r + 1 < peers {
                                    conn.send_to(r + 1, base + 3, shape, &last).await?;
                                }
                            }
                        }
                        timing.network += t.elapsed().as_nanos();
                    }
                }
                cursor += micro.len();
            }
            let t = Instant::now();
            let choice = if rank == 0 {
                let logits = self.logits(&last)?;
                Some(
                    (1..logits.len()).fold(0, |a, b| if logits[b] > logits[a] { b } else { a })
                        as u32,
                )
            } else {
                None
            };
            timing.compute += t.elapsed().as_nanos();
            let t = Instant::now();
            let id = if let Some(conn) = &link {
                conn.agree_token(cursor as u32, choice, self.plan.spec.vocab as u32)
                    .await? as usize
            } else {
                choice.unwrap() as usize
            };
            timing.sync += t.elapsed().as_nanos();
            if id == self.plan.spec.eos {
                break;
            }
            generated.push(id);
            if rank == 0 {
                println!("{}", json!({"token":id,"ns":begin.elapsed().as_nanos()}));
            }
            input = vec![id];
        }
        let mut udp = (0, 0);
        if let Some(conn) = link {
            conn.seal().await?;
            udp = conn.udp_bytes();
            udp = (udp.0 - before.0, udp.1 - before.1);
        }
        Ok(
            json!({"complete":generated,"epoch":req.epoch,"rank":rank,"forward_ns":timing.compute,
            "gpu_dispatch_ns":self.gpu_ns,"transfer_wait_ns":timing.network,"token_sync_ns":timing.sync,
            "udp_bytes":udp,"layers":timing.steps,"reduce":timing.reduce,"all_reduce":0}),
        )
    }
}
async fn reports(
    link: Option<&MatrixLink>,
    rank: usize,
    tag: u32,
    local: serde_json::Value,
) -> Result<()> {
    let mut rows = vec![local];
    if let Some(conn) = link {
        if rank > 0 {
            return conn
                .send_control(0, tag, &serde_json::to_vec(&rows[0])?)
                .await;
        }
        for peer in 1..conn.transfer_plan().peers.len() {
            let row: serde_json::Value = serde_json::from_slice(&conn.control(peer, tag).await?)?;
            ensure!(row["rank"] == peer, "wrong stage");
            rows.push(row);
        }
    }
    println!("{}", json!({"stages":rows}));
    Ok(())
}

fn convert() -> Result<()> {
    let mut src = io::stdin().lock();
    let mut out = io::stdout().lock();
    loop {
        let mut b = [0; 12];
        if src.read(&mut b[..1])? == 0 {
            return Ok(());
        }
        src.read_exact(&mut b[1..])?;
        let mut v = b
            .chunks_exact(4)
            .map(|x| u32::from_le_bytes(x.try_into().unwrap()));
        let (from, to, n) = (
            v.next().unwrap(),
            v.next().unwrap(),
            v.next().unwrap() as usize,
        );
        ensure!(
            n > 0 && n <= 4194304 && matches!(from, 0 | 1 | 30),
            "invalid conversion block"
        );
        let mut data = vec![0; packed::stride(from, n)?];
        src.read_exact(&mut data)?;
        let mut floats = vec![0.; n];
        packed::unpack(from, &data, &mut floats)?;
        out.write_all(&packed::pack(to, &floats)?)?;
        out.flush()?;
    }
}

fn probe(backend: &str, dim: usize) -> Result<()> {
    ensure!((1..=16384).contains(&dim), "invalid width");
    let (mut d, _, _) = infer_device::Device::logged(backend)?.into_parts();
    let w = vec![0.001; dim * 256];
    let x = vec![1.; dim];
    let gpu = !d.name().starts_with("cpu:");
    let slot = if gpu {
        Some(d.pin_rows(&w, dim)?)
    } else {
        None
    };
    let mut times = vec![];
    for _ in 0..9 {
        let t = Instant::now();
        let y = match slot {
            Some(s) => d.matvec(s, &x)?,
            None => w.chunks_exact(dim).map(|r| infer_cpu::dot(r, &x)).collect(),
        };
        std::hint::black_box(y);
        times.push(t.elapsed().as_nanos());
    }
    times.sort();
    println!("{}", json!({"ns":times[4],"backend":d.name()}));
    Ok(())
}
#[tokio::main(worker_threads = 2)]
async fn main() -> Result<()> {
    let a: Vec<String> = env::args().skip(1).collect();
    match a.first().map(String::as_str) {
        Some("pack") => return convert(),
        Some("probe") if a.len() == 3 => return probe(&a[1], a[2].parse()?),
        Some("serve") if a.len() == 6 => {}
        _ => anyhow::bail!("expected serve DIR INDEX SHA BACKEND BUDGET, probe or pack"),
    }
    let dir = Path::new(&a[1]);
    let rank: usize = a[2].parse()?;
    let mut raw = vec![];
    fs::File::open(dir.join("plan.json"))?
        .take(4 << 20)
        .read_to_end(&mut raw)?;
    let hash: [u8; 32] = Sha256::digest(&raw).into();
    ensure!(hex::encode(hash) == a[3], "manifest mismatch");
    let plan: Plan = serde_json::from_slice(&raw)?;
    let n = plan.weights.len();
    let mut stage = Stage::load(
        plan,
        rank,
        &a[4],
        fs::File::open(dir.join(format!("{rank}.bin")))?,
        a[5].parse()?,
    )?;
    let pem = if n > 1 {
        fs::read(dir.join(format!("{rank}.pem")))?
    } else {
        vec![]
    };
    let mut link = if n > 1 {
        let run = Sha256::new().chain_update(hash).finalize();
        let tp = TransferPlan {
            run_id: RunId::try_from(&run[..16])?,
            epoch: Epoch::new(1)?,
            rank: rank as u32,
            plan_hash: hash,
            peers: (1..=n)
                .map(|i| NodeId::try_from(&[i as u8; 16][..]))
                .collect::<Result<_, _>>()?,
            payload_bytes: (stage.plan.spec.dim * 4) as u64,
            timeout_ms: 30000,
        };
        let pool = Pool::new(infer_transport::required(&tp)?);
        let channel = Channel::prepare(
            tp,
            Route {
                hub: stage.plan.hub,
                pins: stage
                    .plan
                    .pins
                    .iter()
                    .map(hex::decode)
                    .collect::<Result<_, _>>()?,
                rounds: 1,
            },
            &pem,
            &pool,
        )?;
        Some(tokio::time::timeout(Duration::from_secs(120), channel.matrix_link()).await??)
    } else {
        None
    };
    tokio::time::timeout(
        Duration::from_secs(30),
        reports(
            link.as_ref(),
            rank,
            1,
            json!({"ready":stage.name(),"rank":rank,"resident_bytes":stage.uploads}),
        ),
    )
    .await??;
    let mut epoch = 0;
    let mut source = io::stdin().lock();
    loop {
        let raw = if rank == 0 {
            let mut buf = vec![];
            if source.by_ref().take(131072).read_until(b'\n', &mut buf)? == 0 {
                if let Some(conn) = link.as_ref() {
                    for peer in 1..n {
                        conn.send_control(peer, 2, &[]).await?;
                    }
                }
                break;
            }
            ensure!(buf.last() == Some(&b'\n'), "truncated request");
            if let Some(conn) = link.as_ref() {
                for peer in 1..n {
                    conn.send_control(peer, 2, &buf).await?;
                }
            }
            buf
        } else {
            let buf = link.as_ref().unwrap().control(0, 2).await?;
            if buf.is_empty() {
                break;
            }
            buf
        };
        let req: Request = serde_json::from_slice(&raw)?;
        let spec = &stage.plan.spec;
        ensure!(
            req.epoch == epoch + 1
                && req.count > 0
                && req.count <= spec.context
                && !req.input.is_empty()
                && req.input.len() + req.count <= spec.context
                && req.input.iter().all(|&i| i < spec.vocab)
                && (1..=2).contains(&req.window),
            "invalid stage request"
        );
        epoch = req.epoch;
        if let Some(conn) = link.as_mut() {
            conn.advance(epoch + 1)?;
        }
        tokio::time::timeout(Duration::from_secs(300), async {
            let row = stage.generate(&req, link.as_ref()).await?;
            reports(link.as_ref(), rank, 3, row).await
        })
        .await??;
    }
    if let Some(conn) = link {
        conn.seal().await?;
        conn.verified().await?;
    }
    Ok(())
}
