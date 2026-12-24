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
    #[serde(default)]
    batch: Vec<Job>,
    #[serde(default)]
    speculate: bool,
    #[serde(default)]
    live: bool,
}

#[derive(Deserialize)]
struct Job {
    input: Vec<usize>,
    count: usize,
}

struct Sequence {
    tokens: Vec<usize>,
    limit: usize,
    pos: usize,
    output: Vec<usize>,
    caches: Vec<Cache>,
    done: bool,
}
impl Sequence {
    fn new(input: &[usize], limit: usize, layers: usize) -> Self {
        Self {
            tokens: input.to_vec(),
            limit,
            pos: 0,
            output: vec![],
            caches: (0..layers).map(|_| Cache::default()).collect(),
            done: false,
        }
    }
    // Prompt lookup: propose one continuation of the longest recent repeated suffix.
    fn draft(&self) -> Option<usize> {
        let n = self.tokens.len();
        for len in (2..=5.min(n.saturating_sub(1))).rev() {
            let suffix = &self.tokens[n - len..];
            if let Some(i) = self.tokens[..n - 1].windows(len).rposition(|w| w == suffix) {
                return Some(self.tokens[i + len]);
            }
        }
        None
    }
}

struct Work {
    seq: usize,
    token: usize,
    pos: usize,
    predict: bool,
    draft: bool,
    activation: Vec<f32>,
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
        source: &mut impl BufRead,
        link: Option<&MatrixLink>,
    ) -> Result<serde_json::Value> {
        let before = link.map(MatrixLink::udp_bytes).unwrap_or_default();
        let mut timing = Profile::default();
        let layers = self.plan.spec.layers;
        let mut jobs = vec![Sequence::new(&req.input, req.count, layers)];
        jobs.extend(
            req.batch
                .iter()
                .map(|j| Sequence::new(&j.input, j.count, layers)),
        );
        let mut accepted = 0;
        let mut proposed = 0;
        let mut tick = 0usize;
        let rank = self.rank;
        let peers = self.plan.weights.len();
        let direct = self.plan.direct && peers >= 3;
        let dim = self.plan.spec.dim;
        let shape = [1, dim];
        let hybrid = !self.plan.split.is_empty();
        self.gpu_ns = 0;
        let begin = Instant::now();
        let window = if hybrid { 1 } else { req.window };
        let mut queue: std::collections::VecDeque<_> = (0..jobs.len()).collect();
        let mut capacity =
            self.plan.spec.context - jobs.iter().map(|j| j.tokens.len() + j.limit).sum::<usize>();
        while !queue.is_empty() {
            if req.live && queue.len() < window && tick % 4 == 0 && jobs.len() < 32 && capacity >= 2
            {
                let raw = if rank == 0 {
                    println!("{}", json!({"admit":capacity}));
                    let mut buf = Vec::new();
                    source.by_ref().take(131072).read_until(b'\n', &mut buf)?;
                    ensure!(buf.last() == Some(&b'\n'), "truncated admission");
                    if let Some(conn) = link {
                        for r in 1..peers {
                            conn.send_control(r, 12, &buf).await?;
                        }
                    }
                    buf
                } else {
                    link.context("missing hub")?.control(0, 12).await?
                };
                if let Some(j) = serde_json::from_slice::<Option<Job>>(&raw)? {
                    ensure!(
                        j.count > 0
                            && j.count < capacity
                            && !j.input.is_empty()
                            && j.input.len() <= capacity - j.count
                            && j.input.iter().all(|&id| id < self.plan.spec.vocab),
                        "invalid admission"
                    );
                    capacity -= j.count + j.input.len();
                    queue.push_back(jobs.len());
                    jobs.push(Sequence::new(&j.input, j.count, layers));
                }
            }
            // Refill free slots at each token boundary. Keep one cache per sequence.
            let mut micro = Vec::new();
            for &i in queue.iter().take(window) {
                let job = &jobs[i];
                micro.push(Work {
                    seq: i,
                    token: job.tokens[job.pos],
                    pos: job.pos,
                    predict: job.pos + 1 == job.tokens.len(),
                    draft: false,
                    activation: vec![],
                });
            }
            if window == 2 && micro.len() == 1 {
                let i = micro[0].seq;
                let job = &jobs[i];
                let pos = job.pos + 1;
                if pos < job.tokens.len() {
                    micro.push(Work {
                        seq: i,
                        token: job.tokens[pos],
                        pos,
                        predict: pos + 1 == job.tokens.len(),
                        draft: false,
                        activation: vec![],
                    });
                } else if req.speculate && job.output.len() + 1 < job.limit {
                    if let Some(token) = job.draft() {
                        proposed += 1;
                        micro.push(Work {
                            seq: i,
                            token,
                            pos,
                            predict: true,
                            draft: true,
                            activation: vec![],
                        });
                    }
                }
            }
            for (j, work) in micro.iter_mut().enumerate() {
                let caches = &mut jobs[work.seq].caches;
                let id = work.token;
                let pos = work.pos;
                let base = ((tick + j) * 16) as u32;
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
                        .receive_from(if direct { rank - 1 } else { 0 }, base + 3, shape)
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
                    } else if direct && rank + 1 < peers {
                        conn.send_to(rank + 1, base + 3, shape, &x).await?
                    } else {
                        conn.send_to(0, base + 4, shape, &x).await?
                    }
                    timing.network += t.elapsed().as_nanos();
                } else {
                    work.activation = x;
                }
            }
            if rank == 0 {
                if let Some(conn) = &link {
                    let t = Instant::now();
                    for (j, work) in micro.iter_mut().enumerate() {
                        let base = ((tick + j) * 16) as u32;
                        for r in (if direct { peers - 1 } else { 1 })..peers {
                            work.activation = conn.receive_from(r, base + 4, shape).await?;
                            if r + 1 < peers {
                                conn.send_to(r + 1, base + 3, shape, &work.activation)
                                    .await?;
                            }
                        }
                    }
                    timing.network += t.elapsed().as_nanos();
                }
            }
            for work in micro {
                tick += 1;
                let job = &mut jobs[work.seq];
                if work.draft {
                    if job.done || job.tokens.get(work.pos) != Some(&work.token) {
                        // Discard a rejected lookahead on every rank before the next step.
                        for cache in &mut job.caches {
                            cache.truncate(job.pos, self.plan.spec.kv * dim / self.plan.spec.heads);
                        }
                        continue;
                    }
                    accepted += 1;
                }
                job.pos += 1;
                if !work.predict {
                    continue;
                }

                let t = Instant::now();
                let choice = if rank == 0 {
                    let logits = self.logits(&work.activation)?;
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
                    conn.agree_token(tick as u32, choice, self.plan.spec.vocab as u32)
                        .await? as usize
                } else {
                    choice.unwrap() as usize
                };
                timing.sync += t.elapsed().as_nanos();
                if id != self.plan.spec.eos {
                    job.tokens.push(id);
                    job.output.push(id);
                    if rank == 0 {
                        println!(
                            "{}",
                            json!({"token":id,"seq":work.seq,"ns":begin.elapsed().as_nanos()})
                        );
                    }
                }
                job.done = id == self.plan.spec.eos || job.output.len() == job.limit;
                if job.done {
                    job.caches.clear();
                }
            }
            queue.retain(|&i| !jobs[i].done);
        }
        let mut generated = jobs.into_iter().map(|job| job.output);
        let first = generated.next().unwrap();
        let rest = generated.collect::<Vec<_>>();
        let mut udp = (0, 0);
        if let Some(conn) = link {
            conn.seal().await?;
            udp = conn.udp_bytes();
            udp = (udp.0 - before.0, udp.1 - before.1);
        }
        Ok(
            json!({"complete":first,"batch":rest,"proposed":proposed,"accepted":accepted,"epoch":req.epoch,"rank":rank,"forward_ns":timing.compute,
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

fn probe(backend: &str, dim: usize, kind: u32) -> Result<()> {
    ensure!((1..=16384).contains(&dim), "invalid width");
    let (mut d, _, _) = infer_device::Device::logged(backend)?.into_parts();
    let w = vec![0.001; dim * 256];
    let x = vec![1.; dim];
    let gpu = !d.name().starts_with("cpu:");
    let slot = if gpu {
        if matches!(kind, 8 | 12 | 14) {
            let bytes = packed::pack(kind, &w)?;
            Some(d.pin_quant(&bytes, dim, kind, false)?)
        } else {
            Some(d.pin_rows(&w, dim)?)
        }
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
        Some("probe") if (3..=4).contains(&a.len()) => {
            return probe(
                &a[1],
                a[2].parse()?,
                a.get(3).map(|s| s.parse()).transpose()?.unwrap_or(0),
            );
        }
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
    if stage.plan.direct && n >= 3 {
        tokio::time::timeout(
            Duration::from_secs(20),
            link.as_mut().context("missing pipeline")?.pipeline(&pem),
        )
        .await??;
    }
    tokio::time::timeout(
        Duration::from_secs(30),
        reports(
            link.as_ref(),
            rank,
            1,
            json!({"ready":stage.name(),"rank":rank,"resident_bytes":stage.uploads,"direct":stage.plan.direct && n>=3}),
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
                && req.batch.len() < 32
                && req.batch.iter().all(|j| j.count > 0
                    && j.count <= spec.context
                    && !j.input.is_empty()
                    && j.input.iter().all(|&id| id < spec.vocab))
                && req.input.len()
                    + req.count
                    + req
                        .batch
                        .iter()
                        .map(|j| j.input.len() + j.count)
                        .sum::<usize>()
                    <= spec.context
                && (!req.speculate || (req.window == 2 && stage.plan.split.is_empty()))
                && req.input.iter().all(|&i| i < spec.vocab)
                && (1..=2).contains(&req.window),
            "invalid stage request"
        );
        epoch = req.epoch;
        if let Some(conn) = link.as_mut() {
            conn.advance(epoch + 1)?;
        }
        tokio::time::timeout(Duration::from_secs(300), async {
            let row = stage.generate(&req, &mut source, link.as_ref()).await?;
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
