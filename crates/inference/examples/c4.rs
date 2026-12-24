//! Separate processes for the full CPU oracle and the sharded QUIC participants.
use anyhow::{Result, ensure};
use infer_core::{Epoch, NodeId, RunId, TransferPlan};
use infer_inference::parallel::{Rank, reference};
use infer_model_manager::{Model, sharding::Plan};
use infer_transport::{Channel, Pool, Route};
use sha2::{Digest, Sha256};
use std::{
    env, fs,
    io::{self, Read, Write},
    path::Path,
    time::Duration,
};

fn digest(s: &str) -> Result<[u8; 32]> {
    ensure!(s.len() == 64 && s.is_ascii(), "expected SHA-256");
    let mut out = [0; 32];
    for (i, b) in out.iter_mut().enumerate() {
        *b = u8::from_str_radix(&s[2 * i..2 * i + 2], 16)?;
    }
    Ok(out)
}

fn emit(values: &[f32]) -> Result<()> {
    let mut out = io::stdout().lock();
    for v in values {
        out.write_all(&v.to_le_bytes())?;
    }
    Ok(())
}

#[tokio::main(worker_threads = 2)]
async fn main() -> Result<()> {
    let a: Vec<_> = env::args().skip(1).collect();
    ensure!(
        a.len() >= 3,
        "expected tokens and reference or rank arguments"
    );
    let ids: Vec<usize> = a[0].split(',').map(str::parse).collect::<Result<_, _>>()?;
    let mut trace = |_: usize, x: &[f32]| emit(x);
    if a[1] == "reference" {
        return emit(&reference(&Model::load(&a[2])?, &ids, &mut trace)?);
    }
    ensure!(
        (9..=11).contains(&a.len()),
        "expected rank cache digest budget endpoint pem pins..."
    );
    let rank: u32 = a[1].parse()?;
    let root = Path::new(&a[2]);
    let hash = digest(&a[3])?;
    let mut bytes = vec![];
    fs::File::open(root.join("manifest.pb"))?
        .take(65537)
        .read_to_end(&mut bytes)?;
    let plan = Plan::decode(&bytes, hash)?;
    let worker = Rank::load(
        &plan,
        rank,
        &root.join(format!("rank-{rank}")),
        &ids,
        a[4].parse()?,
    )?;
    let budget = worker.budget();
    eprintln!("rank={rank} total={} {budget:?}", budget.total());
    let count = a.len() - 7;
    ensure!(
        plan.manifest().kv_offsets.len() == count + 1,
        "wrong rank count"
    );
    let pins = a[7..]
        .iter()
        .map(|s| Ok(digest(s)?.to_vec()))
        .collect::<Result<Vec<_>>>()?;
    let mut nonce = Sha256::new();
    nonce.update(hash);
    nonce.update(a[0].as_bytes());
    for pin in &pins {
        nonce.update(pin);
    }
    let transfer = TransferPlan {
        run_id: RunId::try_from(&nonce.finalize()[..16])?,
        epoch: Epoch::new(1)?,
        plan_hash: hash,
        rank,
        peers: (1..=count)
            .map(|i| NodeId::try_from(&[i as u8; 16][..]))
            .collect::<Result<_, _>>()?,
        payload_bytes: (ids.len() * 64 * 4) as u64,
        timeout_ms: 30000,
    };
    let pool = Pool::new(budget.network as u64);
    let channel = Channel::prepare(
        transfer,
        Route {
            hub: a[5].parse()?,
            pins,
            rounds: 1,
        },
        &fs::read(&a[6])?,
        &pool,
    )?;
    let result = tokio::time::timeout(Duration::from_secs(30), async {
        worker
            .prefill(channel.matrix_link().await?, &mut trace)
            .await
    })
    .await;
    ensure!(
        pool.available() == budget.network,
        "network reservation leaked"
    );
    if let Some(scores) = result?? {
        emit(&scores)?;
    }
    Ok(())
}
