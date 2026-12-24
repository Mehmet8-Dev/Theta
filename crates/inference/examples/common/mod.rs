use anyhow::{Result, ensure};
use infer_core::{Epoch, NodeId, RunId, TransferPlan};
use infer_inference::parallel::Rank;
use infer_model_manager::sharding::Plan;
use infer_transport::{Channel, Pool, Route};
use sha2::{Digest, Sha256};
use std::{fs, io::Read, path::Path};

fn digest(s: &str) -> Result<[u8; 32]> {
    ensure!(s.len() == 64 && s.is_ascii(), "expected SHA-256");
    let mut out = [0; 32];
    for (i, b) in out.iter_mut().enumerate() {
        *b = u8::from_str_radix(&s[2 * i..2 * i + 2], 16)?;
    }
    Ok(out)
}

pub fn prepare(
    a: &[String],
    ids: &[usize],
    max_new: usize,
    config: &str,
) -> Result<(Rank, Channel, Pool)> {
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
    let worker = Rank::load_for(
        &plan,
        rank,
        &root.join(format!("rank-{rank}")),
        ids,
        a[4].parse()?,
        max_new,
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
    nonce.update(if a[0].starts_with("api-") {
        b"api"
    } else {
        a[0].as_bytes()
    });
    nonce.update((max_new as u64).to_be_bytes());
    nonce.update(config.as_bytes());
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
    Ok((worker, channel, pool))
}
