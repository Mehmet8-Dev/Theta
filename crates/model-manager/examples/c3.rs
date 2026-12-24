//! Local staging harness. Only the parent opens the GGUF. Child processes receive
//! the pinned plan digest, rank and weight budget independently of the payload.
use anyhow::{Context, Result, ensure};
use infer_model_manager::{Model, sharding::Plan};
use infer_scheduler::partition::Profile;
use std::{
    env,
    io::{self, Read, Write},
    path::Path,
    process::{Command, Stdio},
};

fn read_u32(r: &mut impl Read) -> Result<u32> {
    let mut bytes = [0; 4];
    r.read_exact(&mut bytes)?;
    Ok(u32::from_le_bytes(bytes))
}
fn receive(args: &[String]) -> Result<()> {
    ensure!(args.len() == 6, "missing rank parameters");
    let rank = args[2].parse()?;
    let budget = args[3].parse()?;
    let digest = &args[4];
    ensure!(digest.len() == 64 && digest.is_ascii(), "invalid digest");
    let mut trusted = [0; 32];
    for (i, b) in trusted.iter_mut().enumerate() {
        *b = u8::from_str_radix(&digest[2 * i..2 * i + 2], 16)?;
    }
    let mut input = io::stdin().lock();
    let mut output = io::stdout().lock();
    let n = read_u32(&mut input)?;
    ensure!(n <= 65536, "manifest too large");
    let mut bytes = vec![0; n as usize];
    input.read_exact(&mut bytes)?;
    let plan = Plan::decode(&bytes, trusted)?;
    let received = plan.stage(rank, budget, Path::new(&args[5]), |index, size| {
        output.write_all(&(index as u32).to_le_bytes())?;
        output.flush()?;
        let mut data = vec![0; size];
        input.read_exact(&mut data)?;
        Ok(data)
    })?;
    output.write_all(&u32::MAX.to_le_bytes())?;
    output.write_all(&(received as u32).to_le_bytes())?;
    Ok(())
}

fn distribute(plan: &Plan, model: &Model, rank: u32, budget: u64, dir: &Path) -> Result<usize> {
    let mut child = Command::new(env::current_exe()?)
        .arg("--receive")
        .arg(rank.to_string())
        .arg(budget.to_string())
        .arg(plan.digest().map(|b| format!("{b:02x}")).concat())
        .arg(dir)
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .spawn()?;
    let result = (|| -> Result<usize> {
        let mut send = child.stdin.take().context("missing pipe")?;
        let mut requests = child.stdout.take().context("missing pipe")?;
        let bytes = plan.encode();
        send.write_all(&(bytes.len() as u32).to_le_bytes())?;
        send.write_all(&bytes)?;
        let mut sent = 0;
        let mut previous = None;
        loop {
            let i = read_u32(&mut requests)?;
            if i == u32::MAX {
                ensure!(
                    read_u32(&mut requests)? as usize == sent,
                    "transfer count mismatch"
                );
                return Ok(sent);
            }
            ensure!(
                previous.is_none_or(|p| p < i),
                "repeated or unordered request"
            );
            previous = Some(i);
            let shard = plan
                .manifest()
                .shards
                .get(i as usize)
                .context("invalid request")?;
            ensure!(shard.rank == rank, "request outside assigned rank");
            let data = plan.payload(model, i as usize)?;
            send.write_all(&data)?;
            sent += data.len();
        }
    })();
    ensure!(child.wait()?.success(), "rank {rank} failed");
    result
}

fn main() -> Result<()> {
    let args: Vec<_> = env::args().collect();
    if args.get(1).is_some_and(|s| s == "--receive") {
        return receive(&args);
    }
    ensure!(
        (5..=7).contains(&args.len()),
        "usage: c3 MODEL CACHE BUDGET_BYTES[:COST] ... (2-4 ranks)"
    );
    let profiles = args[3..]
        .iter()
        .map(|arg| -> Result<Profile> {
            let (bytes, cost) = arg.split_once(':').unwrap_or((arg, "1"));
            Ok(Profile {
                slice_bytes: bytes.parse()?,
                compute_ns_per_k: cost.parse()?,
                network_ns: 0,
            })
        })
        .collect::<Result<Vec<_>>>()?;
    let model = Model::load(&args[1])?;
    let plan = Plan::build(&model, &profiles)?;
    let dir = Path::new(&args[2]);
    std::fs::create_dir_all(dir)?;
    let mut file = tempfile::NamedTempFile::new_in(dir)?;
    file.write_all(&plan.encode())?;
    println!(
        "kv={:?} ffn={:?} shards={}",
        plan.manifest().kv_offsets,
        plan.manifest().ffn_offsets,
        plan.manifest().shards.len()
    );
    let mut total = 0;
    for (i, p) in profiles.iter().enumerate() {
        let rank = i as u32;
        let sent = distribute(
            &plan,
            &model,
            rank,
            p.slice_bytes,
            &dir.join(format!("rank-{i}")),
        )?;
        println!(
            "rank={rank} weights={} transferred={sent}",
            plan.bytes(rank)?
        );
        total += sent;
    }
    file.persist(dir.join("manifest.pb"))?;
    println!("total_transferred={total}");
    Ok(())
}
