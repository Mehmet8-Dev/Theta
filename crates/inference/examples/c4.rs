//! Separate processes for the full CPU oracle and the sharded QUIC participants.
use anyhow::{Result, ensure};
mod common;
use infer_inference::parallel::reference;
use infer_model_manager::Model;
use std::{
    env,
    io::{self, Write},
    time::Duration,
};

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
    let (worker, channel, pool) = common::prepare(&a, &ids, 0, "prefill")?;
    let budget = worker.budget();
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
