use anyhow::{Result, ensure};
use infer_inference::{KV_BYTES_PER_TOKEN, Sampling, Session};
use infer_model_manager::Model;
use infer_tensor::Pool;
fn main() -> Result<()> {
    let a: Vec<_> = std::env::args().collect();
    ensure!(
        matches!(a.len(), 4 | 6),
        "usage: c2 MODEL PROMPT MAX_NEW [SEED TEMPERATURE]"
    );
    let model = Model::load(&a[1])?;
    let sampling = if a.len() == 6 {
        Sampling::Temperature {
            seed: a[4].parse()?,
            temperature: a[5].parse()?,
        }
    } else {
        Sampling::Greedy
    };
    let mut session =
        Session::new(&std::env::var("THETA_BACKEND").unwrap_or_else(|_| "cpu".into()))?;
    let pool = Pool::new(128 * KV_BYTES_PER_TOKEN);
    let result = session.generate(&model, &a[2], a[3].parse()?, sampling, &pool, || false)?;
    ensure!(pool.usage().active_bytes == 0, "KV leak");
    eprintln!(
        "backend={} stop={:?} tokens={} peak_kv_bytes={} warnings={:?}",
        session.name(),
        result.stop,
        result.ids.len(),
        pool.usage().peak_active_bytes,
        session.warnings
    );
    println!("{}{}", a[2], result.text);
    Ok(())
}
