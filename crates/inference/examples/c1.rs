use anyhow::{Result, ensure};
use infer_model_manager::Model;
fn top5(x: &[f32]) -> Vec<usize> {
    let mut ids: Vec<_> = (0..x.len()).collect();
    ids.sort_by(|&a, &b| x[b].total_cmp(&x[a]));
    ids.truncate(5);
    ids
}
fn main() -> Result<()> {
    let args: Vec<_> = std::env::args().collect();
    ensure!(args.len() >= 4, "usage: c1 MODEL REFERENCE TOKEN...");
    let model = Model::load(&args[1])?;
    let ids: Vec<usize> = args[3..]
        .iter()
        .map(|s| s.parse())
        .collect::<Result<_, _>>()?;
    let actual = infer_inference::logits(&model, &ids)?;
    let expected: Vec<f32> = std::fs::read_to_string(&args[2])?
        .lines()
        .map(str::parse)
        .collect::<Result<_, _>>()?;
    ensure!(
        actual.len() == 512 && expected.len() == 512,
        "wrong logits length"
    );
    let mut max = 0f32;
    for (i, (&a, &b)) in actual.iter().zip(&expected).enumerate() {
        let diff = (a - b).abs();
        ensure!(
            a.is_finite() && b.is_finite() && diff <= 1e-4 + 1e-5 * b.abs(),
            "position {} logit {i}: {a} vs {b}",
            ids.len() - 1
        );
        max = max.max(diff);
    }
    let top = top5(&actual);
    ensure!(top == top5(&expected), "top-5 mismatch");
    println!(
        "tokens={ids:?} logits=512 max_abs={max:e} top5={top:?} first={:?}",
        model.token(top[0]).unwrap()
    );
    Ok(())
}
