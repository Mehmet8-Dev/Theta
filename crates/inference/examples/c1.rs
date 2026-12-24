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
    if args[2] == "--cpu-reference" {
        for value in infer_inference::logits(&model, &ids)? {
            println!("{value}");
        }
        return Ok(());
    }
    let mut session = infer_inference::Session::new(
        &std::env::var("THETA_BACKEND").unwrap_or_else(|_| "cpu".into()),
    )?;

    let expected: Vec<f32> = std::fs::read_to_string(&args[2])?
        .lines()
        .map(str::parse)
        .collect::<Result<_, _>>()?;
    let samples: usize = std::env::var("THETA_SAMPLES")
        .unwrap_or_else(|_| "1".into())
        .parse()?;
    ensure!((1..=10000).contains(&samples), "invalid sample count");
    let warm = if samples > 1 { 10 } else { 0 };
    let mut times = Vec::new();
    let mut max = 0f32;
    let top = top5(&expected);
    let selected = session.name().to_owned();
    for i in 0..warm + samples {
        let start = std::time::Instant::now();
        let actual = session.logits(&model, &ids)?;
        let elapsed = start.elapsed().as_nanos();
        if samples > 1 {
            ensure!(
                session.name() == selected,
                "backend changed during benchmark"
            );
        }
        if i >= warm {
            times.push(elapsed);
        }
        ensure!(
            actual.len() == 512 && expected.len() == 512,
            "wrong logits length"
        );

        for (i, (&a, &b)) in actual.iter().zip(&expected).enumerate() {
            let diff = (a - b).abs();
            ensure!(
                a.is_finite() && b.is_finite() && diff <= 1e-4 + 1e-5 * b.abs(),
                "position {} logit {i}: {a} vs {b}",
                ids.len() - 1
            );
            max = max.max(diff);
        }
        ensure!(top == top5(&actual), "top-5 mismatch");
    }
    eprintln!("backend={} warnings={:?}", session.name(), session.warnings);
    if samples > 1 {
        times.sort_unstable();
        let ns = |p: usize| times[(samples * p - 1) / 100];
        println!(
            "backend={} samples={samples} p50_ns={} p95_ns={} p99_ns={}",
            session.name(),
            ns(50),
            ns(95),
            ns(99)
        );
    }
    println!(
        "tokens={ids:?} logits=512 max_abs={max:e} top5={top:?} first={:?}",
        model.token(top[0]).unwrap()
    );
    Ok(())
}
