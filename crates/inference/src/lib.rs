//! Stories260K full-prefix reference and request-local cached generation.
mod generation;
pub mod parallel;
use anyhow::{Result, ensure};
use generation::Cache;
pub use generation::{Generation, KV_BYTES_PER_TOKEN, Sampling, Stop};
use infer_backend::{Backend, Projection};
use infer_cpu::Cpu;
use infer_model_manager::Model;
mod session;
pub use session::Session;

fn project(backend: &mut dyn Backend, x: &[f32], weights: &[f32], k: usize) -> Result<Vec<f32>> {
    let p = Projection::new(x, weights, k)?;
    let (m, n, _) = p.shape();
    let y = backend.multiply(p)?;
    ensure!(
        y.len() == m * n && y.iter().all(|v| v.is_finite()),
        "invalid projection output"
    );
    Ok(y)
}

fn norm(x: &[f32], w: &[f32]) -> Vec<f32> {
    let mut y = x.to_vec();
    for row in y.chunks_exact_mut(64) {
        let scale = (row.iter().map(|v| v * v).sum::<f32>() / 64. + 1e-5)
            .sqrt()
            .recip();
        for (v, a) in row.iter_mut().zip(w) {
            *v *= scale * a;
        }
    }
    y
}

fn rope(x: &mut [f32], width: usize, offset: usize) {
    for (pos, row) in x.chunks_exact_mut(width).enumerate() {
        for (i, pair) in row.chunks_exact_mut(2).enumerate() {
            let (s, c) = ((pos + offset) as f32 * 10000f32.powf(-((i % 4) as f32) / 4.)).sin_cos();
            let (a, b) = (pair[0], pair[1]);
            pair[0] = a * c - b * s;
            pair[1] = a * s + b * c;
        }
    }
}

fn attention(q: &[f32], k: &[f32], v: &[f32], offset: usize) -> Vec<f32> {
    grouped_attention(q, k, v, offset, 8)
}

fn grouped_attention(q: &[f32], k: &[f32], v: &[f32], offset: usize, heads: usize) -> Vec<f32> {
    let stride = heads / 2 * 8;
    let mut y = vec![0.; q.len()];
    for (h, query) in q.chunks_exact(8).enumerate() {
        let pos = offset + h / heads;
        let kv = (h % heads) / 2 * 8;
        let mut scores: Vec<_> = (0..=pos)
            .map(|t| {
                let key = &k[t * stride + kv..][..8];
                query.iter().zip(key).map(|(a, b)| a * b).sum::<f32>() / 8f32.sqrt()
            })
            .collect();
        let max = scores.iter().copied().fold(f32::NEG_INFINITY, f32::max);
        for s in &mut scores {
            *s = (*s - max).exp();
        }
        let sum = scores.iter().sum::<f32>();
        for (t, s) in scores.iter().enumerate() {
            for j in 0..8 {
                y[h * 8 + j] += s / sum * v[t * stride + kv + j];
            }
        }
    }
    y
}

pub fn logits(model: &Model, ids: &[usize]) -> Result<Vec<f32>> {
    run(model, ids, &mut Cpu::default())
}

fn run(model: &Model, ids: &[usize], backend: &mut dyn Backend) -> Result<Vec<f32>> {
    ensure!(
        (1..=128).contains(&ids.len()) && ids.iter().all(|&i| i < 512),
        "invalid C1 token sequence"
    );

    forward(model, ids, backend, None, &|| false, &mut |_, _| Ok(()))
}

fn forward(
    model: &Model,
    ids: &[usize],
    backend: &mut dyn Backend,
    mut cache: Option<&mut Cache>,
    cancel: &dyn Fn() -> bool,
    observe: &mut parallel::Observer<'_>,
) -> Result<Vec<f32>> {
    let offset = cache.as_ref().map_or(0, |c| c.len);
    let emb = model.weight("token_embd")?;
    let mut x: Vec<_> = ids
        .iter()
        .flat_map(|&i| emb[i * 64..][..64].iter().copied())
        .collect();
    for layer in 0..5 {
        generation::check_cancel(cancel)?;
        let w = |name: &str| model.weight(&format!("blk.{layer}.{name}"));
        let a = norm(&x, w("attn_norm")?);
        let mut q = project(backend, &a, w("attn_q")?, 64)?;
        let mut k = project(backend, &a, w("attn_k")?, 64)?;
        let v = project(backend, &a, w("attn_v")?, 64)?;
        rope(&mut q, 64, offset);
        rope(&mut k, 32, offset);
        let att = match cache.as_deref_mut() {
            Some(c) => c.attend(layer, &q, &k, &v),
            None => attention(&q, &k, &v, 0),
        };
        for (r, b) in x
            .iter_mut()
            .zip(project(backend, &att, w("attn_output")?, 64)?)
        {
            *r += b;
        }
        observe(2 * layer, &x)?;
        let a = norm(&x, w("ffn_norm")?);
        let mut gate = project(backend, &a, w("ffn_gate")?, 64)?;
        for (g, u) in gate.iter_mut().zip(project(backend, &a, w("ffn_up")?, 64)?) {
            *g = *g / (1. + (-*g).exp()) * u;
        }
        for (r, b) in x
            .iter_mut()
            .zip(project(backend, &gate, w("ffn_down")?, 172)?)
        {
            *r += b;
        }
        ensure!(x.iter().all(|v| v.is_finite()), "nonfinite layer {layer}");
        observe(2 * layer + 1, &x)?;
    }
    let last = norm(&x[x.len() - 64..], model.weight("output_norm")?);
    project(backend, &last, model.weight("output")?, 64)
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn attention_is_causal_and_shares_pairs_of_heads() {
        let v: Vec<_> = (0..64).map(|i| (i / 8) as f32).collect();
        let y = attention(&[0.; 128], &[0.; 64], &v, 0);
        for (i, row) in y.chunks_exact(8).enumerate() {
            assert_eq!(row, [(i % 8 / 2 + i / 8 * 2) as f32; 8]);
        }
    }
}
