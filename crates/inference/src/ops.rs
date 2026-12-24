//! Both local and sharded forward passes share the same validated kernels.
use super::*;
use infer_backend::{Kernel, Op};

fn dispatch(backend: &mut dyn Backend, op: Op, x: &[f32], aux: &[f32]) -> Result<Option<Vec<f32>>> {
    let result = backend.kernel(Kernel::new(op, x, aux)?)?;
    if let Some(y) = &result {
        ensure!(
            y.len() == x.len() && y.iter().all(|v| v.is_finite()),
            "invalid GPU output"
        );
    }
    Ok(result)
}

pub(super) fn norm(backend: &mut dyn Backend, x: &[f32], weights: &[f32]) -> Result<Vec<f32>> {
    if let Some(y) = dispatch(backend, Op::RmsNorm, x, weights)? {
        return Ok(y);
    }
    let mut y = x.to_vec();
    for row in y.chunks_exact_mut(64) {
        let scale = (row.iter().map(|v| v * v).sum::<f32>() / 64. + 1e-5)
            .sqrt()
            .recip();
        for (v, a) in row.iter_mut().zip(weights) {
            *v *= scale * a;
        }
    }
    Ok(y)
}

pub(super) fn rope(
    backend: &mut dyn Backend,
    x: &mut [f32],
    width: usize,
    offset: usize,
) -> Result<()> {
    // Share exact host coefficients across drivers, including cached decode offsets.
    let angles: Vec<_> = (0..x.len() / 2)
        .flat_map(|i| {
            let (s, c) = (((2 * i / width) + offset) as f32
                * 10000f32.powf(-((i % 4) as f32) / 4.))
            .sin_cos();
            [s, c]
        })
        .collect();
    if let Some(y) = dispatch(backend, Op::Rotary, x, &angles)? {
        x.copy_from_slice(&y);
    } else {
        for (pair, cs) in x.chunks_exact_mut(2).zip(angles.chunks_exact(2)) {
            let (a, b) = (pair[0], pair[1]);
            pair[0] = a * cs[1] - b * cs[0];
            pair[1] = a * cs[0] + b * cs[1];
        }
    }
    Ok(())
}

pub(super) fn attend(
    backend: &mut dyn Backend,
    q: &[f32],
    k: &[f32],
    v: &[f32],
    offset: usize,
    heads: usize,
) -> Result<Vec<f32>> {
    ensure!(k.len() == v.len(), "KV mismatch");
    if backend.name() != "cpu:theta" {
        if let Some(y) = dispatch(
            backend,
            Op::Attention { heads, offset },
            q,
            &[k, v].concat(),
        )? {
            return Ok(y);
        }
    }
    Ok(grouped_attention(q, k, v, offset, heads))
}

pub(super) fn swiglu(backend: &mut dyn Backend, gate: &mut [f32], up: &[f32]) -> Result<()> {
    if let Some(y) = dispatch(backend, Op::SwiGlu, gate, up)? {
        gate.copy_from_slice(&y);
    } else {
        for (g, u) in gate.iter_mut().zip(up) {
            *g = *g / (1. + (-*g).exp()) * u;
        }
    }
    Ok(())
}

pub(super) fn add(backend: &mut dyn Backend, x: &mut [f32], part: &[f32]) -> Result<()> {
    if let Some(y) = dispatch(backend, Op::Add, x, part)? {
        x.copy_from_slice(&y);
    } else {
        for (a, b) in x.iter_mut().zip(part) {
            *a += b;
        }
    }
    Ok(())
}
