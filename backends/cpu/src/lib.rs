//! Local CPU execution. Call on a compute thread, outside the async control loop.
use infer_tensor::{Error, Layout, Pool, Tensor};

const ROWS_PER_CALL: usize = 32;

/// Compute X[m,k] W[k,n]. The caller owns inputs; the returned tensor owns Y.
pub fn matmul(pool: &Pool, x: &Tensor, w: &Tensor) -> Result<Tensor, Error> {
    matmul_cancellable(pool, x, w, || false)
}

/// Check for cancellation before allocation, during packing and between native
/// calls. Never expose a partially computed result.
pub fn matmul_cancellable(
    pool: &Pool,
    x: &Tensor,
    w: &Tensor,
    mut cancelled: impl FnMut() -> bool,
) -> Result<Tensor, Error> {
    let (m, k) = x.layout().matrix()?;
    let (wk, n) = w.layout().matrix()?;
    if k != wk {
        return Err(Error::Shape);
    }
    let output = Layout::contiguous(&[m, n])?;
    if [x.layout(), w.layout(), &output]
        .iter()
        .any(|l| l.elements() > i32::MAX as usize)
    {
        return Err(Error::Overflow);
    }
    if cancelled() {
        return Err(Error::Cancelled);
    }
    let mut y = Tensor::zeros(pool, output)?;
    // Pack right-hand columns once for sequential loads.
    let mut wt = Tensor::zeros(pool, Layout::contiguous(&[n, k])?)?;
    for (row, values) in w.data().chunks_exact(n).enumerate() {
        if row % ROWS_PER_CALL == 0 && cancelled() {
            return Err(Error::Cancelled);
        }
        for (col, &value) in values.iter().enumerate() {
            if !value.is_finite() {
                return Err(Error::NonFinite);
            }
            wt.data_mut()[col * k + row] = value;
        }
    }
    let rows = m.min(ROWS_PER_CALL);
    for (input, out) in x
        .data()
        .chunks(rows * k)
        .zip(y.data_mut().chunks_mut(rows * n))
    {
        if cancelled() {
            return Err(Error::Cancelled);
        }
        if input.iter().any(|v| !v.is_finite()) {
            return Err(Error::NonFinite);
        }
        multiply_rows(input, wt.data(), k, out)?;
        if out.iter().any(|v| !v.is_finite()) {
            return Err(Error::NonFinite);
        }
    }
    if cancelled() {
        return Err(Error::Cancelled);
    }
    Ok(y)
}

/// The projection path borrows immutable row-major weights without repacking.
pub struct Cpu(pub Pool);
impl Default for Cpu {
    fn default() -> Self {
        Self(Pool::new(8 << 20))
    }
}
impl infer_backend::Backend for Cpu {
    fn active_bytes(&self) -> usize {
        self.0.usage().active_bytes
    }
    fn name(&self) -> &str {
        "cpu:theta"
    }
    fn multiply(&mut self, p: infer_backend::Projection<'_>) -> anyhow::Result<Vec<f32>> {
        let (m, n, k) = p.shape();
        let (x, w) = p.inputs();

        let mut y = vec![0.; m * n];
        multiply_rows(x, w, k, &mut y)?;
        Ok(y)
    }
}

/// Independent lanes expose vectorization without requiring a platform ABI.
pub fn dot(x: &[f32], w: &[f32]) -> f32 {
    assert_eq!(x.len(), w.len());
    let mut sums = [0f32; 8];
    let mut a = x.chunks_exact(8);
    let mut b = w.chunks_exact(8);
    for (l, r) in a.by_ref().zip(b.by_ref()) {
        for j in 0..8 {
            sums[j] += l[j] * r[j];
        }
    }
    sums.iter().sum::<f32>()
        + a.remainder()
            .iter()
            .zip(b.remainder())
            .map(|(p, q)| p * q)
            .sum::<f32>()
}
pub fn multiply_rows(x: &[f32], w: &[f32], k: usize, y: &mut [f32]) -> Result<(), Error> {
    if k == 0 || x.is_empty() || w.is_empty() || x.len() % k != 0 || w.len() % k != 0 {
        return Err(Error::Shape);
    }
    let n = w.len() / k;
    if (x.len() / k).checked_mul(n) != Some(y.len()) {
        return Err(Error::Length);
    }
    for (input, output) in x.chunks_exact(k).zip(y.chunks_exact_mut(n)) {
        for (dst, weight) in output.iter_mut().zip(w.chunks_exact(k)) {
            *dst = dot(input, weight);
            if !dst.is_finite() {
                return Err(Error::NonFinite);
            }
        }
    }
    Ok(())
}
pub mod packed;
