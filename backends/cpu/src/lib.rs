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
    // ggml_mul_mat consumes the right matrix as rows of dot-product weights.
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
        infer_ggml::multiply_rows(pool, input, &wt, out)?;
        if out.iter().any(|v| !v.is_finite()) {
            return Err(Error::NonFinite);
        }
    }
    if cancelled() {
        return Err(Error::Cancelled);
    }
    Ok(y)
}

/// One reusable GGML CPU workspace per inference session.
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
        "cpu:ggml"
    }
    fn multiply(&mut self, p: infer_backend::Projection<'_>) -> anyhow::Result<Vec<f32>> {
        let (m, n, k) = p.shape();
        let (x, w) = p.inputs();
        let wt = Tensor::from_slice(&self.0, Layout::contiguous(&[n, k])?, w)?;
        let mut y = vec![0.; m * n];
        infer_ggml::multiply_rows(&self.0, x, &wt, &mut y)?;
        Ok(y)
    }
}
