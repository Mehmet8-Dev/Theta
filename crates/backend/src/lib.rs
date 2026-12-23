//! Synchronous F32 projections. Device resources never escape an implementation.
use anyhow::{Result, ensure};

/// X[m,k] times W[n,k] transposed. Private dimensions protect device indexing.
#[derive(Clone, Copy)]
pub struct Projection<'a> {
    x: &'a [f32],
    w: &'a [f32],
    k: usize,
}
impl<'a> Projection<'a> {
    pub fn new(x: &'a [f32], w: &'a [f32], k: usize) -> Result<Self> {
        ensure!(
            k > 0 && !x.is_empty() && !w.is_empty() && x.len() % k == 0 && w.len() % k == 0,
            "invalid projection shape"
        );
        let (m, n) = (x.len() / k, w.len() / k);
        // Bound the C1 payload and shader dispatch before allocation or narrowing.
        ensure!(
            m <= 128 && n <= 512 && k <= 512,
            "outside C1 projection limits"
        );
        ensure!(
            x.iter().chain(w).all(|f| f.is_finite()),
            "nonfinite projection input"
        );
        Ok(Self { x, w, k })
    }
    pub fn inputs(self) -> (&'a [f32], &'a [f32]) {
        (self.x, self.w)
    }
    pub fn shape(self) -> (usize, usize, usize) {
        (self.x.len() / self.k, self.w.len() / self.k, self.k)
    }
}

pub trait Backend {
    fn name(&self) -> &str;
    fn multiply(&mut self, p: Projection<'_>) -> Result<Vec<f32>>;
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn rejects_unsafe_dispatches() {
        for (x, k) in [
            (&[][..], 1),
            (&[1.][..], 0),
            (&[1.][..], 2),
            (&[f32::NAN][..], 1),
            (&[0.; 129][..], 1),
        ] {
            assert!(Projection::new(x, &[1.], k).is_err());
        }
        assert!(Projection::new(&[1.], &[0.; 513], 1).is_err());
    }
}
