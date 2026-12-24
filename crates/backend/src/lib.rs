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

pub trait Backend: Send {
    /// Upload immutable row-major weights once. The handle belongs to this device.
    fn pin_rows(&mut self, _w: &[f32], _k: usize) -> Result<usize> {
        anyhow::bail!("resident weights unavailable")
    }
    /// Packed GGUF rows, optionally gate rows followed by matching up rows.
    fn pin_quant(&mut self, _bytes: &[u8], _k: usize, _kind: u32, _gated: bool) -> Result<usize> {
        anyhow::bail!("packed weights unavailable")
    }
    /// Run a packed SwiGLU projection and its down projection without host staging.
    fn gated_down(&mut self, gate: usize, down: usize, x: &[f32]) -> Result<Vec<f32>> {
        let h = self.matvec(gate, x)?;
        self.matvec(down, &h)
    }
    fn matvec(&mut self, _slot: usize, _x: &[f32]) -> Result<Vec<f32>> {
        anyhow::bail!("unknown weight handle")
    }
    /// None selects the reference implementation for this operation.
    fn kernel(&mut self, _: Kernel<'_>) -> Result<Option<Vec<f32>>> {
        Ok(None)
    }
    /// Outstanding temporary tensor reservations after synchronous dispatch.
    fn active_bytes(&self) -> usize {
        0
    }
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

/// Additional transformer operations. The validation boundary is shared by
/// both hardware APIs. A GPU receives only bounded, complete F32 buffers.
#[derive(Clone, Copy)]
pub enum Op {
    Add,
    SwiGlu,
    RmsNorm,
    Rotary,
    Attention { heads: usize, offset: usize },
}

#[derive(Clone, Copy)]
pub struct Kernel<'a> {
    x: &'a [f32],
    aux: &'a [f32],
    args: [u32; 4],
}
impl<'a> Kernel<'a> {
    pub fn new(op: Op, x: &'a [f32], aux: &'a [f32]) -> Result<Self> {
        let count = x.len();
        ensure!((1..=128 * 512).contains(&count), "invalid kernel length");
        let (code, n, k, expected) = match op {
            Op::Add => (1, 0, 0, count),
            Op::SwiGlu => (2, 0, 0, count),
            Op::RmsNorm => {
                ensure!(count % 64 == 0, "invalid RMS row");
                (3, 0, 0, 64)
            }
            Op::Rotary => {
                ensure!(count % 8 == 0, "invalid rotary head");
                (4, 0, 0, count)
            }
            Op::Attention { heads, offset } => {
                ensure!(
                    matches!(heads, 2 | 4 | 6 | 8) && count % (8 * heads) == 0,
                    "invalid attention shape"
                );
                let rows = count / (8 * heads);
                ensure!(offset < 128 && offset + rows <= 128, "invalid KV cursor");
                (5, heads, offset, (offset + rows) * 8 * heads)
            }
        };
        ensure!(
            aux.len() == expected && x.iter().chain(aux).all(|v| v.is_finite()),
            "invalid kernel input"
        );
        Ok(Self {
            x,
            aux,
            args: [count as u32, n as u32, k as u32, code],
        })
    }
    pub fn buffers(self) -> (&'a [f32], &'a [f32], [u32; 4]) {
        (self.x, self.aux, self.args)
    }
}

/// RMS is row-wise, rotary is pair-wise and attention runs once per head.
pub fn threads(count: u32, op: u32) -> u32 {
    count
        / match op {
            3 => 64,
            4 => 2,
            5 => 8,
            _ => 1,
        }
}

#[cfg(test)]
mod kernel_tests {
    use super::*;

    #[test]
    fn rejects_bad_rows_and_out_of_bounds_cache_reads() {
        assert!(Kernel::new(Op::Add, &[1.], &[]).is_err());
        assert!(Kernel::new(Op::SwiGlu, &[f32::NAN], &[1.]).is_err());
        assert!(Kernel::new(Op::RmsNorm, &[0.; 63], &[0.; 64]).is_err());
        assert!(Kernel::new(Op::Rotary, &[1.; 9], &[2.; 9]).is_err());
        let valid = Op::Attention {
            heads: 2,
            offset: 127,
        };
        assert!(Kernel::new(valid, &[0.; 16], &[0.; 2048]).is_ok());
        assert!(Kernel::new(valid, &[0.; 16], &[0.; 2047]).is_err());
        assert!(Kernel::new(valid, &[0.; 32], &[0.; 2064]).is_err());
        for heads in [0, 1, 3, usize::MAX] {
            assert!(Kernel::new(Op::Attention { heads, offset: 0 }, &[0.; 16], &[0.; 16]).is_err());
        }
    }
}

/// One bounded matrix stripe, valid on both GPU adapters.
pub fn stripe(w: &[f32], k: usize) -> Result<usize> {
    ensure!(
        (1..=65536).contains(&k)
            && !w.is_empty()
            && w.len() % k == 0
            && w.len() <= 4 * 1024 * 1024
            && w.len() / k <= 65536
            && w.iter().all(|x| x.is_finite()),
        "invalid resident matrix"
    );
    Ok(w.len() / k)
}

/// Validate the exact storage footprint before indexing a packed device buffer.
pub fn quant_rows(bytes: usize, k: usize, kind: u32, gated: bool) -> Result<usize> {
    let (block, size) = match kind {
        6 => (32, 22),
        8 => (32, 34),
        12 => (256, 144),
        14 => (256, 210),
        _ => anyhow::bail!("unsupported GPU format"),
    };
    ensure!(
        (1..=65536).contains(&k) && k % block == 0 && bytes <= 64 << 20,
        "invalid packed shape"
    );
    let step = (k / block) * size * if gated { 2 } else { 1 };
    let n = bytes / step;
    ensure!(
        bytes % step == 0 && (1..=65535).contains(&n),
        "invalid packed row count"
    );
    Ok(n)
}
