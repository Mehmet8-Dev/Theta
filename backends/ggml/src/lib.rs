//! Synchronous GGML boundary. No native pointer escapes a call.
use infer_tensor::{Error, Layout, Pool, Tensor};
use std::ffi::c_void;

unsafe extern "C" {
    fn theta_graph_bytes() -> usize;
    fn theta_matmul(
        m: i32,
        k: i32,
        n: i32,
        x: *const f32,
        wt: *const f32,
        y: *mut f32,
        arena: *mut c_void,
        work: *mut c_void,
        work_bytes: *mut usize,
    ) -> i32;
}

// Back the native arena and scratch space with charged, uniquely owned storage.
// Include enough headroom for a 64-byte aligned start within the allocation.
struct Scratch(Tensor);
impl Scratch {
    fn new(pool: &Pool, bytes: usize) -> Result<Self, Error> {
        let len = bytes
            .checked_add(63)
            .ok_or(Error::Overflow)?
            .div_ceil(size_of::<f32>());
        Ok(Self(Tensor::zeros(pool, Layout::contiguous(&[len])?)?))
    }
    fn ptr(&mut self) -> *mut c_void {
        let p = self.0.data_mut().as_mut_ptr().cast::<u8>();
        p.wrapping_add(p.align_offset(64)).cast()
    }
}

/// Multiply row-major X[m,k] by the transpose of prepacked WT[n,k].
/// B1 supports complete rows and a single native CPU thread.
pub fn multiply_rows(pool: &Pool, x: &[f32], wt: &Tensor, y: &mut [f32]) -> Result<(), Error> {
    let (n, k) = wt.layout().matrix()?;
    if x.is_empty() || x.len() % k != 0 {
        return Err(Error::Shape);
    }
    let m = x.len() / k;
    let size = m.checked_mul(n).ok_or(Error::Overflow)?;
    if y.len() != size {
        return Err(Error::Length);
    }
    // GGML's CPU kernels use signed int loop counters.
    if [x.len(), wt.data().len(), size]
        .into_iter()
        .any(|v| v > i32::MAX as usize)
    {
        return Err(Error::Overflow);
    }
    // SAFETY: the size function has no pointer arguments or preconditions.
    let bytes = unsafe { theta_graph_bytes() };
    let mut arena = Scratch::new(pool, bytes)?;
    let mut work = None;
    let mut work_bytes = 0;
    for attempt in 0..2 {
        let scratch = work.as_mut().map_or(std::ptr::null_mut(), Scratch::ptr);
        // SAFETY: lengths above match the three dense tensors. The output and
        // aligned scratch buffers are disjoint exclusive borrows. GGML only reads
        // the inputs and destroys the context before returning. The first call
        // reports any required workspace without computing when it is absent.
        let status = unsafe {
            theta_matmul(
                m as i32,
                k as i32,
                n as i32,
                x.as_ptr(),
                wt.data().as_ptr(),
                y.as_mut_ptr(),
                arena.ptr(),
                scratch,
                &mut work_bytes,
            )
        };
        match status {
            0 => return Ok(()),
            1 if attempt == 0 => work = Some(Scratch::new(pool, work_bytes)?),
            _ => return Err(Error::Backend),
        }
    }
    Err(Error::Backend)
}
