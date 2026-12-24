//! Linux and Windows CUDA driver adapter. No toolkit or CUDA runtime required at build time.
use infer_backend::Backend;
#[cfg(all(
    any(target_os = "linux", target_os = "windows"),
    target_arch = "x86_64"
))]
mod driver {
    use super::*;
    use cudarc::{
        driver::{CudaContext, CudaFunction, CudaStream, LaunchConfig, PushKernelArg},
        nvrtc::Ptx,
    };
    use std::sync::Arc;
    struct Cuda {
        name: String,
        stream: Arc<CudaStream>,
        kernel: CudaFunction,
        packed: CudaFunction,
        a: cudarc::driver::CudaSlice<f32>,
        b: cudarc::driver::CudaSlice<f32>,
        weights: Vec<(usize, usize, u32, bool, cudarc::driver::CudaSlice<f32>)>,
    }
    pub fn open(index: usize) -> anyhow::Result<Box<dyn Backend>> {
        // SAFETY: probe the system driver ABI before cudarc's infallible lazy loader.
        unsafe {
            cudarc::driver::sys::Lib::new(if cfg!(windows) {
                "nvcuda.dll"
            } else {
                "libcuda.so.1"
            })?;
        }
        let ctx = CudaContext::new(index)?;
        let module = ctx.load_module(Ptx::from_src(include_str!("project.ptx")))?;
        Ok(Box::new(Cuda {
            name: format!("cuda:{index} {}", ctx.name()?),
            stream: ctx.default_stream(),
            kernel: module.load_function("project")?,
            packed: module.load_function("packed_rows")?,
            a: ctx.default_stream().alloc_zeros(65536)?,
            b: ctx.default_stream().alloc_zeros(65536)?,
            weights: Vec::new(),
        }))
    }
    impl Backend for Cuda {
        fn pin_rows(&mut self, w: &[f32], k: usize) -> anyhow::Result<usize> {
            let n = infer_backend::stripe(w, k)?;
            self.weights
                .push((k, n, 0, false, self.stream.memcpy_stod(w)?));
            Ok(self.weights.len() - 1)
        }
        fn pin_quant(
            &mut self,
            b: &[u8],
            k: usize,
            kind: u32,
            gated: bool,
        ) -> anyhow::Result<usize> {
            let n = infer_backend::quant_rows(b.len(), k, kind, gated)?;
            // Preserve raw bits, padding just the final word for the common allocation type.
            let data: Vec<f32> = b
                .chunks(4)
                .map(|part| {
                    let mut word = [0; 4];
                    word[..part.len()].copy_from_slice(part);
                    f32::from_le_bytes(word)
                })
                .collect();
            self.weights
                .push((k, n, kind, gated, self.stream.memcpy_stod(&data)?));
            Ok(self.weights.len() - 1)
        }
        fn gated_down(&mut self, gate: usize, down: usize, x: &[f32]) -> anyhow::Result<Vec<f32>> {
            let (k, n, kind, gated, w) = self
                .weights
                .get(gate)
                .ok_or_else(|| anyhow::anyhow!("bad gate"))?;
            let (width, out, ty, other, b) = self
                .weights
                .get(down)
                .ok_or_else(|| anyhow::anyhow!("bad down"))?;
            anyhow::ensure!(
                *gated
                    && !other
                    && k == out
                    && n == width
                    && *k == x.len()
                    && x.iter().all(|v| v.is_finite()),
                "invalid CUDA FFN"
            );
            self.stream
                .memcpy_htod(x, &mut self.a.slice_mut(..x.len()))?;
            Self::launch(
                &self.stream,
                &self.packed,
                &self.a,
                w,
                &mut self.b,
                [*n as u32, 1, *k as u32, *kind],
            )?;
            Self::launch(
                &self.stream,
                if *ty == 0 { &self.kernel } else { &self.packed },
                &self.b,
                b,
                &mut self.a,
                [
                    *out as u32,
                    if *ty == 0 { *out as u32 } else { 0 },
                    *n as u32,
                    *ty,
                ],
            )?;
            Ok(self.stream.memcpy_dtov(&self.a.slice(..*out))?)
        }
        fn matvec(&mut self, slot: usize, x: &[f32]) -> anyhow::Result<Vec<f32>> {
            let (k, n, kind, gated, w) = self
                .weights
                .get(slot)
                .ok_or_else(|| anyhow::anyhow!("bad CUDA handle"))?;
            anyhow::ensure!(
                x.len() == *k && x.iter().all(|v| v.is_finite()),
                "invalid input"
            );
            self.stream
                .memcpy_htod(x, &mut self.a.slice_mut(..x.len()))?;
            Self::launch(
                &self.stream,
                if *kind == 0 {
                    &self.kernel
                } else {
                    &self.packed
                },
                &self.a,
                w,
                &mut self.b,
                [
                    *n as u32,
                    if *kind == 0 {
                        *n as u32
                    } else {
                        u32::from(*gated)
                    },
                    *k as u32,
                    *kind,
                ],
            )?;
            Ok(self.stream.memcpy_dtov(&self.b.slice(..*n))?)
        }
        fn name(&self) -> &str {
            &self.name
        }
        fn multiply(&mut self, p: infer_backend::Projection<'_>) -> anyhow::Result<Vec<f32>> {
            let (x, w) = p.inputs();
            let (m, n, k) = p.shape();
            self.dispatch(x, w, [(m * n) as u32, n as u32, k as u32, 0])
        }
        fn kernel(&mut self, op: infer_backend::Kernel<'_>) -> anyhow::Result<Option<Vec<f32>>> {
            let (x, w, args) = op.buffers();
            self.dispatch(x, w, args).map(Some)
        }
    }
    impl Cuda {
        fn dispatch(
            &self,
            x: &[f32],
            w: &[f32],
            [count, n, k, op]: [u32; 4],
        ) -> anyhow::Result<Vec<f32>> {
            let w = self.stream.memcpy_stod(w)?;
            let x = self.stream.memcpy_stod(x)?;
            let mut y = self.stream.alloc_zeros(count as usize)?;
            Self::launch(
                &self.stream,
                &self.kernel,
                &x,
                &w,
                &mut y,
                [count, n, k, op],
            )?;
            Ok(self.stream.memcpy_dtov(&y)?)
        }
        fn launch(
            stream: &Arc<CudaStream>,
            kernel: &CudaFunction,
            x: &cudarc::driver::CudaSlice<f32>,
            w: &cudarc::driver::CudaSlice<f32>,
            y: &mut cudarc::driver::CudaSlice<f32>,
            [count, n, k, op]: [u32; 4],
        ) -> anyhow::Result<()> {
            let mut launch = stream.launch_builder(kernel);
            launch
                .arg(x)
                .arg(w)
                .arg(y)
                .arg(&count)
                .arg(&n)
                .arg(&k)
                .arg(&op);
            // SAFETY: the PTX signature matches these seven arguments. Projection, Kernel or the validated
            // resident stripe bounds every access. Packed rows have one writer per warp.
            unsafe {
                launch.launch(LaunchConfig::for_num_elems(if op >= 6 {
                    count * 32
                } else {
                    infer_backend::threads(count, op)
                }))?;
            }
            Ok(())
        }
    }
}
#[cfg(all(
    any(target_os = "linux", target_os = "windows"),
    target_arch = "x86_64"
))]
pub use driver::open;
#[cfg(not(all(
    any(target_os = "linux", target_os = "windows"),
    target_arch = "x86_64"
)))]
pub fn open(_: usize) -> anyhow::Result<Box<dyn Backend>> {
    anyhow::bail!("CUDA unavailable on this platform")
}
