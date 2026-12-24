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
        weights: Vec<(usize, usize, cudarc::driver::CudaSlice<f32>)>,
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
            weights: Vec::new(),
        }))
    }
    impl Backend for Cuda {
        fn pin_rows(&mut self, w: &[f32], k: usize) -> anyhow::Result<usize> {
            let n = infer_backend::stripe(w, k)?;
            self.weights.push((k, n, self.stream.memcpy_stod(w)?));
            Ok(self.weights.len() - 1)
        }
        fn matvec(&mut self, slot: usize, x: &[f32]) -> anyhow::Result<Vec<f32>> {
            let (k, n, w) = self
                .weights
                .get(slot)
                .ok_or_else(|| anyhow::anyhow!("bad CUDA handle"))?;
            anyhow::ensure!(
                x.len() == *k && x.iter().all(|v| v.is_finite()),
                "invalid input"
            );
            self.project_stored(x, w, [*n as u32, *n as u32, *k as u32, 0])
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
            self.project_stored(x, &w, [count, n, k, op])
        }
        fn project_stored(
            &self,
            x: &[f32],
            w: &cudarc::driver::CudaSlice<f32>,
            [count, n, k, op]: [u32; 4],
        ) -> anyhow::Result<Vec<f32>> {
            let x = self.stream.memcpy_stod(x)?;
            let mut y = self.stream.alloc_zeros::<f32>(count as usize)?;
            let mut launch = self.stream.launch_builder(&self.kernel);
            launch
                .arg(&x)
                .arg(w)
                .arg(&mut y)
                .arg(&count)
                .arg(&n)
                .arg(&k)
                .arg(&op);
            // SAFETY: the PTX signature matches these seven arguments. Projection or Kernel
            // bounds all products, each thread writes one unique in-range element.
            unsafe {
                launch.launch(LaunchConfig::for_num_elems(infer_backend::threads(
                    count, op,
                )))?;
            }
            Ok(self.stream.memcpy_dtov(&y)?)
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
