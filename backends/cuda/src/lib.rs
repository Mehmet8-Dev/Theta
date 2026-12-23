//! Linux CUDA driver adapter. No toolkit or CUDA runtime required at build time.
use infer_backend::Backend;
#[cfg(all(target_os = "linux", target_arch = "x86_64"))]
mod linux {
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
    }
    pub fn open(index: usize) -> anyhow::Result<Box<dyn Backend>> {
        // SAFETY: probe the system driver ABI before cudarc's infallible lazy loader.
        unsafe {
            cudarc::driver::sys::Lib::new("libcuda.so.1")?;
        }
        let ctx = CudaContext::new(index)?;
        let module = ctx.load_module(Ptx::from_src(include_str!("project.ptx")))?;
        Ok(Box::new(Cuda {
            name: format!("cuda:{index} {}", ctx.name()?),
            stream: ctx.default_stream(),
            kernel: module.load_function("project")?,
        }))
    }
    impl Backend for Cuda {
        fn name(&self) -> &str {
            &self.name
        }
        fn multiply(&mut self, p: infer_backend::Projection<'_>) -> anyhow::Result<Vec<f32>> {
            let (x, w) = p.inputs();
            let (m, n, k) = p.shape();
            let (count, n, k) = ((m * n) as u32, n as u32, k as u32);
            let x = self.stream.memcpy_stod(x)?;
            let w = self.stream.memcpy_stod(w)?;
            let mut y = self.stream.alloc_zeros::<f32>(count as usize)?;
            let mut launch = self.stream.launch_builder(&self.kernel);
            launch
                .arg(&x)
                .arg(&w)
                .arg(&mut y)
                .arg(&count)
                .arg(&n)
                .arg(&k);
            // SAFETY: the PTX signature matches these six arguments. Projection
            // bounds all products, each thread writes one unique in-range element.
            unsafe {
                launch.launch(LaunchConfig::for_num_elems(count))?;
            }
            Ok(self.stream.memcpy_dtov(&y)?)
        }
    }
}
#[cfg(all(target_os = "linux", target_arch = "x86_64"))]
pub use linux::open;
#[cfg(not(all(target_os = "linux", target_arch = "x86_64")))]
pub fn open(_: usize) -> anyhow::Result<Box<dyn Backend>> {
    anyhow::bail!("CUDA unavailable on this platform")
}
