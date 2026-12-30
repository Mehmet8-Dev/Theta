//! CUDA module ownership with stack-backed launch parameters.
use super::*;
use cudarc::driver::result;
use std::ffi::{CStr, CString, c_void};

pub(super) struct Module {
    raw: sys::CUmodule,
    context: Arc<CudaContext>,
}

// SAFETY: the module is immutable after loading. CUDA contexts can be bound
// on multiple threads, and each launch uses its caller's stream.
unsafe impl Send for Module {}
unsafe impl Sync for Module {}

impl Module {
    pub(super) fn load(context: &Arc<CudaContext>, ptx: &str) -> anyhow::Result<Arc<Self>> {
        context.bind_to_thread()?;
        let ptx = CString::new(ptx)?;
        // SAFETY: CUDA parses the null-terminated PTX during this call.
        let raw = unsafe { result::module::load_data(ptx.as_ptr().cast()) }?;
        Ok(Arc::new(Self {
            raw,
            context: context.clone(),
        }))
    }

    pub(super) fn function(self: &Arc<Self>, name: &CStr) -> anyhow::Result<Function> {
        self.context.bind_to_thread()?;
        // SAFETY: the module remains owned by the returned kernel.
        let raw = unsafe { result::module::get_function(self.raw, name.into()) }?;
        Ok(Function {
            raw,
            module: self.clone(),
        })
    }
}

impl Drop for Module {
    fn drop(&mut self) {
        if self.context.bind_to_thread().is_ok() {
            // SAFETY: the last kernel owner has released this module.
            self.context
                .record_err(unsafe { result::module::unload(self.raw) });
        }
    }
}

pub(super) struct Function {
    raw: sys::CUfunction,
    module: Arc<Module>,
}

// SAFETY: CUDA function handles are immutable and retain their module.
unsafe impl Send for Function {}
unsafe impl Sync for Function {}

impl Function {
    /// The caller supplies the matching PTX ABI and retains all referenced
    /// device storage until the submission completes.
    pub(super) unsafe fn launch(
        &self,
        stream: &CudaStream,
        config: LaunchConfig,
        parameters: &mut [*mut c_void],
    ) -> anyhow::Result<()> {
        anyhow::ensure!(
            stream.context() == &self.module.context,
            "foreign CUDA kernel context"
        );
        // SAFETY: the caller validated the parameter extents. The driver
        // copies the scalar argument values during launch.
        unsafe {
            result::launch_kernel(
                self.raw,
                config.grid_dim,
                config.block_dim,
                config.shared_mem_bytes,
                stream.cu_stream(),
                parameters,
            )?;
        }
        Ok(())
    }
}

pub(super) fn parameter<T>(value: &T) -> *mut c_void {
    std::ptr::from_ref(value).cast_mut().cast()
}
