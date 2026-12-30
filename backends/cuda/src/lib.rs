//! Linux and Windows CUDA driver adapter. No toolkit or CUDA runtime required at build time.
use infer_backend::Backend;
#[cfg(all(
    any(target_os = "linux", target_os = "windows"),
    target_arch = "x86_64"
))]
mod driver {
    use super::*;
    mod attention;
    mod decoder;
    mod kernel;
    mod mapped;
    use cudarc::driver::{CudaContext, CudaStream, LaunchConfig};
    use cudarc::driver::{CudaEvent, sys};
    use infer_backend::profile;
    use kernel::{Function, Module, parameter};
    use std::sync::Arc;
    fn mark(stream: &CudaStream) -> anyhow::Result<Option<CudaEvent>> {
        if profile::active().is_some() {
            Ok(Some(stream.record_event(Some(
                sys::CUevent_flags::CU_EVENT_DEFAULT,
            ))?))
        } else {
            Ok(None)
        }
    }
    fn elapsed(
        start: Option<&CudaEvent>,
        end: Option<&CudaEvent>,
        label: &'static str,
        width: usize,
    ) -> anyhow::Result<()> {
        if let (Some(a), Some(b)) = (start, end) {
            let ns = (a.elapsed_ms(b)? * 1e6).round() as u64;
            profile::count(|s| s.operators.push((label, width, ns)));
        }
        Ok(())
    }
    struct Cuda {
        staging: Option<mapped::Staging>,
        driver: String,
        name: String,
        stream: Arc<CudaStream>,
        kernel: Function,
        packed: Function,
        select: Function,
        attention: attention::Kernels,
        decoder: Option<decoder::Decoder>,
        kv: Option<attention::Arena>,
        attention_stripes: Vec<Box<[usize]>>,
        winner: cudarc::driver::CudaSlice<f32>,
        done: CudaEvent,
        a: cudarc::driver::CudaSlice<f32>,
        b: cudarc::driver::CudaSlice<f32>,
        weights: Vec<attention::Weight>,
    }
    pub fn open(index: usize) -> anyhow::Result<Box<dyn Backend>> {
        Ok(Box::new(open_cuda(index)?))
    }

    fn open_cuda(index: usize) -> anyhow::Result<Cuda> {
        // SAFETY: probe the system driver ABI before cudarc's infallible lazy loader.
        unsafe {
            cudarc::driver::sys::Lib::new(if cfg!(windows) {
                "nvcuda.dll"
            } else {
                "libcuda.so.1"
            })?;
        }
        let ctx = CudaContext::new(index)?;
        let module = Module::load(&ctx, include_str!("project.ptx"))?;
        let mut version = 0;
        // SAFETY: the initialized driver writes one integer into a live local.
        unsafe {
            sys::cuDriverGetVersion(&mut version).result()?;
        }
        let select_module = Module::load(&ctx, include_str!("select.ptx"))?;
        let stream = ctx.new_stream()?;
        Ok(Cuda {
            staging: mapped::Staging::new(&ctx, version >= 12000).ok(),
            driver: version.to_string(),
            name: format!("cuda:{index} {}", ctx.name()?),
            stream: stream.clone(),
            kernel: module.function(c"project")?,
            packed: module.function(c"packed_rows")?,
            select: select_module.function(c"select_row")?,
            attention: attention::Kernels::new(&ctx)?,
            kv: None,
            decoder: None,
            attention_stripes: Vec::new(),
            winner: stream.alloc_zeros(2)?,
            done: ctx.new_event(Some(sys::CUevent_flags::CU_EVENT_BLOCKING_SYNC))?,
            a: stream.alloc_zeros(mapped::WIDTH)?,
            b: stream.alloc_zeros(mapped::WIDTH)?,
            weights: Vec::new(),
        })
    }
    impl Backend for Cuda {
        fn configure_layer_chain(
            &mut self,
            config: infer_backend::ChainConfig<'_>,
            budget: usize,
        ) -> anyhow::Result<usize> {
            self.configure_chain(config, budget)
        }
        fn run_layer_chain(
            &mut self,
            input: infer_backend::ChainInput<'_>,
            output: infer_backend::ChainOutput<'_>,
            pos: usize,
            capacity: usize,
            caches: &mut [&mut Option<infer_backend::DeviceCache>],
        ) -> anyhow::Result<Option<u32>> {
            self.layer_chain(input, output, pos, capacity, caches)
        }
        fn chain_head(&mut self, input: &[f32], score: bool) -> anyhow::Result<Option<(u32, f32)>> {
            self.select_chain_head(input, score)
        }
        fn attention_matrix(&mut self, slots: &[usize]) -> anyhow::Result<Option<usize>> {
            anyhow::ensure!(
                slots.iter().all(|&slot| slot < self.weights.len()),
                "invalid attention slot"
            );
            Ok(match slots {
                [] => None,
                [slot] => Some(*slot),
                _ => {
                    let id = usize::MAX - self.attention_stripes.len();
                    self.attention_stripes.push(slots.into());
                    Some(id)
                }
            })
        }

        fn configure_attention_cache(
            &mut self,
            config: infer_backend::AttentionCacheConfig,
        ) -> anyhow::Result<()> {
            if config.layers > 0 {
                self.kv = Some(attention::Arena::new(&self.stream, config)?);
            }
            Ok(())
        }

        fn reserve_attention_cache(
            &mut self,
            capacity: usize,
        ) -> anyhow::Result<Option<Vec<infer_backend::DeviceCache>>> {
            self.kv
                .as_mut()
                .map(|kv| kv.reserve(&self.stream, capacity))
                .transpose()
        }

        fn page_stats(&self) -> infer_backend::PageStats {
            self.kv
                .as_ref()
                .map_or_else(Default::default, attention::Arena::stats)
        }

        fn attention_into(
            &mut self,
            op: infer_backend::Attention<'_>,
            cache: &mut Option<infer_backend::DeviceCache>,
            output: &mut [f32],
        ) -> anyhow::Result<bool> {
            self.run_attention(op, cache, output)
        }

        fn attention(
            &mut self,
            op: infer_backend::Attention<'_>,
            cache: &mut Option<infer_backend::DeviceCache>,
        ) -> anyhow::Result<Option<Vec<f32>>> {
            let mut output = vec![0.; op.input.len()];
            Ok(self
                .run_attention(op, cache, &mut output)?
                .then_some(output))
        }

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
            // Upload the raw bytes directly, including non-word-aligned Q8 rows.
            // Zero the device tail without constructing a second host matrix.
            let mut device = self.stream.alloc_zeros::<f32>(b.len().div_ceil(4))?;
            {
                // SAFETY: all byte patterns are valid for packed storage and
                // this exclusive view covers at most the allocated word count.
                let mut bytes = unsafe { device.transmute_mut::<u8>(b.len()) }
                    .ok_or_else(|| anyhow::anyhow!("invalid packed extent"))?;
                self.stream.memcpy_htod(b, &mut bytes)?;
            }
            self.weights.push((k, n, kind, gated, device));
            Ok(self.weights.len() - 1)
        }
        fn gated_down(&mut self, gate: usize, down: usize, x: &[f32]) -> anyhow::Result<Vec<f32>> {
            let width = self
                .weights
                .get(down)
                .ok_or_else(|| anyhow::anyhow!("bad down"))?
                .1;
            let mut output = vec![0.; width];
            self.gated_down_into(gate, down, x, &mut output)?;
            Ok(output)
        }
        fn gated_down_into(
            &mut self,
            gate: usize,
            down: usize,
            x: &[f32],
            output: &mut [f32],
        ) -> anyhow::Result<()> {
            let (k, n, _, gated, _) = self
                .weights
                .get(gate)
                .ok_or_else(|| anyhow::anyhow!("bad gate"))?;
            let (width, out, _, other, _) = self
                .weights
                .get(down)
                .ok_or_else(|| anyhow::anyhow!("bad down"))?;
            anyhow::ensure!(
                *gated
                    && !other
                    && k == out
                    && n == width
                    && *k == x.len()
                    && output.len() == *out
                    && x.iter().all(|v| v.is_finite()),
                "invalid CUDA FFN"
            );
            self.stream.context().bind_to_thread()?;
            if self.mapped_into(x, gate, Some(down), output)? {
                return Ok(());
            }
            let (k, n, kind, _, w) = &self.weights[gate];
            let (_, out, ty, _, b) = &self.weights[down];
            let upload = mark(&self.stream)?;
            let writing = upload.as_ref().map(|_| std::time::Instant::now());
            self.stream
                .memcpy_htod(x, &mut self.a.slice_mut(..x.len()))?;
            if let Some(t) = writing {
                profile::count(|s| s.upload_ns += t.elapsed().as_nanos() as u64);
            }
            let start = mark(&self.stream)?;
            Self::launch(
                &self.stream,
                &self.packed,
                &self.a,
                w,
                &mut self.b,
                [*n as u32, 1, *k as u32, *kind],
            )?;
            let middle = mark(&self.stream)?;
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
            let end = mark(&self.stream)?;
            let wait = profile::active().map(|_| std::time::Instant::now());
            self.read_result(&self.a.slice(..*out), output)?;
            if let Some(wait) = wait {
                let ns = wait.elapsed().as_nanos() as u64;
                let read = mark(&self.stream)?;
                elapsed(upload.as_ref(), start.as_ref(), "upload", x.len() * 4)?;
                elapsed(start.as_ref(), middle.as_ref(), "gate_up", *n)?;
                elapsed(middle.as_ref(), end.as_ref(), "down", *out)?;
                elapsed(end.as_ref(), read.as_ref(), "readback", *out * 4)?;
                profile::count(|s| {
                    s.write_bytes += (x.len() * 4) as u64;
                    s.readback_bytes += (*out * 4) as u64;
                    s.poll_ns += ns;
                });
            }
            Ok(())
        }
        fn matvec(&mut self, slot: usize, x: &[f32]) -> anyhow::Result<Vec<f32>> {
            let width = self
                .weights
                .get(slot)
                .ok_or_else(|| anyhow::anyhow!("bad CUDA handle"))?
                .1;
            let mut output = vec![0.; width];
            self.matvec_into(slot, x, &mut output)?;
            Ok(output)
        }
        fn matvec_into(
            &mut self,
            slot: usize,
            x: &[f32],
            output: &mut [f32],
        ) -> anyhow::Result<()> {
            let (k, n, _, _, _) = self
                .weights
                .get(slot)
                .ok_or_else(|| anyhow::anyhow!("bad CUDA handle"))?;
            anyhow::ensure!(
                x.len() == *k && output.len() == *n && x.iter().all(|v| v.is_finite()),
                "invalid input"
            );
            self.stream.context().bind_to_thread()?;
            if self.mapped_into(x, slot, None, output)? {
                return Ok(());
            }
            let (k, n, kind, gated, w) = &self.weights[slot];
            let upload = mark(&self.stream)?;
            let writing = upload.as_ref().map(|_| std::time::Instant::now());
            self.stream
                .memcpy_htod(x, &mut self.a.slice_mut(..x.len()))?;
            if let Some(t) = writing {
                profile::count(|s| s.upload_ns += t.elapsed().as_nanos() as u64);
            }
            let start = mark(&self.stream)?;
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
            let end = mark(&self.stream)?;
            let wait = profile::active().map(|_| std::time::Instant::now());
            self.read_result(&self.b.slice(..*n), output)?;
            if let Some(wait) = wait {
                let ns = wait.elapsed().as_nanos() as u64;
                let read = mark(&self.stream)?;
                elapsed(upload.as_ref(), start.as_ref(), "upload", x.len() * 4)?;
                elapsed(start.as_ref(), end.as_ref(), "projection", *n)?;
                elapsed(end.as_ref(), read.as_ref(), "readback", *n * 4)?;
                profile::count(|s| {
                    s.write_bytes += (x.len() * 4) as u64;
                    s.readback_bytes += (*n * 4) as u64;
                    s.poll_ns += ns;
                });
            }
            Ok(())
        }
        fn greedy_score(&mut self, slot: usize, x: &[f32]) -> anyhow::Result<Option<(usize, f32)>> {
            self.best_row(slot, x).map(Some)
        }

        fn greedy(&mut self, slot: usize, x: &[f32]) -> anyhow::Result<Option<usize>> {
            self.best_row(slot, x).map(|(row, _)| Some(row))
        }

        fn driver(&self) -> &str {
            &self.driver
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
        fn read_result(
            &self,
            source: &impl cudarc::driver::DevicePtr<f32>,
            output: &mut [f32],
        ) -> anyhow::Result<()> {
            let copied = (|| -> anyhow::Result<()> {
                self.stream.memcpy_dtoh(source, output)?;
                self.done.record(&self.stream)?;
                self.done.synchronize()?;
                Ok(())
            })();
            if copied.is_err() {
                let _ = self.stream.synchronize();
            }
            copied
        }
        fn dispatch(
            &mut self,
            x: &[f32],
            w: &[f32],
            [count, n, k, op]: [u32; 4],
        ) -> anyhow::Result<Vec<f32>> {
            self.stream.context().bind_to_thread()?;
            if let Some(values) = self.mapped_dispatch(x, w, [count, n, k, op])? {
                return Ok(values);
            }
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
            kernel: &Function,
            x: &cudarc::driver::CudaSlice<f32>,
            w: &cudarc::driver::CudaSlice<f32>,
            y: &mut cudarc::driver::CudaSlice<f32>,
            [count, n, k, op]: [u32; 4],
        ) -> anyhow::Result<()> {
            use cudarc::driver::{DevicePtr, DevicePtrMut};
            let (x, _x) = x.device_ptr(stream);
            let (w, _w) = w.device_ptr(stream);
            let (y, _y) = y.device_ptr_mut(stream);
            Self::mapped_launch(stream, kernel, x, w, y, [count, n, k, op])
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
