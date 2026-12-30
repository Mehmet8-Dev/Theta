// Stable mapped staging addresses and graph executions owned by one CUDA backend.
use super::*;
use cudarc::driver::{DevicePtr, DevicePtrMut, result};
use std::{ffi::c_void, ptr::NonNull};

pub(super) const WIDTH: usize = 65536;
const MAX_GRAPHS: usize = 512;

pub(super) struct Buffer {
    ctx: Arc<CudaContext>,
    host: NonNull<f32>,
    pub(super) device: sys::CUdeviceptr,
}

// SAFETY: both CPU access and GPU submissions are exclusive under the backend
// owner. The event completes before the next access or normal release.
unsafe impl Send for Buffer {}

impl Buffer {
    fn new(ctx: &Arc<CudaContext>) -> anyhow::Result<Self> {
        ctx.bind_to_thread()?;
        let mut host: *mut c_void = std::ptr::null_mut();
        // SAFETY: the driver owns the allocation and writes its address to host.
        unsafe {
            sys::cuMemHostAlloc(&mut host, WIDTH * 4, sys::CU_MEMHOSTALLOC_DEVICEMAP).result()?;
        }
        let mut buffer = Self {
            ctx: ctx.clone(),
            host: NonNull::new(host.cast()).expect("CUDA returned an empty allocation"),
            device: 0,
        };
        // SAFETY: the mapped allocation remains alive until Buffer::drop.
        unsafe { sys::cuMemHostGetDevicePointer_v2(&mut buffer.device, host, 0).result()? };
        Ok(buffer)
    }

    pub(super) fn write(&mut self, data: &[f32]) {
        assert!(data.len() <= WIDTH);
        // SAFETY: the bounds above fit the CUDA allocation. No flight is active.
        unsafe { std::ptr::copy_nonoverlapping(data.as_ptr(), self.host.as_ptr(), data.len()) };
    }

    pub(super) fn read_into(&self, output: &mut [f32]) {
        assert!(output.len() <= WIDTH);
        // SAFETY: this prefix was initialized by a completed GPU submission.
        unsafe {
            std::ptr::copy_nonoverlapping(self.host.as_ptr(), output.as_mut_ptr(), output.len())
        };
    }

    fn read_winner(&self) -> [f32; 2] {
        // SAFETY: the selection kernel finished writing exactly two floats.
        unsafe { self.host.as_ptr().cast::<[f32; 2]>().read() }
    }

    fn read(&self, len: usize) -> Vec<f32> {
        assert!(len <= WIDTH);
        // SAFETY: only called after the kernel initialized this range and completed.
        unsafe { std::slice::from_raw_parts(self.host.as_ptr(), len).to_vec() }
    }
}

impl Drop for Buffer {
    fn drop(&mut self) {
        if self.ctx.bind_to_thread().is_ok() {
            // SAFETY: this buffer owns the CUDA host allocation.
            unsafe {
                self.ctx
                    .record_err(sys::cuMemFreeHost(self.host.as_ptr().cast()).result())
            };
        }
    }
}

struct Graph {
    exec: sys::CUgraphExec,
    ctx: Arc<CudaContext>,
}

// SAFETY: Graph is only accessed by the exclusive backend owner.
unsafe impl Send for Graph {}

impl Graph {
    fn capture(
        stream: &CudaStream,
        encode: impl FnOnce() -> anyhow::Result<()>,
    ) -> anyhow::Result<Self> {
        stream.begin_capture(sys::CUstreamCaptureMode::CU_STREAM_CAPTURE_MODE_RELAXED)?;
        let command = encode();
        // End capture even when encoding is rejected, so the stream is reusable.
        // SAFETY: capture above started on this stream on the current thread.
        let graph = unsafe { result::stream::end_capture(stream.cu_stream()) }?;
        anyhow::ensure!(!graph.is_null(), "empty CUDA graph");
        // SAFETY: the graph is live and CUDA returns a separate executable.
        let mut exec = std::ptr::null_mut();
        let instantiated = command.and_then(|_| unsafe {
            sys::cuGraphInstantiateWithFlags(&mut exec, graph, 0).result()?;
            Ok(())
        });
        // SAFETY: both failure and success are done with the source graph.
        stream
            .context()
            .record_err(unsafe { result::graph::destroy(graph) });
        instantiated?;
        Ok(Self {
            exec,
            ctx: stream.context().clone(),
        })
    }

    fn launch(&self, stream: &CudaStream) -> anyhow::Result<()> {
        // SAFETY: the graph, mapped buffers and all referenced weights are live.
        unsafe { result::graph::launch(self.exec, stream.cu_stream())? };
        Ok(())
    }
}

impl Drop for Graph {
    fn drop(&mut self) {
        if self.ctx.bind_to_thread().is_ok() {
            // SAFETY: the executable is owned here and no flight is active.
            self.ctx
                .record_err(unsafe { result::graph::exec_destroy(self.exec) });
        }
    }
}

pub(super) struct Staging {
    graphs: std::collections::HashMap<(usize, Option<usize>), Option<Graph>>,
    pub(super) input: Buffer,
    extra: Buffer,
    pub(super) output: Buffer,
    allow_graphs: bool,
}

impl Staging {
    pub(super) fn new(ctx: &Arc<CudaContext>, allow_graphs: bool) -> anyhow::Result<Self> {
        Ok(Self {
            graphs: std::collections::HashMap::with_capacity(if allow_graphs {
                MAX_GRAPHS
            } else {
                0
            }),
            input: Buffer::new(ctx)?,
            extra: Buffer::new(ctx)?,
            output: Buffer::new(ctx)?,
            allow_graphs,
        })
    }
}

// Construct after the last mapping, so errors and unwinding drain once
// before any registration or borrowed storage can be released.
struct Flight<'a>(Option<&'a CudaStream>);
impl Flight<'_> {
    fn finish(mut self, event: &CudaEvent) -> anyhow::Result<()> {
        event.record(self.0.unwrap())?;
        event.synchronize()?;
        self.disarm();
        Ok(())
    }
}
impl Flight<'_> {
    fn disarm(&mut self) {
        self.0 = None;
    }
}
impl Drop for Flight<'_> {
    fn drop(&mut self) {
        if let Some(stream) = self.0 {
            let _ = stream.synchronize();
        }
    }
}

impl Cuda {
    pub(super) fn mapped_launch(
        stream: &CudaStream,
        kernel: &Function,
        x: sys::CUdeviceptr,
        w: sys::CUdeviceptr,
        y: sys::CUdeviceptr,
        [count, n, k, op]: [u32; 4],
    ) -> anyhow::Result<()> {
        let mut args = [
            parameter(&x),
            parameter(&w),
            parameter(&y),
            parameter(&count),
            parameter(&n),
            parameter(&k),
            parameter(&op),
        ];
        let start = profile::active().map(|_| std::time::Instant::now());
        // SAFETY: the private callers use the same validated extents as the
        // resident kernel. PTX takes three 64-bit addresses and four u32s.
        unsafe {
            kernel.launch(
                stream,
                LaunchConfig::for_num_elems(if op >= 6 {
                    count * 32
                } else {
                    infer_backend::threads(count, op)
                }),
                &mut args,
            )?;
        }
        if let Some(t) = start {
            profile::count(|s| {
                s.submits += 1;
                s.submit_ns += t.elapsed().as_nanos() as u64;
            });
        }
        Ok(())
    }

    pub(super) fn mapped_into(
        &mut self,
        x: &[f32],
        first: usize,
        second: Option<usize>,
        destination: &mut [f32],
    ) -> anyhow::Result<bool> {
        let s = &self.stream;
        let (_, n, kind, gated, w) = &self.weights[first];
        let size = second.map_or(*n, |i| self.weights[i].1);
        let Some(slots) = &mut self.staging else {
            return Ok(false);
        };
        if size > WIDTH || x.len() > WIDTH {
            return Ok(false);
        }
        anyhow::ensure!(destination.len() == size, "wrong CUDA mapped output size");
        slots.input.write(x);
        let (weights, _read) = w.device_ptr(s);
        let flight = Flight(Some(s));
        let start = mark(s)?;
        let args = [
            *n as u32,
            if *kind == 0 {
                *n as u32
            } else {
                u32::from(*gated)
            },
            x.len() as u32,
            *kind,
        ];
        let (scratch, _hold) = self.b.device_ptr_mut(s);
        let mut middle = None;
        let next = second.map(|down| self.weights[down].4.device_ptr(s));
        let input = slots.input.device;
        let output = slots.output.device;
        let encode = |middle: &mut Option<CudaEvent>| -> anyhow::Result<()> {
            let kernel = if *kind == 0 {
                &self.kernel
            } else {
                &self.packed
            };
            if let Some((next, _)) = &next {
                Self::mapped_launch(s, kernel, input, weights, scratch, args)?;
                *middle = mark(s)?;
                let ty = self.weights[second.unwrap()].2;
                Self::mapped_launch(
                    s,
                    if ty == 0 { &self.kernel } else { &self.packed },
                    scratch,
                    *next,
                    output,
                    [
                        size as u32,
                        if ty == 0 { size as u32 } else { 0 },
                        *n as u32,
                        ty,
                    ],
                )?;
            } else {
                Self::mapped_launch(s, kernel, input, weights, output, args)?;
            }
            Ok(())
        };
        if slots.allow_graphs && second.is_some() && start.is_none() {
            let key = (first, second);
            if slots.graphs.len() < MAX_GRAPHS {
                slots
                    .graphs
                    .entry(key)
                    .or_insert_with(|| Graph::capture(s, || encode(&mut None)).ok());
            }
            if let Some(Some(graph)) = slots.graphs.get(&key) {
                graph.launch(s)?;
            } else {
                encode(&mut middle)?;
            }
        } else {
            encode(&mut middle)?;
        }
        let end = mark(s)?;
        let wait = profile::active().map(|_| std::time::Instant::now());
        flight.finish(&self.done)?;
        slots.output.read_into(destination);
        if let Some(t) = wait {
            profile::count(|v| {
                v.mapped_in += std::mem::size_of_val(x) as u64;
                v.mapped_out += (size * 4) as u64;
                v.host_copy_bytes += (std::mem::size_of_val(x) + size * 4) as u64;
                v.poll_ns += t.elapsed().as_nanos() as u64;
            });
            if second.is_some() {
                elapsed(start.as_ref(), middle.as_ref(), "gate_up", *n)?;
                elapsed(middle.as_ref(), end.as_ref(), "down", size)?;
            } else {
                elapsed(start.as_ref(), end.as_ref(), "projection", size)?;
            }
        }
        Ok(true)
    }

    pub(super) fn best_row(&mut self, slot: usize, x: &[f32]) -> anyhow::Result<(usize, f32)> {
        let (k, n, kind, gated, weights) = self
            .weights
            .get(slot)
            .ok_or_else(|| anyhow::anyhow!("invalid vocabulary slot"))?;
        anyhow::ensure!(
            !gated && *k == x.len() && x.iter().all(|v| v.is_finite()),
            "invalid CUDA vocabulary input"
        );
        let s = &self.stream;
        s.context().bind_to_thread()?;
        if let Some(slots) = &mut self.staging {
            slots.input.write(x);
        } else {
            s.memcpy_htod(x, &mut self.a.slice_mut(..x.len()))?;
        }
        let start = mark(s)?;
        {
            let flight = Flight(Some(s));
            let (input, _input) = self.a.device_ptr(s);
            let (weights, _weights) = weights.device_ptr(s);
            let (logits, _logits) = self.b.device_ptr_mut(s);
            let (winner, _winner) = self.winner.device_ptr_mut(s);
            let input = self
                .staging
                .as_ref()
                .map_or(input, |slots| slots.input.device);
            let winner = self
                .staging
                .as_ref()
                .map_or(winner, |slots| slots.output.device);
            let count = *n as u32;
            Self::mapped_launch(
                s,
                if *kind == 0 {
                    &self.kernel
                } else {
                    &self.packed
                },
                input,
                weights,
                logits,
                [count, if *kind == 0 { count } else { 0 }, *k as u32, *kind],
            )?;
            let projected = mark(s)?;
            let mut args = [parameter(&logits), parameter(&winner), parameter(&count)];
            // SAFETY: one fixed-size block consumes exactly count initialized
            // floats and writes two floats to the resident result slot.
            unsafe {
                self.select.launch(
                    s,
                    LaunchConfig {
                        grid_dim: (1, 1, 1),
                        block_dim: (256, 1, 1),
                        shared_mem_bytes: 0,
                    },
                    &mut args,
                )?;
            }
            profile::count(|v| v.submits += 1);
            let selected = mark(s)?;
            let wait = profile::active().map(|_| std::time::Instant::now());
            if let Some(slots) = &self.staging {
                flight.finish(&self.done)?;
                let [row, value] = slots.output.read_winner();
                elapsed(start.as_ref(), projected.as_ref(), "logits", *n)?;
                elapsed(projected.as_ref(), selected.as_ref(), "argmax", *n)?;
                profile::count(|v| {
                    v.mapped_in += std::mem::size_of_val(x) as u64;
                    v.mapped_out += 8;
                    v.host_copy_bytes += std::mem::size_of_val(x) as u64 + 8;
                    if let Some(wait) = wait {
                        v.poll_ns += wait.elapsed().as_nanos() as u64;
                    }
                });
                return Self::candidate(row, value, *n);
            }
            drop(_winner);
            let mut result = [0.; 2];
            s.memcpy_dtoh(&self.winner, &mut result[..])?;
            flight.finish(&self.done)?;
            elapsed(start.as_ref(), projected.as_ref(), "logits", *n)?;
            elapsed(projected.as_ref(), selected.as_ref(), "argmax", *n)?;
            profile::count(|v| {
                v.write_bytes += std::mem::size_of_val(x) as u64;
                v.readback_bytes += 8;
                if let Some(wait) = wait {
                    v.poll_ns += wait.elapsed().as_nanos() as u64;
                }
            });
            Self::candidate(result[0], result[1], *n)
        }
    }

    fn candidate(row: f32, value: f32, width: usize) -> anyhow::Result<(usize, f32)> {
        anyhow::ensure!(
            row >= 0. && row < width as f32 && row.fract() == 0. && value.is_finite(),
            "invalid CUDA vocabulary score"
        );
        Ok((row as usize, value))
    }

    pub(super) fn mapped_dispatch(
        &mut self,
        x: &[f32],
        w: &[f32],
        args: [u32; 4],
    ) -> anyhow::Result<Option<Vec<f32>>> {
        let Some(slots) = &mut self.staging else {
            return Ok(None);
        };
        let size = args[0] as usize;
        if x.len() > WIDTH || w.len() > WIDTH || size > WIDTH {
            return Ok(None);
        }
        slots.input.write(x);
        slots.extra.write(w);
        let s = &self.stream;
        let flight = Flight(Some(s));
        Self::mapped_launch(
            s,
            &self.kernel,
            slots.input.device,
            slots.extra.device,
            slots.output.device,
            args,
        )?;
        flight.finish(&self.done)?;
        let values = slots.output.read(size);
        profile::count(|v| {
            v.mapped_in += ((x.len() + w.len()) * 4) as u64;
            v.mapped_out += (size * 4) as u64;
            v.host_copy_bytes += ((x.len() + w.len() + size) * 4) as u64;
        });
        Ok(Some(values))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use infer_backend::{Kernel, Op, Projection};
    #[test]
    #[ignore = "requires CUDA 12 with mapped host allocations"]
    fn captured_ffn_reuses_graph_with_new_values() -> anyhow::Result<()> {
        let mut device = open_cuda(0)?;
        let mut row = vec![0.0; 32];
        row[0] = 1.;
        let packed = infer_quant_fixture(&row);
        let gate = device.pin_quant(&packed, 32, 8, true)?;
        let down = device.pin_rows(&[1.; 32], 1)?;
        let mut x = row;
        let y = device.gated_down(gate, down, &x)?;
        assert!(y.iter().all(|v| *v > 0.72 && *v < 0.74));
        x[0] = 2.;
        let y = device.gated_down(gate, down, &x)?;
        assert!(y.iter().all(|v| *v > 3.5 && *v < 3.6));
        let staging = device.staging.as_ref().unwrap();
        if staging.allow_graphs {
            assert!(
                staging
                    .graphs
                    .get(&(gate, Some(down)))
                    .is_some_and(Option::is_some)
            );
        }
        Ok(())
    }

    fn infer_quant_fixture(row: &[f32]) -> Vec<u8> {
        let mut bytes = Vec::new();
        for _ in 0..2 {
            bytes.extend(0x3c00u16.to_le_bytes());
            bytes.extend(row.iter().map(|&value| value as u8));
        }
        bytes
    }
    #[test]
    #[ignore = "requires a CUDA device supporting mapped host pages"]
    fn mapped_inputs_and_results_keep_exact_values() -> anyhow::Result<()> {
        let mut device = open(0)?;
        let x = vec![1.0f32, 2., 3., 4.];
        let w = vec![2.0f32, 1., 0., -1., -3., 0., 1., 1.];
        let dense = device.pin_rows(&w, 4)?;
        let sample = profile::Sample::start();
        profile::scope(Some(&sample), || -> anyhow::Result<()> {
            assert_eq!(device.multiply(Projection::new(&x, &w, 4)?)?, [0., 4.]);
            assert_eq!(device.matvec(dense, &x)?, [0., 4.]);
            let aux = vec![4., -2., 0., 1.];
            assert_eq!(
                device.kernel(Kernel::new(Op::Add, &x, &aux)?)?.unwrap(),
                [5., 0., 3., 5.]
            );
            assert!(device.matvec(dense, &[1.; 3]).is_err());
            assert!(device.matvec(dense, &[f32::NAN; 4]).is_err());
            Ok(())
        })?;
        let stats = sample.snapshot();
        assert_eq!(stats.mapped_out, 32);
        assert_eq!(stats.mapped_in, 96);
        assert_eq!((stats.readback_bytes, stats.write_bytes), (0, 0));
        // An odd Q8 row has a two-byte tail and starts at an unaligned offset.
        let mut raw = [1u8; 35];
        raw[1..3].copy_from_slice(&0x3c00u16.to_le_bytes());
        let packed = device.pin_quant(&raw[1..], 32, 8, false)?;
        assert_eq!(device.matvec(packed, &[1.; 32])?, [32.]);
        Ok(())
    }
}
