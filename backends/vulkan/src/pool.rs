//! Each submission owns its mapping until the driver has completed it.
//! Dropping a receiver discards only that submission's host result.
use anyhow::{Context, Result, ensure};
use std::sync::{Arc, Mutex, mpsc};
use wgpu::{Buffer, BufferUsages as Usage, Device};

#[derive(Default)]
struct Storage {
    limit: u64,
    active: u64,
    idle_bytes: u64,
    idle: Vec<Buffer>,
}
#[derive(Clone, Default)]
pub(super) struct Pool(Arc<Mutex<Storage>>);
pub(super) struct Lease {
    pub buffer: Buffer,
    pool: Pool,
    reusable: bool,
}
impl Pool {
    pub fn new(limit: u64) -> Self {
        Self(Arc::new(Mutex::new(Storage {
            limit,
            ..Default::default()
        })))
    }
    pub fn trim(&self) {
        let mut s = self.0.lock().unwrap();
        s.idle.clear();
        s.idle_bytes = 0;
    }
    pub fn acquire(&self, device: &Device, bytes: u64, usage: Usage) -> Result<Lease> {
        let mut s = self.0.lock().unwrap();
        ensure!(bytes <= s.limit - s.active, "GPU pool budget exhausted");
        let cached = s
            .idle
            .iter()
            .position(|b| b.size() == bytes && b.usage() == usage);
        let buffer = if let Some(i) = cached {
            s.idle_bytes -= bytes;
            s.idle.swap_remove(i)
        } else {
            while s.idle_bytes > s.limit - s.active - bytes {
                s.idle_bytes -= s.idle.pop().unwrap().size();
            }
            device.push_error_scope(wgpu::ErrorFilter::OutOfMemory);
            device.push_error_scope(wgpu::ErrorFilter::Validation);
            let buffer = device.create_buffer(&wgpu::BufferDescriptor {
                label: Some("Theta pooled buffer"),
                size: bytes,
                usage,
                mapped_at_creation: false,
            });
            let validation = pollster::block_on(device.pop_error_scope());
            let memory = pollster::block_on(device.pop_error_scope());
            if let Some(error) = validation.or(memory) {
                return Err(error.into());
            }
            buffer
        };
        s.active += bytes;
        Ok(Lease {
            buffer,
            pool: self.clone(),
            reusable: true,
        })
    }
}
impl Drop for Lease {
    fn drop(&mut self) {
        let mut s = self.pool.0.lock().unwrap();
        s.active -= self.buffer.size();
        if self.reusable && s.idle.len() < 1024 {
            s.idle_bytes += self.buffer.size();
            s.idle.push(self.buffer.clone());
        }
    }
}

type Job = Box<dyn FnOnce(&Device) + Send>;
pub(super) struct Completion {
    sender: Option<mpsc::SyncSender<Job>>,
    worker: Option<std::thread::JoinHandle<()>>,
    read: Pool,
}
fn finite_row(bytes: &[u8]) -> Result<&[f32]> {
    let row = bytemuck::cast_slice::<_, f32>(bytes);
    ensure!(
        row.iter().all(|v| v.is_finite()),
        "nonfinite GPU projection"
    );
    Ok(row)
}

impl Completion {
    pub fn new(device: Device) -> Result<Self> {
        let (tx, rx) = mpsc::sync_channel::<Job>(4);
        let worker = std::thread::Builder::new()
            .name("theta-gpu-poll".into())
            .spawn(move || {
                for job in rx {
                    job(&device);
                }
            })?;
        Ok(Self {
            sender: Some(tx),
            worker: Some(worker),
            read: Pool::new(4 * 65536 * 4),
        })
    }
    pub fn trim(&self) {
        self.read.trim();
    }
    pub fn submit(
        &self,
        gpu: &super::Vulkan,
        encoder: wgpu::CommandEncoder,
        output: &Buffer,
        size: u64,
        kv: Vec<Arc<super::pages::Table>>,
    ) -> Result<infer_backend::Pending> {
        if let Some(reduction) = &gpu.reduction {
            let width = reduction.width;
            let owner = reduction.owner.clone();
            let ready = self.read_lease(gpu, encoder, output, size, kv, |bytes| {
                Ok(finite_row(bytes)?.to_vec())
            })?;
            return Ok(infer_backend::Pending::Tensor(Box::pin(async move {
                let (values, lease) = ready.await?;
                let rows = super::reduction::rows(owner, lease, width, values.len())?;
                Ok((values, rows))
            })));
        }
        let ready = self.read_into(gpu, encoder, output, size, kv, |data| data.to_vec())?;
        Ok(infer_backend::Pending::Async(Box::pin(ready)))
    }

    pub fn map_activation(
        &self,
        gpu: &super::Vulkan,
        mut encoder: wgpu::CommandEncoder,
        mut slot: super::ring::Slot,
        kv: Vec<Arc<super::pages::Table>>,
    ) -> Result<infer_backend::DecoderOutput> {
        slot.host_barrier(&mut encoder);
        let index = gpu.queue.submit([encoder.finish()]);
        let mapping = if slot.external() {
            None
        } else {
            let (tx, rx) = mpsc::sync_channel(1);
            slot.buffer
                .slice(..slot.bytes)
                .map_async(wgpu::MapMode::Read, move |r| {
                    let _ = tx.send(r);
                });
            Some(rx)
        };
        let (done, ready) = tokio::sync::oneshot::channel();
        let job: Job = Box::new(move |device| {
            device.poll(wgpu::Maintain::WaitForSubmissionIndex(index));
            drop(kv);
            let result = (|| -> Result<infer_backend::DecoderResult> {
                if let Some(rx) = mapping {
                    rx.recv()??;
                    slot.mark_readable();
                }
                Ok(infer_backend::DecoderResult::Mapped(Box::new(slot)))
            })();
            let _ = done.send(result);
        });
        self.sender
            .as_ref()
            .unwrap()
            .send(job)
            .map_err(|_| anyhow::anyhow!("GPU poll worker stopped"))?;
        Ok(Box::pin(
            async move { ready.await.context("GPU mapping lost")? },
        ))
    }

    pub fn read_into<T: Send + 'static, F: FnOnce(&[f32]) -> T + Send + 'static>(
        &self,
        gpu: &super::Vulkan,
        encoder: wgpu::CommandEncoder,
        output: &Buffer,
        size: u64,
        kv: Vec<Arc<super::pages::Table>>,
        consume: F,
    ) -> Result<impl std::future::Future<Output = Result<T>> + Send + use<T, F>> {
        let ready = self.read_lease(gpu, encoder, output, size, kv, move |bytes| {
            Ok(consume(finite_row(bytes)?))
        })?;
        Ok(async move { Ok(ready.await?.0) })
    }

    // Packed words can look like NaNs when interpreted as FP32. Validate
    // them according to the format tag before publishing the result.
    pub(super) fn read_lease<T: Send + 'static, F: FnOnce(&[u8]) -> Result<T> + Send + 'static>(
        &self,
        gpu: &super::Vulkan,
        mut encoder: wgpu::CommandEncoder,
        output: &Buffer,
        size: u64,
        kv: Vec<Arc<super::pages::Table>>,
        consume: F,
    ) -> Result<impl std::future::Future<Output = Result<(T, Lease)>> + Send + use<T, F>> {
        ensure!(size <= 65536 * 4, "oversized readback");
        // Same queue for all writes, kernels and copies. Only the mapped
        // destinations need distinct storage between consecutive submissions.
        let mut usage = Usage::MAP_READ | Usage::COPY_DST;
        if gpu.reduction.is_some() {
            usage |= Usage::STORAGE;
        }
        let mut lease = self.read.acquire(&gpu.device, 65536 * 4, usage)?;
        lease.reusable = false;
        encoder.copy_buffer_to_buffer(output, 0, &lease.buffer, 0, size);
        let index = gpu.queue.submit([encoder.finish()]);
        let (tx, rx) = mpsc::sync_channel(1);
        lease
            .buffer
            .slice(..size)
            .map_async(wgpu::MapMode::Read, move |r| {
                let _ = tx.send(r);
            });
        let (done, ready) = tokio::sync::oneshot::channel();
        let job: Job = Box::new(move |device| {
            device.poll(wgpu::Maintain::WaitForSubmissionIndex(index));
            let result = (|| -> Result<(T, Lease)> {
                rx.recv()??;
                let value = {
                    let view = lease.buffer.slice(..size).get_mapped_range();
                    consume(&view)?
                };
                lease.buffer.unmap();
                lease.reusable = true;
                Ok((value, lease))
            })();
            drop(kv);
            let _ = done.send(result);
        });
        self.sender
            .as_ref()
            .unwrap()
            .send(job)
            .map_err(|_| anyhow::anyhow!("GPU poll worker stopped"))?;
        Ok(async move { ready.await.context("GPU completion lost")? })
    }
}
impl Drop for Completion {
    fn drop(&mut self) {
        self.sender.take();
        if let Some(worker) = self.worker.take() {
            let _ = worker.join();
        }
    }
}
