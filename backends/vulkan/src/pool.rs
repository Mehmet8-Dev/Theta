//! Each submission owns its mapping until the driver has completed it.
//! Dropping a receiver discards only that submission's host result.
use anyhow::{Context, Result, ensure};
use infer_backend::profile;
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
                let row = finite_row(bytes)?;
                profile::count(|v| v.host_copy_bytes += bytes.len() as u64);
                Ok(profile::timed("host_copy", bytes.len(), || row.to_vec()))
            })?;
            return Ok(infer_backend::Pending::Tensor(Box::pin(async move {
                let (values, lease) = ready.await?;
                let rows = super::reduction::rows(owner, lease, width, values.len())?;
                Ok((infer_backend::ProjectionValues::Host(values), rows))
            })));
        }
        let ready = self.read_into(gpu, encoder, output, size, kv, |data| {
            profile::count(|v| v.host_copy_bytes += std::mem::size_of_val(data) as u64);
            profile::timed("host_copy", std::mem::size_of_val(data), || data.to_vec())
        })?;
        Ok(infer_backend::Pending::Async(Box::pin(ready)))
    }

    pub fn output_slot(&self, gpu: &super::Vulkan, size: u64) -> Result<super::ring::Slot> {
        ensure!(size > 0 && size <= 65536 * 4, "invalid primary output size");
        let lease = self
            .read
            .acquire(&gpu.device, size, Usage::STORAGE | Usage::MAP_READ)?;
        Ok(super::ring::Slot::pooled(lease, size))
    }

    pub fn map_activation(
        &self,
        gpu: &super::Vulkan,
        encoder: wgpu::CommandEncoder,
        slot: super::ring::Slot,
        kv: Vec<Arc<super::pages::Table>>,
    ) -> Result<infer_backend::DecoderOutput> {
        let ready = self.map_owned(gpu, encoder, slot, kv)?;
        Ok(Box::pin(async move {
            Ok(infer_backend::DecoderResult::Mapped(ready.await?.0))
        }))
    }
    pub fn map_owned<T: Send + 'static>(
        &self,
        gpu: &super::Vulkan,
        encoder: wgpu::CommandEncoder,
        slot: super::ring::Slot,
        owner: T,
    ) -> Result<
        impl Future<Output = Result<(Box<dyn infer_backend::DecoderRead>, T)>> + Send + use<T>,
    > {
        let ready = self.complete_slot(gpu, encoder, slot, owner, true)?;
        Ok(async move {
            let (slot, owner) = ready.await?;
            Ok((Box::new(slot) as Box<dyn infer_backend::DecoderRead>, owner))
        })
    }

    pub(super) fn complete_slot<T: Send + 'static>(
        &self,
        gpu: &super::Vulkan,
        mut encoder: wgpu::CommandEncoder,
        mut slot: super::ring::Slot,
        owner: T,
        host_read: bool,
    ) -> Result<impl Future<Output = Result<(super::ring::Slot, T)>> + Send + use<T>> {
        if host_read {
            slot.host_barrier(&mut encoder);
            profile::count(|v| {
                v.mapped_out += slot.bytes;
                v.external = slot.external()
            });
        }
        let sample = profile::active();
        let (index, read) = gpu.issue(encoder);
        let (tx, rx) = mpsc::sync_channel(1);
        let mapped = host_read && !slot.external();
        if mapped {
            slot.buffer
                .slice(..slot.bytes)
                .map_async(wgpu::MapMode::Read, move |result| {
                    let _ = tx.send(result);
                });
        } else {
            gpu.queue.on_submitted_work_done(move || {
                let _ = tx.send(Ok(()));
            });
        }
        let (done, ready) = tokio::sync::oneshot::channel();
        let job: Job = Box::new(move |device| {
            let poll = sample.as_ref().map(|_| std::time::Instant::now());
            let signaled = rx.try_recv();
            if matches!(signaled, Err(mpsc::TryRecvError::Empty)) {
                device.poll(wgpu::Maintain::WaitForSubmissionIndex(index));
            }
            if let (Some(s), Some(t)) = (&sample, poll) {
                s.update(|v| v.poll_ns = t.elapsed().as_nanos() as u64);
            }
            super::profile::collect(read);
            let map = sample.as_ref().map(|_| std::time::Instant::now());

            let result = (|| -> Result<(super::ring::Slot, T)> {
                match signaled {
                    Err(mpsc::TryRecvError::Empty) => rx.recv()??,
                    result => result??,
                }
                if mapped {
                    slot.mark_readable();
                }
                Ok((slot, owner))
            })();
            if let (Some(s), Some(t)) = (&sample, map) {
                s.update(|v| {
                    v.map_ns = t.elapsed().as_nanos() as u64;
                    v.completed_ns = s.elapsed();
                });
            }
            let _ = done.send(result);
        });
        self.sender
            .as_ref()
            .unwrap()
            .send(job)
            .map_err(|_| anyhow::anyhow!("GPU poll worker stopped"))?;
        Ok(async move { ready.await.context("GPU completion lost")? })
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
            let row = finite_row(bytes)?;
            Ok(consume(row))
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
        gpu.copy(&mut encoder, output, &lease.buffer, 0, size);
        profile::count(|v| v.readback_bytes += size);
        let sample = profile::active();
        let (index, read) = gpu.issue(encoder);
        let (tx, rx) = mpsc::sync_channel(1);
        lease
            .buffer
            .slice(..size)
            .map_async(wgpu::MapMode::Read, move |r| {
                let _ = tx.send(r);
            });
        let (done, ready) = tokio::sync::oneshot::channel();
        let job: Job = Box::new(move |device| {
            let poll = sample.as_ref().map(|_| std::time::Instant::now());
            let signaled = rx.try_recv();
            if matches!(signaled, Err(mpsc::TryRecvError::Empty)) {
                device.poll(wgpu::Maintain::WaitForSubmissionIndex(index));
            }
            if let (Some(s), Some(t)) = (&sample, poll) {
                s.update(|v| v.poll_ns = t.elapsed().as_nanos() as u64);
            }
            super::profile::collect(read);
            let map = sample.as_ref().map(|_| std::time::Instant::now());
            let result = (|| -> Result<(T, Lease)> {
                match signaled {
                    Err(mpsc::TryRecvError::Empty) => rx.recv()??,
                    result => result??,
                }
                let value = {
                    let view = lease.buffer.slice(..size).get_mapped_range();
                    profile::callback(sample.as_ref(), || consume(&view))?
                };
                lease.buffer.unmap();
                lease.reusable = true;
                Ok((value, lease))
            })();
            drop(kv);
            if let (Some(s), Some(t)) = (&sample, map) {
                s.update(|v| {
                    v.map_ns = t.elapsed().as_nanos() as u64;
                    v.completed_ns = s.elapsed();
                });
            }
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
