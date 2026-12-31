//! A slot is exclusively owned from the first host write through GPU completion
//! and the last network read. No mapped view can outlive the lease.
use super::{Usage, Vulkan};
use anyhow::{Context, Result, ensure};
use std::sync::{Arc, Mutex, mpsc};
use wgpu::Buffer;

pub(super) const SLOTS: usize = 4;

#[derive(Default)]
struct State {
    busy: [bool; SLOTS],
    next: usize,
    released: Arc<tokio::sync::Notify>,
}

pub(super) struct Ring {
    pub buffers: Vec<Buffer>,
    #[cfg(all(target_os = "macos", target_arch = "aarch64"))]
    metal_regions: Vec<Arc<infer_transport::SharedRegion>>,
    #[cfg(target_os = "android")]
    allocations: Vec<Arc<super::android::Allocation>>,
    state: Arc<Mutex<State>>,
}

pub(super) struct Slot {
    pub index: usize,
    pub buffer: Buffer,
    pub bytes: u64,
    state: Arc<Mutex<State>>,
    mapped: bool,
    #[cfg(all(target_os = "macos", target_arch = "aarch64"))]
    metal_region: Option<Arc<infer_transport::SharedRegion>>,
    pooled: Option<super::pool::Lease>,
    #[cfg(target_os = "android")]
    allocation: Option<Arc<super::android::Allocation>>,
}

impl Ring {
    pub fn new(device: &wgpu::Device, bytes: u64, shared: bool) -> Self {
        #[cfg(target_os = "android")]
        if shared {
            let imported = (0..SLOTS)
                .map(|_| super::android::import(device, bytes))
                .collect::<Result<Vec<_>>>();
            match imported {
                Ok(pairs) => {
                    let (buffers, allocations) = pairs.into_iter().unzip();
                    return Self {
                        buffers,
                        allocations,
                        state: Default::default(),
                    };
                }
                Err(e) => eprintln!("Theta AHB fallback: {e}"),
            }
        }
        let mut usage = Usage::STORAGE | Usage::COPY_SRC | Usage::COPY_DST;
        if shared {
            usage |= Usage::MAP_READ | Usage::MAP_WRITE;
        }
        let buffers = (0..if shared { SLOTS } else { 1 })
            .map(|_| {
                device.create_buffer(&wgpu::BufferDescriptor {
                    label: Some("Theta decoder activation slot"),
                    size: bytes,
                    usage,
                    mapped_at_creation: false,
                })
            })
            .collect();
        Self {
            buffers,
            #[cfg(all(target_os = "macos", target_arch = "aarch64"))]
            metal_regions: Vec::new(),
            #[cfg(target_os = "android")]
            allocations: Vec::new(),
            state: Default::default(),
        }
    }

    pub fn metal_shared(device: &wgpu::Device, bytes: u64) -> Result<Self> {
        #[cfg(all(target_os = "macos", target_arch = "aarch64"))]
        {
            let pairs = (0..SLOTS)
                .map(|_| super::metal_memory::import(device, bytes))
                .collect::<Result<Vec<_>>>()?;
            let (buffers, metal_regions) = pairs.into_iter().unzip();
            Ok(Self {
                buffers,
                metal_regions,
                state: Default::default(),
            })
        }
        #[cfg(not(all(target_os = "macos", target_arch = "aarch64")))]
        {
            let _ = (device, bytes);
            anyhow::bail!("Metal shared slots are unavailable on this platform")
        }
    }

    pub fn wait_for_space(
        &self,
    ) -> Option<std::pin::Pin<Box<dyn std::future::Future<Output = ()> + Send>>> {
        let state = self.state.lock().unwrap();
        state.busy[..self.buffers.len()]
            .iter()
            .all(|&b| b)
            .then(|| Box::pin(state.released.clone().notified_owned()) as _)
    }

    pub fn reserve(&self, bytes: u64) -> Result<Slot> {
        let mut state = self.state.lock().unwrap();
        let index = (0..self.buffers.len())
            .map(|i| (state.next + i) % self.buffers.len())
            .find(|&i| !state.busy[i])
            .context("activation ring is full")?;
        let buffer = self.buffers[index].clone();
        ensure!(
            bytes > 0 && bytes <= buffer.size(),
            "invalid activation extent"
        );
        state.busy[index] = true;
        state.next = (index + 1) % self.buffers.len();
        Ok(Slot {
            index,
            buffer,
            bytes,
            state: self.state.clone(),
            mapped: false,
            #[cfg(all(target_os = "macos", target_arch = "aarch64"))]
            metal_region: self.metal_regions.get(index).cloned(),
            pooled: None,
            #[cfg(target_os = "android")]
            allocation: self.allocations.get(index).cloned(),
        })
    }

    pub fn owns(&self, slot: &Slot) -> bool {
        Arc::ptr_eq(&self.state, &slot.state)
    }
}

impl Slot {
    pub fn pooled(lease: super::pool::Lease, bytes: u64) -> Self {
        Self {
            index: 0,
            buffer: lease.buffer.clone(),
            bytes,
            state: Default::default(),
            mapped: false,
            #[cfg(all(target_os = "macos", target_arch = "aarch64"))]
            metal_region: None,
            pooled: Some(lease),
            #[cfg(target_os = "android")]
            allocation: None,
        }
    }

    pub fn external(&self) -> bool {
        #[cfg(target_os = "android")]
        return self.allocation.is_some();
        #[cfg(all(target_os = "macos", target_arch = "aarch64"))]
        return self.metal_region.is_some();
        #[cfg(not(any(
            target_os = "android",
            all(target_os = "macos", target_arch = "aarch64")
        )))]
        false
    }

    #[cfg(any(
        target_os = "android",
        all(target_os = "macos", target_arch = "aarch64")
    ))]
    fn host_pointer(&self) -> *mut f32 {
        #[cfg(target_os = "android")]
        // SAFETY: the ring lease retains and bounds the hardware allocation.
        return unsafe { self.allocation.as_ref().unwrap().ptr(self.bytes) };
        #[cfg(all(target_os = "macos", target_arch = "aarch64"))]
        return self.metal_region.as_ref().unwrap().address().cast();
    }

    #[cfg(any(
        target_os = "android",
        all(target_os = "macos", target_arch = "aarch64")
    ))]
    fn host_data(&self) -> &[f32] {
        // SAFETY: only available through a completed read lease. The
        // allocation stays alive and the ring forbids competing writers.
        unsafe { std::slice::from_raw_parts(self.host_pointer(), self.bytes as usize / 4) }
    }

    pub fn host_barrier(&self, _encoder: &mut wgpu::CommandEncoder) {
        #[cfg(target_os = "android")]
        if let Some(a) = &self.allocation {
            a.host_barrier(_encoder);
        }
    }
    pub fn unmap(&mut self) {
        if self.mapped {
            self.buffer.unmap();
            self.mapped = false;
        }
    }

    pub fn map_write(&mut self, gpu: &Vulkan) -> Result<()> {
        if self.external() {
            return Ok(());
        }
        let (tx, rx) = mpsc::sync_channel(1);
        self.buffer
            .slice(..self.bytes)
            .map_async(wgpu::MapMode::Write, move |r| {
                let _ = tx.send(r);
            });
        // Only free slots are reserved, so no in-flight submission owns this buffer.
        self.mapped = true; // Drop also cancels a pending map on timeout.
        gpu.device.poll(wgpu::Maintain::Poll);
        rx.recv_timeout(std::time::Duration::from_secs(5))??;
        Ok(())
    }

    pub(super) fn is_mapped(&self) -> bool {
        self.mapped
    }

    pub fn mark_readable(&mut self) {
        self.mapped = true;
    }
}

impl Drop for Slot {
    fn drop(&mut self) {
        self.unmap();
        if self.pooled.is_some() {
            return;
        }
        let mut state = self.state.lock().unwrap();
        state.busy[self.index] = false;
        state.released.notify_one();
    }
}

struct WriteView<'a>(wgpu::BufferViewMut<'a>);
impl AsMut<[f32]> for WriteView<'_> {
    fn as_mut(&mut self) -> &mut [f32] {
        bytemuck::cast_slice_mut(self.0.as_mut())
    }
}
struct ReadView<'a>(wgpu::BufferView<'a>);
impl AsRef<[f32]> for ReadView<'_> {
    fn as_ref(&self) -> &[f32] {
        bytemuck::cast_slice(&self.0)
    }
}
impl infer_backend::DecoderInput for Slot {
    fn hardware_buffer(&self) -> bool {
        #[cfg(target_os = "android")]
        return self.external();
        #[cfg(not(target_os = "android"))]
        false
    }
    fn index(&self) -> usize {
        self.index
    }
    #[cfg(all(target_os = "macos", target_arch = "aarch64"))]
    fn metal_allocation(&self) -> Option<u64> {
        self.metal_region.as_ref().map(|region| region.id())
    }
    fn write(&mut self) -> Box<dyn AsMut<[f32]> + '_> {
        #[cfg(any(
            target_os = "android",
            all(target_os = "macos", target_arch = "aarch64")
        ))]
        if self.external() {
            // SAFETY: the exclusive write lease precedes command submission.
            return Box::new(unsafe {
                std::slice::from_raw_parts_mut(self.host_pointer(), self.bytes as usize / 4)
            });
        }
        Box::new(WriteView(
            self.buffer.slice(..self.bytes).get_mapped_range_mut(),
        ))
    }
}

#[cfg(any(
    target_os = "android",
    all(target_os = "macos", target_arch = "aarch64")
))]
struct HardwareBytes(Box<Slot>);
#[cfg(any(
    target_os = "android",
    all(target_os = "macos", target_arch = "aarch64")
))]
impl AsRef<[u8]> for HardwareBytes {
    fn as_ref(&self) -> &[u8] {
        bytemuck::cast_slice(self.0.host_data())
    }
}

// The view drops before its stable Arc allocation. No mutable access escapes.
struct Frozen {
    view: wgpu::BufferView<'static>,
    _slot: Arc<Slot>,
}
impl AsRef<[u8]> for Frozen {
    fn as_ref(&self) -> &[u8] {
        self.view.as_ref()
    }
}

impl infer_backend::DecoderRead for Slot {
    #[cfg(all(target_os = "macos", target_arch = "aarch64"))]
    fn metal_allocation(&self) -> Option<u64> {
        infer_backend::DecoderInput::metal_allocation(self)
    }

    fn into_bytes(self: Box<Self>) -> infer_backend::Bytes {
        #[cfg(any(
            target_os = "android",
            all(target_os = "macos", target_arch = "aarch64")
        ))]
        if self.external() {
            return infer_backend::Bytes::from_owner(HardwareBytes(self));
        }
        let slot: Arc<Slot> = self.into();
        let view = slot.buffer.slice(..slot.bytes).get_mapped_range();
        // SAFETY: Frozen owns the stable allocation borrowed by view, and
        // field drop order ends this borrow before Slot::drop unmaps it.
        let view =
            unsafe { std::mem::transmute::<wgpu::BufferView<'_>, wgpu::BufferView<'static>>(view) };
        infer_backend::Bytes::from_owner(Frozen { view, _slot: slot })
    }
    fn read(&self) -> Box<dyn AsRef<[f32]> + '_> {
        #[cfg(any(
            target_os = "android",
            all(target_os = "macos", target_arch = "aarch64")
        ))]
        if self.external() {
            return Box::new(self.host_data());
        }
        Box::new(ReadView(self.buffer.slice(..self.bytes).get_mapped_range()))
    }
}
