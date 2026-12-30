use anyhow::{Context, Result};
use foreign_types::ForeignType;
use infer_transport::SharedRegion;
use std::{ffi::c_void, sync::Arc};
use wgpu::{Buffer, BufferUsages as Usage, Device, hal::api::Metal};

#[allow(unexpected_cfgs)] // objc 0.2 selector macro references cargo-clippy.
pub(super) fn import(device: &Device, bytes: u64) -> Result<(Buffer, Arc<SharedRegion>)> {
    // SAFETY: sysconf has no pointer arguments.
    let page = unsafe { libc::sysconf(libc::_SC_PAGESIZE) };
    let page = usize::try_from(page).context("could not read Metal memory page size")?;
    let region = SharedRegion::allocate(usize::try_from(bytes)?, page)?;
    let retained = region.clone();
    let release = block::ConcreteBlock::new(move |_: *const c_void, _: usize| {
        // Capture the region for the entire lifetime of the native buffer.
        let _ = retained.address();
    })
    .copy();
    // SAFETY: wrap initialized, page-aligned storage on this exact Metal
    // device. The copied release block keeps the allocation alive until
    // the native buffer and its in-flight command references are released.
    let buffer = unsafe {
        device.as_hal::<Metal, _, _>(|hal| -> Result<_> {
            let hal = hal.context("not a Metal device")?;
            let raw = hal.raw_device().lock();
            use objc::{msg_send, sel, sel_impl};
            let pointer: *mut metal::MTLBuffer = msg_send![
                &**raw, newBufferWithBytesNoCopy:region.address().cast::<c_void>()
                length:region.bytes()
                options:metal::MTLResourceOptions::StorageModeShared
                deallocator:&*release
            ];
            anyhow::ensure!(!pointer.is_null(), "Metal refused the shareable allocation");
            let native = metal::Buffer::from_ptr(pointer);
            Ok(wgpu::hal::metal::Device::buffer_from_raw(native, bytes))
        })
    }?;
    let descriptor = wgpu::BufferDescriptor {
        label: Some("Theta Metal Thunderbolt shared buffer"),
        size: bytes,
        usage: Usage::STORAGE | Usage::COPY_SRC | Usage::COPY_DST,
        mapped_at_creation: false,
    };
    // SAFETY: the initialized native buffer was created from this device,
    // and is at least as large as the declared logical extent.
    let buffer = unsafe { device.create_buffer_from_hal::<Metal>(buffer, &descriptor) };
    Ok((buffer, region))
}
