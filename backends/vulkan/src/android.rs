//! Android BLOB imports for the decoder ring. Only Vulkan accesses the AHB:
//! the host uses coherent vkMapMemory, never a concurrent gralloc lock.
use anyhow::{Context, Result, ensure};
use ash::{android::external_memory_android_hardware_buffer as ahb, vk};
use ndk_sys::{
    AHardwareBuffer, AHardwareBuffer_Desc, AHardwareBuffer_Format as Format,
    AHardwareBuffer_UsageFlags as Flags,
};
use std::{ptr, sync::Arc};
use wgpu::hal::{api::Vulkan, vulkan};

const HANDLE: vk::ExternalMemoryHandleTypeFlags =
    vk::ExternalMemoryHandleTypeFlags::ANDROID_HARDWARE_BUFFER_ANDROID;

pub fn open(
    adapter: &wgpu::Adapter,
    desc: &wgpu::DeviceDescriptor<'_>,
) -> Result<(wgpu::Device, wgpu::Queue)> {
    // SAFETY: use the selected adapter's own instance, required extensions,
    // features and queue. Ownership of the device passes to wgpu-hal.
    unsafe {
        let opened = adapter.as_hal::<Vulkan, _, _>(|hal| -> Result<_> {
            let a = hal.context("not Vulkan")?;
            let instance = a.shared_instance().raw_instance();
            let physical = a.raw_physical_device();
            ensure!(
                instance
                    .get_physical_device_properties(physical)
                    .api_version
                    >= vk::API_VERSION_1_1,
                "requires Vulkan 1.1"
            );
            let supported = instance.enumerate_device_extension_properties(physical)?;
            let mut extensions = a.required_device_extensions(desc.required_features);
            for name in [ahb::NAME, ash::ext::queue_family_foreign::NAME] {
                ensure!(
                    supported
                        .iter()
                        .any(|e| e.extension_name_as_c_str() == Ok(name)),
                    "missing Android Vulkan extension"
                );
                if !extensions.contains(&name) {
                    extensions.push(name);
                }
            }
            let family = instance
                .get_physical_device_queue_family_properties(physical)
                .iter()
                .position(|q| {
                    q.queue_flags
                        .contains(vk::QueueFlags::GRAPHICS | vk::QueueFlags::COMPUTE)
                })
                .context("missing compute queue")? as u32;
            let mut features = a.physical_device_features(&extensions, desc.required_features);
            let names: Vec<_> = extensions.iter().map(|s| s.as_ptr()).collect();
            let queues = [vk::DeviceQueueCreateInfo::default()
                .queue_family_index(family)
                .queue_priorities(&[1.])];
            let info = features.add_to_device_create(
                vk::DeviceCreateInfo::default()
                    .enabled_extension_names(&names)
                    .queue_create_infos(&queues),
            );
            let raw = instance.create_device(physical, &info, None)?;
            Ok(a.device_from_raw(
                raw,
                None,
                &extensions,
                desc.required_features,
                &desc.memory_hints,
                family,
                0,
            )?)
        })?;
        Ok(adapter.create_device_from_hal::<Vulkan>(opened, desc, None)?)
    }
}

// Keep the Vulkan device alive even after the stage shuts down: Quinn can
// still retain an acknowledged-later slice of this allocation.
pub(super) struct Allocation {
    _device: wgpu::Device,
    raw: ash::Device,
    memory: vk::DeviceMemory,
    address: *mut u8,
    size: usize,
}
// SAFETY: slot exclusivity gates every host write. Read leases only escape
// after a queue fence and are immutable until their last reference drops.
unsafe impl Send for Allocation {}
unsafe impl Sync for Allocation {}
impl Drop for Allocation {
    fn drop(&mut self) {
        // SAFETY: each active GPU submission and host lease retains the allocation.
        unsafe {
            if !self.address.is_null() {
                self.raw.unmap_memory(self.memory);
            }
            self.raw.free_memory(self.memory, None);
        }
    }
}

impl Allocation {
    pub unsafe fn ptr(&self, bytes: u64) -> *mut f32 {
        assert!(bytes as usize <= self.size && bytes % 4 == 0);
        self.address.cast()
    }
    pub fn host_barrier(&self, encoder: &mut wgpu::CommandEncoder) {
        // SAFETY: insert a visibility dependency at the end of this device's
        // compute commands. No resource layout or ownership is changed.
        unsafe {
            encoder.as_hal_mut::<Vulkan, _, _>(|hal| {
                let barrier = vk::MemoryBarrier::default()
                    .src_access_mask(vk::AccessFlags::SHADER_WRITE)
                    .dst_access_mask(vk::AccessFlags::HOST_READ);
                self.raw.cmd_pipeline_barrier(
                    hal.unwrap().raw_handle(),
                    vk::PipelineStageFlags::COMPUTE_SHADER,
                    vk::PipelineStageFlags::HOST,
                    vk::DependencyFlags::empty(),
                    &[barrier],
                    &[],
                    &[],
                );
            });
        }
    }
}

struct Unbound(ash::Device, vk::Buffer);
impl Drop for Unbound {
    fn drop(&mut self) {
        // SAFETY: the raw buffer has not been handed to wgpu.
        unsafe { self.0.destroy_buffer(self.1, None) }
    }
}

pub fn import(device: &wgpu::Device, size: u64) -> Result<(wgpu::Buffer, Arc<Allocation>)> {
    // SAFETY: raw handles stay on this device. No wgpu operations are issued
    // inside the HAL callback. Failed imports clean up before P1 fallback.
    let (buffer, allocation) = unsafe {
        device.as_hal::<Vulkan, _, _>(|hal| -> Result<_> {
            let hal = hal.context("missing Vulkan device")?;
            ensure!(
                hal.enabled_device_extensions().contains(&ahb::NAME),
                "AHB disabled"
            );
            let instance = hal.shared_instance().raw_instance();
            let physical = hal.raw_physical_device();
            let raw = hal.raw_device();
            let usage = vk::BufferUsageFlags::STORAGE_BUFFER
                | vk::BufferUsageFlags::TRANSFER_SRC
                | vk::BufferUsageFlags::TRANSFER_DST;
            let query = vk::PhysicalDeviceExternalBufferInfo::default()
                .usage(usage)
                .handle_type(HANDLE);
            let mut supported = vk::ExternalBufferProperties::default();
            instance.get_physical_device_external_buffer_properties(
                physical,
                &query,
                &mut supported,
            );
            let flags = supported
                .external_memory_properties
                .external_memory_features;
            ensure!(
                flags.contains(vk::ExternalMemoryFeatureFlags::IMPORTABLE)
                    && !flags.contains(vk::ExternalMemoryFeatureFlags::DEDICATED_ONLY),
                "unsupported AHB buffer import"
            );
            let mut ext = vk::ExternalMemoryBufferCreateInfo::default().handle_types(HANDLE);
            let info = vk::BufferCreateInfo::default()
                .size(size)
                .usage(usage)
                .sharing_mode(vk::SharingMode::EXCLUSIVE)
                .push_next(&mut ext);
            let buffer = Unbound(raw.clone(), raw.create_buffer(&info, None)?);
            let req = raw.get_buffer_memory_requirements(buffer.1);
            let desc = AHardwareBuffer_Desc {
                width: req.size.try_into()?,
                height: 1,
                layers: 1,
                format: Format::AHARDWAREBUFFER_FORMAT_BLOB.0,
                usage: Flags::AHARDWAREBUFFER_USAGE_GPU_DATA_BUFFER.0
                    | Flags::AHARDWAREBUFFER_USAGE_CPU_WRITE_OFTEN.0
                    | Flags::AHARDWAREBUFFER_USAGE_CPU_READ_OFTEN.0,
                stride: 0,
                rfu0: 0,
                rfu1: 0,
            };
            // Resolve API 26/29 symbols dynamically to retain the API 24 fallback.
            let android = libloading::Library::new("libandroid.so")?;
            let supported = android
                .get::<unsafe extern "C" fn(*const AHardwareBuffer_Desc) -> i32>(
                    b"AHardwareBuffer_isSupported",
                )?;
            let allocate = android.get::<unsafe extern "C" fn(
                *const AHardwareBuffer_Desc,
                *mut *mut AHardwareBuffer,
            ) -> i32>(b"AHardwareBuffer_allocate")?;
            let release = android
                .get::<unsafe extern "C" fn(*mut AHardwareBuffer)>(b"AHardwareBuffer_release")?;
            ensure!(supported(&desc) == 1, "unsupported AHB BLOB");
            let mut hardware = ptr::null_mut();
            ensure!(
                allocate(&desc, &mut hardware) == 0 && !hardware.is_null(),
                "AHB allocation failed"
            );
            let imported = (|| -> Result<_> {
                let api = ahb::Device::new(instance, raw);
                let mut props = vk::AndroidHardwareBufferPropertiesANDROID::default();
                api.get_android_hardware_buffer_properties(hardware.cast(), &mut props)?;
                ensure!(props.allocation_size >= req.size, "short AHB");
                let types = instance.get_physical_device_memory_properties(physical);
                let index = types
                    .memory_types_as_slice()
                    .iter()
                    .enumerate()
                    .filter(|(i, t)| {
                        props.memory_type_bits & req.memory_type_bits & (1 << i) != 0
                            && t.property_flags.contains(
                                vk::MemoryPropertyFlags::HOST_VISIBLE
                                    | vk::MemoryPropertyFlags::HOST_COHERENT,
                            )
                    })
                    .max_by_key(|(_, t)| {
                        t.property_flags
                            .contains(vk::MemoryPropertyFlags::HOST_CACHED)
                    })
                    .context("no coherent AHB type")?
                    .0;
                let mut import =
                    vk::ImportAndroidHardwareBufferInfoANDROID::default().buffer(hardware.cast());
                let alloc = vk::MemoryAllocateInfo::default()
                    .allocation_size(props.allocation_size)
                    .memory_type_index(index as u32)
                    .push_next(&mut import);
                Ok(raw.allocate_memory(&alloc, None)?)
            })();
            // On successful import Vulkan acquired an independent reference.
            release(hardware);
            let mut allocation = Allocation {
                _device: device.clone(),
                raw: raw.clone(),
                memory: imported?,
                address: ptr::null_mut(),
                size: size as usize,
            };
            raw.bind_buffer_memory(buffer.1, allocation.memory, 0)?;
            allocation.address = raw
                .map_memory(allocation.memory, 0, size, vk::MemoryMapFlags::empty())?
                .cast();
            ensure!(
                !allocation.address.is_null() && allocation.address.cast::<f32>().is_aligned(),
                "invalid mapped AHB"
            );
            ptr::write_bytes(allocation.address, 0, size as usize);
            Ok((buffer, Arc::new(allocation)))
        })?
    };
    let desc = wgpu::BufferDescriptor {
        label: Some("Theta AHardwareBuffer"),
        size,
        usage: wgpu::BufferUsages::STORAGE
            | wgpu::BufferUsages::COPY_SRC
            | wgpu::BufferUsages::COPY_DST,
        mapped_at_creation: false,
    };
    // SAFETY: same device and usage, explicitly initialized. HAL destroys VkBuffer,
    // while the ring and all outstanding leases retain its external memory.
    let wrapped = unsafe {
        let hal = vulkan::Device::buffer_from_raw(buffer.1);
        let mut buffer = buffer;
        buffer.1 = vk::Buffer::null();
        device.create_buffer_from_hal::<Vulkan>(hal, &desc)
    };
    Ok((wrapped, allocation))
}
