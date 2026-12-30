//! Page-aligned storage with a stable lifetime for native GPU and Verbs views.
use anyhow::{Result, ensure};
use std::{
    alloc::Layout,
    ptr::NonNull,
    sync::{
        Arc, Mutex, OnceLock, Weak,
        atomic::{AtomicU64, Ordering},
    },
};

static REGIONS: OnceLock<Mutex<Vec<Weak<SharedRegion>>>> = OnceLock::new();
static NEXT_ID: AtomicU64 = AtomicU64::new(1);

pub struct SharedRegion {
    pointer: NonNull<u8>,
    layout: Layout,
    id: u64,
}

// SAFETY: this object only owns storage. It exposes an address, not a safe
// slice; callers must serialize host access, GPU use and any DMA leases.
unsafe impl Send for SharedRegion {}
unsafe impl Sync for SharedRegion {}

impl SharedRegion {
    pub fn allocate(bytes: usize, page: usize) -> Result<Arc<Self>> {
        ensure!(
            bytes > 0 && page.is_power_of_two(),
            "invalid shared allocation size"
        );
        let len = bytes
            .checked_add(page - 1)
            .ok_or_else(|| anyhow::anyhow!("shared allocation overflow"))?
            & !(page - 1);
        let layout = Layout::from_size_align(len, page)?;
        #[cfg(target_os = "macos")]
        let pointer = {
            // SAFETY: request a dedicated VM region with no existing address
            // or file backing. The lifetime is held by this allocation.
            let address = unsafe {
                libc::mmap(
                    std::ptr::null_mut(),
                    len,
                    libc::PROT_READ | libc::PROT_WRITE,
                    libc::MAP_PRIVATE | libc::MAP_ANON,
                    -1,
                    0,
                )
            };
            ensure!(address != libc::MAP_FAILED, "shared VM allocation failed");
            NonNull::new(address.cast()).expect("mmap returned a null address")
        };
        #[cfg(not(target_os = "macos"))]
        // SAFETY: layout has a nonzero length and valid alignment.
        let pointer = NonNull::new(unsafe { std::alloc::alloc_zeroed(layout) })
            .ok_or_else(|| anyhow::anyhow!("shared allocation failed"))?;
        let id = NEXT_ID.fetch_add(1, Ordering::Relaxed);
        let this = Arc::new(Self {
            pointer,
            layout,
            id,
        });
        let mut registry = REGIONS.get_or_init(Default::default).lock().unwrap();
        registry.retain(|entry| entry.strong_count() != 0);
        registry.push(Arc::downgrade(&this));
        Ok(this)
    }

    pub fn address(&self) -> *mut u8 {
        self.pointer.as_ptr()
    }
    pub fn bytes(&self) -> usize {
        self.layout.size()
    }

    pub fn id(&self) -> u64 {
        self.id
    }

    #[cfg(theta_tb_verbs)]
    pub(super) fn active() -> Vec<Arc<Self>> {
        REGIONS.get().map_or_else(Vec::new, |registry| {
            registry
                .lock()
                .unwrap()
                .iter()
                .filter_map(Weak::upgrade)
                .collect()
        })
    }

    pub(super) fn locate(pointer: *const u8, bytes: usize) -> Option<(Arc<Self>, usize)> {
        REGIONS.get()?.lock().unwrap().iter().find_map(|entry| {
            let region = entry.upgrade()?;
            let offset = (pointer as usize).checked_sub(region.address() as usize)?;
            (bytes > 0 && offset.checked_add(bytes)? <= region.bytes()).then_some((region, offset))
        })
    }
}

impl Drop for SharedRegion {
    fn drop(&mut self) {
        // SAFETY: the address was allocated with this layout and all owners
        // (including Metal's release callback and any registered MR) are gone.
        #[cfg(target_os = "macos")]
        unsafe {
            libc::munmap(self.pointer.as_ptr().cast(), self.layout.size());
        }
        #[cfg(not(target_os = "macos"))]
        unsafe {
            std::alloc::dealloc(self.pointer.as_ptr(), self.layout);
        }
    }
}
