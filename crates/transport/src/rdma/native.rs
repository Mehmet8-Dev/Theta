use crate::SharedRegion;
use anyhow::{Context, Result, ensure};
use std::sync::Arc;
use std::{
    ffi::{CString, c_char, c_void},
    ptr::NonNull,
};

unsafe extern "C" {
    fn theta_tb_open(
        name: *const c_char,
        size: usize,
        info: *mut u8,
        status: *mut i32,
    ) -> *mut c_void;
    fn theta_tb_close(peer: *mut c_void) -> i32;
    fn theta_tb_quiesce(peer: *mut c_void) -> i32;
    fn theta_tb_register(peer: *mut c_void, index: u32, addr: *mut u8, len: usize) -> i32;
    fn theta_tb_post_shared(
        peer: *mut c_void,
        index: u32,
        offset: usize,
        len: usize,
        receive: bool,
    ) -> i32;
    fn theta_tb_connect(peer: *mut c_void, info: *const u8) -> i32;
    fn theta_tb_post_recv(peer: *mut c_void, len: usize) -> i32;
    fn theta_tb_post_send(
        peer: *mut c_void,
        header: *const u8,
        head: usize,
        body: *const u8,
        len: usize,
    ) -> i32;
    fn theta_tb_poll(peer: *mut c_void, len: *mut usize) -> i32;
    fn theta_tb_received(
        peer: *mut c_void,
        header: *mut u8,
        head: usize,
        body: *mut u8,
        len: usize,
    ) -> i32;
}

pub(super) struct Engine(NonNull<c_void>, Vec<Arc<SharedRegion>>);

// SAFETY: the owned Verbs handle can move between worker threads; it is never
// used concurrently. The caller serializes every FFI operation via a mutex.
unsafe impl Send for Engine {}

impl Engine {
    pub fn open(port: &str, capacity: usize) -> Result<(Self, [u8; 32])> {
        let name = CString::new(port)?;
        let mut info = [0; 32];
        let mut status = 0;
        // SAFETY: name is NUL terminated and the writable outputs match the ABI.
        let peer =
            unsafe { theta_tb_open(name.as_ptr(), capacity, info.as_mut_ptr(), &mut status) };
        Ok((
            Self(
                NonNull::new(peer).with_context(|| {
                    format!(
                        "Thunderbolt Verbs port {port}: {}",
                        std::io::Error::from_raw_os_error(status)
                    )
                })?,
                Vec::with_capacity(32),
            ),
            info,
        ))
    }
    pub fn connect(&mut self, info: &[u8; 32]) -> Result<()> {
        // SAFETY: the peer owns its QP and the input has the exact ABI size.
        ensure!(
            unsafe { theta_tb_connect(self.0.as_ptr(), info.as_ptr()) } == 0,
            "Thunderbolt QP connection failed"
        );
        Ok(())
    }
    pub fn post_rx(&mut self, n: usize) -> Result<()> {
        // SAFETY: the shim bounds n against its registered receive window.
        ensure!(
            unsafe { theta_tb_post_recv(self.0.as_ptr(), n) } == 0,
            "RDMA receive submission failed"
        );
        Ok(())
    }
    pub fn post_tx(&mut self, header: &[u8], data: &[u8]) -> Result<()> {
        // SAFETY: both slices remain live during the copy into registered storage.
        ensure!(
            unsafe {
                theta_tb_post_send(
                    self.0.as_ptr(),
                    header.as_ptr(),
                    header.len(),
                    data.as_ptr(),
                    data.len(),
                )
            } == 0,
            "RDMA send submission failed"
        );
        Ok(())
    }
    pub fn post_shared(&mut self, address: *const u8, length: usize, receive: bool) -> Result<()> {
        let (region, offset) = SharedRegion::locate(address, length)
            .context("activation is not in a shareable Metal allocation")?;
        let index = self
            .1
            .iter()
            .position(|existing| Arc::ptr_eq(existing, &region))
            .context("Metal span was not registered at admission")?;
        // SAFETY: the range was checked against the owning registered allocation.
        ensure!(
            unsafe { theta_tb_post_shared(self.0.as_ptr(), index as u32, offset, length, receive) }
                == 0,
            "direct Metal RDMA submission failed"
        );
        Ok(())
    }

    pub fn prepare_shared(&mut self) -> Result<()> {
        let regions = SharedRegion::active();
        ensure!(
            !regions.is_empty() && regions.len() <= 32,
            "invalid number of Metal regions for RDMA"
        );
        for region in regions {
            let index = self.1.len() as u32;
            // SAFETY: the lane retains this region until deregistration.
            let status = unsafe {
                theta_tb_register(self.0.as_ptr(), index, region.address(), region.bytes())
            };
            ensure!(
                status == 0,
                "Metal region cannot be registered with Thunderbolt Verbs"
            );
            self.1.push(region);
        }
        Ok(())
    }

    pub fn quiesce(&mut self) -> bool {
        // SAFETY: the mutex-owning lane exclusively owns the QP.
        unsafe { theta_tb_quiesce(self.0.as_ptr()) == 0 }
    }

    pub fn poll(&mut self) -> Result<(i32, usize)> {
        let mut n = 0;
        // SAFETY: the shim writes only one usize to n.
        let mask = unsafe { theta_tb_poll(self.0.as_ptr(), &mut n) };
        ensure!(mask >= 0, "RDMA completion failed");
        Ok((mask, n))
    }
    pub fn read(&mut self, header: &mut [u8], data: &mut [u8]) -> Result<()> {
        // SAFETY: these slices are writable for the stated lengths. The driver
        // copies only after the receive completion and never retains the pointers.
        ensure!(
            unsafe {
                theta_tb_received(
                    self.0.as_ptr(),
                    header.as_mut_ptr(),
                    header.len(),
                    data.as_mut_ptr(),
                    data.len(),
                )
            } == 0,
            "RDMA result unavailable"
        );
        Ok(())
    }
}
impl Drop for Engine {
    fn drop(&mut self) {
        // SAFETY: this is the sole owner of the QP and registered memory.
        if unsafe { theta_tb_close(self.0.as_ptr()) } != 0 {
            // An error means the driver may still reference these pages.
            std::mem::forget(std::mem::take(&mut self.1));
        }
    }
}
