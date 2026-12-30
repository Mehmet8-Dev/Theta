use anyhow::{Context, Result, ensure};
use std::{
    ffi::{CString, c_char, c_void},
    ptr::NonNull,
};

unsafe extern "C" {
    fn theta_tb_open(name: *const c_char, size: usize, info: *mut u8) -> *mut c_void;
    fn theta_tb_close(peer: *mut c_void);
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

pub(super) struct Engine(NonNull<c_void>);

// SAFETY: the owned Verbs handle can move between worker threads; it is never
// used concurrently. The caller serializes every FFI operation via a mutex.
unsafe impl Send for Engine {}

impl Engine {
    pub fn open(port: &str, capacity: usize) -> Result<(Self, [u8; 32])> {
        let name = CString::new(port)?;
        let mut info = [0; 32];
        // SAFETY: the driver copies the terminated name and writes 32 bytes.
        let peer = unsafe { theta_tb_open(name.as_ptr(), capacity, info.as_mut_ptr()) };
        Ok((
            Self(
                NonNull::new(peer)
                    .context("could not open active Thunderbolt Verbs port with IPv4 GID")?,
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
        unsafe { theta_tb_close(self.0.as_ptr()) }
    }
}
