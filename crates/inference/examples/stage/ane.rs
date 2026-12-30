//! Core ML helper with a fixed tensor protocol. The Metal stage remains in
//! charge of sequence state; this helper runs only stateless FFN subgraphs.
use anyhow::{Result, ensure};
use serde::Deserialize;
use std::path::Path;

#[derive(Deserialize)]
struct Contract {
    version: u32,
    weights: String,
    width: usize,
    layers: Vec<usize>,
    bytes: usize,
}

pub(super) struct Ane {
    contract: Contract,
    #[cfg(all(target_os = "macos", target_arch = "aarch64"))]
    process: apple::Process,
}

impl Ane {
    pub fn open(
        bundle: &Path,
        weights: &str,
        width: usize,
        layers: std::ops::Range<usize>,
        budget: usize,
    ) -> Result<Self> {
        let contract: Contract =
            serde_json::from_slice(&std::fs::read(bundle.join("manifest.json"))?)?;
        ensure!(
            contract.version == 1
                && contract.weights == weights
                && contract.width == width
                && !contract.layers.is_empty()
                && contract.layers.iter().all(|layer| layers.contains(layer))
                && contract.layers.windows(2).all(|pair| pair[0] < pair[1]),
            "ANE bundle does not match the authenticated rank weights"
        );
        ensure!(
            contract.bytes > 0 && contract.bytes.saturating_add(64 << 20) <= budget,
            "insufficient ANE workspace"
        );
        #[cfg(all(target_os = "macos", target_arch = "aarch64"))]
        {
            let process = apple::Process::open(bundle)?;
            Ok(Self { contract, process })
        }
        #[cfg(not(all(target_os = "macos", target_arch = "aarch64")))]
        anyhow::bail!("Core ML helper requires Apple Silicon")
    }

    pub fn layers(&self) -> &[usize] {
        &self.contract.layers
    }

    pub fn contains(&self, layer: usize) -> bool {
        self.contract.layers.binary_search(&layer).is_ok()
    }

    pub fn ffn(&mut self, layer: usize, input: &[f32], output: &mut [f32]) -> Result<()> {
        ensure!(
            self.contains(layer)
                && input.len() == self.contract.width
                && output.len() == self.contract.width
                && input.iter().all(|x| x.is_finite()),
            "invalid ANE FFN input"
        );
        #[cfg(all(target_os = "macos", target_arch = "aarch64"))]
        self.process.call(layer as u32, input, output)?;
        #[cfg(not(all(target_os = "macos", target_arch = "aarch64")))]
        {
            let _ = output;
            Err(anyhow::anyhow!("Core ML helper unavailable"))
        }
        #[cfg(all(target_os = "macos", target_arch = "aarch64"))]
        {
            ensure!(output.iter().all(|x| x.is_finite()), "nonfinite ANE result");
            Ok(())
        }
    }
}

#[cfg(all(target_os = "macos", target_arch = "aarch64"))]
mod apple {
    use super::{Result, ensure};
    use anyhow::Context;
    use std::{
        io::{Read, Write},
        os::fd::AsRawFd,
        path::Path,
        process::{Child, ChildStdin, ChildStdout, Command, Stdio},
        time::{Duration, Instant},
    };

    #[repr(C)]
    struct PollFd {
        fd: i32,
        events: i16,
        revents: i16,
    }
    unsafe extern "C" {
        fn poll(fd: *mut PollFd, n: u32, timeout: i32) -> i32;
    }

    pub(super) struct Process {
        child: Child,
        input: ChildStdin,
        output: ChildStdout,
    }

    impl Process {
        pub fn open(bundle: &Path) -> Result<Self> {
            let helper = std::env::current_exe()?.with_file_name("theta-ane");
            let mut child = Command::new(helper)
                .arg(bundle)
                .stdin(Stdio::piped())
                .stdout(Stdio::piped())
                .spawn()
                .context("build or install the theta-ane helper beside stage")?;
            let input = child.stdin.take().unwrap();
            let output = child.stdout.take().unwrap();
            let mut process = Self {
                child,
                input,
                output,
            };
            let mut ready = [0; 4];
            process.read(&mut ready, Duration::from_secs(120))?;
            ensure!(ready == *b"ANE1", "invalid Core ML helper handshake");
            Ok(process)
        }

        pub fn call(&mut self, layer: u32, input: &[f32], output: &mut [f32]) -> Result<()> {
            self.input.write_all(&layer.to_le_bytes())?;
            self.input.write_all(bytemuck::cast_slice(input))?;
            self.read(bytemuck::cast_slice_mut(output), Duration::from_secs(10))
        }

        fn read(&mut self, mut out: &mut [u8], allowed: Duration) -> Result<()> {
            let deadline = Instant::now() + allowed;
            let mut fd = PollFd {
                fd: self.output.as_raw_fd(),
                events: 1,
                revents: 0,
            };
            while !out.is_empty() {
                let left = deadline
                    .saturating_duration_since(Instant::now())
                    .as_millis();
                ensure!(left > 0, "Core ML helper timed out");
                // SAFETY: one initialized poll descriptor for an owned pipe.
                let ready = unsafe { poll(&mut fd, 1, left.min(i32::MAX as u128) as i32) };
                if ready < 0 {
                    let error = std::io::Error::last_os_error();
                    if error.kind() == std::io::ErrorKind::Interrupted {
                        continue;
                    }
                    return Err(error.into());
                }
                ensure!(ready > 0, "Core ML helper timed out");
                let n = self.output.read(out)?;
                ensure!(n > 0, "Core ML helper stopped");
                out = &mut out[n..];
            }
            Ok(())
        }
    }

    impl Drop for Process {
        fn drop(&mut self) {
            let _ = self.child.kill();
            let _ = self.child.wait();
        }
    }
}
