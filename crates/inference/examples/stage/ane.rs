//! Apple FFN helpers with a fixed tensor protocol. The stage keeps sequence
//! state while Core ML or the Metal 4 command queue executes stateless FFNs.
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
    engine: Option<String>,
}

pub(super) struct AppleFfn {
    contract: Contract,
    stats: Stats,
    #[cfg(all(target_os = "macos", target_arch = "aarch64"))]
    process: apple::Process,
}

#[derive(Clone, Copy, Default)]
pub(super) struct Stats {
    pub rows: u64,
    pub input_bytes: u64,
    pub output_bytes: u64,
    pub bridge_ns: u128,
    pub prediction_ns: u128,
    pub repacked_bytes: u64,
}

impl AppleFfn {
    pub fn open(
        bundle: &Path,
        weights: &str,
        width: usize,
        layers: std::ops::Range<usize>,
        budget: usize,
        metal4: bool,
    ) -> Result<Self> {
        let contract: Contract =
            serde_json::from_slice(&std::fs::read(bundle.join("manifest.json"))?)?;
        ensure!(
            matches!(contract.version, 1 | 2)
                && (if metal4 {
                    contract.version == 2 && contract.engine.as_deref() == Some("metal4")
                } else {
                    contract.engine.is_none()
                })
                && contract.weights == weights
                && contract.width == width
                && !contract.layers.is_empty()
                && contract.layers.iter().all(|layer| layers.contains(layer))
                && contract.layers.windows(2).all(|pair| pair[0] < pair[1]),
            "Apple FFN bundle does not match the selected engine or rank weights"
        );
        ensure!(
            contract.bytes > 0 && contract.bytes.saturating_add(64 << 20) <= budget,
            "insufficient Apple FFN workspace"
        );
        #[cfg(all(target_os = "macos", target_arch = "aarch64"))]
        {
            let process = apple::Process::open(bundle, budget, metal4)?;
            Ok(Self {
                contract,
                process,
                stats: Stats::default(),
            })
        }
        #[cfg(not(all(target_os = "macos", target_arch = "aarch64")))]
        anyhow::bail!("Apple FFN helper requires Apple Silicon")
    }

    pub fn layers(&self) -> &[usize] {
        &self.contract.layers
    }

    pub fn contains(&self, layer: usize) -> bool {
        self.contract.layers.binary_search(&layer).is_ok()
    }

    pub fn stats(&self) -> Stats {
        self.stats
    }

    pub fn ffn(&mut self, layer: usize, input: &[f32], output: &mut [f32]) -> Result<()> {
        ensure!(
            self.contains(layer)
                && input.len() == self.contract.width
                && output.len() == self.contract.width
                && input.iter().all(|x| x.is_finite()),
            "invalid Apple FFN input"
        );
        #[cfg(not(all(target_os = "macos", target_arch = "aarch64")))]
        {
            let _ = output;
            Err(anyhow::anyhow!("Apple FFN helper unavailable"))
        }
        #[cfg(all(target_os = "macos", target_arch = "aarch64"))]
        {
            let start = std::time::Instant::now();
            let (prediction_ns, repacked_bytes) = self.process.call(layer as u32, input, output)?;
            ensure!(
                output.iter().all(|x| x.is_finite()),
                "nonfinite Apple FFN result"
            );
            self.stats.rows += 1;
            self.stats.input_bytes += (input.len() * 4) as u64;
            self.stats.output_bytes += (output.len() * 4) as u64;
            self.stats.bridge_ns += start.elapsed().as_nanos();
            self.stats.prediction_ns += u128::from(prediction_ns);
            self.stats.repacked_bytes += repacked_bytes;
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

    pub(super) struct Process {
        child: Child,
        input: ChildStdin,
        output: ChildStdout,
        reports_prediction: bool,
    }

    impl Process {
        pub fn open(bundle: &Path, budget: usize, metal4: bool) -> Result<Self> {
            let name = if metal4 { "theta-metal4" } else { "theta-ane" };
            let helper = std::env::current_exe()?.with_file_name(name);
            let mut command = Command::new(helper);
            command.arg(bundle);
            if metal4 {
                command.arg(budget.to_string());
            }
            let mut child = command
                .stdin(Stdio::piped())
                .stdout(Stdio::piped())
                .spawn()
                .with_context(|| format!("build or install {name} beside stage"))?;
            let input = child.stdin.take().unwrap();
            let output = child.stdout.take().unwrap();
            let mut process = Self {
                child,
                input,
                output,
                reports_prediction: false,
            };
            let fd = process.input.as_raw_fd();
            // SAFETY: fd is the owned write end of the helper's pipe.
            let flags = unsafe { libc::fcntl(fd, libc::F_GETFL) };
            if flags < 0 {
                return Err(std::io::Error::last_os_error().into());
            }
            // SAFETY: preserve the pipe's flags and add nonblocking writes.
            if unsafe { libc::fcntl(fd, libc::F_SETFL, flags | libc::O_NONBLOCK) } < 0 {
                return Err(std::io::Error::last_os_error().into());
            }
            let mut ready = [0; 4];
            process.read(&mut ready, Duration::from_secs(120))?;
            ensure!(
                if metal4 {
                    ready == *b"MTL4"
                } else {
                    ready == *b"ANE1" || ready == *b"ANE2"
                },
                "invalid Apple FFN helper handshake"
            );
            process.reports_prediction = ready != *b"ANE1";
            Ok(process)
        }

        pub fn call(
            &mut self,
            layer: u32,
            input: &[f32],
            output: &mut [f32],
        ) -> Result<(u64, u64)> {
            let deadline = Instant::now() + Duration::from_secs(10);
            self.write(&layer.to_le_bytes(), deadline)?;
            self.write(bytemuck::cast_slice(input), deadline)?;
            self.read(bytemuck::cast_slice_mut(output), Duration::from_secs(10))?;
            if !self.reports_prediction {
                return Ok((0, 0));
            }
            let mut stats = [0; 16];
            self.read(&mut stats, Duration::from_secs(10))?;
            let ns = u64::from_le_bytes(stats[..8].try_into()?);
            let bytes = u64::from_le_bytes(stats[8..].try_into()?);
            ensure!(
                bytes == 0 || bytes == (output.len() * 4) as u64,
                "invalid Core ML copy count"
            );
            Ok((ns, bytes))
        }

        fn write(&mut self, mut bytes: &[u8], deadline: Instant) -> Result<()> {
            while !bytes.is_empty() {
                Self::wait(self.input.as_raw_fd(), libc::POLLOUT, deadline)?;
                match self.input.write(bytes) {
                    Ok(0) => anyhow::bail!("Core ML helper input closed"),
                    Ok(n) => bytes = &bytes[n..],
                    Err(error)
                        if matches!(
                            error.kind(),
                            std::io::ErrorKind::Interrupted | std::io::ErrorKind::WouldBlock
                        ) => {}
                    Err(error) => return Err(error.into()),
                }
            }
            Ok(())
        }

        fn read(&mut self, mut out: &mut [u8], allowed: Duration) -> Result<()> {
            let deadline = Instant::now() + allowed;
            while !out.is_empty() {
                Self::wait(self.output.as_raw_fd(), libc::POLLIN, deadline)?;
                let n = self.output.read(out)?;
                ensure!(n > 0, "Core ML helper stopped");
                out = &mut out[n..];
            }
            Ok(())
        }

        fn wait(fd: i32, events: i16, deadline: Instant) -> Result<()> {
            let mut descriptor = libc::pollfd {
                fd,
                events,
                revents: 0,
            };
            loop {
                let left = deadline
                    .saturating_duration_since(Instant::now())
                    .as_millis();
                ensure!(left > 0, "Core ML helper timed out");
                // SAFETY: one initialized poll descriptor for an owned pipe.
                let ready =
                    unsafe { libc::poll(&mut descriptor, 1, left.min(i32::MAX as u128) as i32) };
                if ready < 0 {
                    let error = std::io::Error::last_os_error();
                    if error.kind() == std::io::ErrorKind::Interrupted {
                        continue;
                    }
                    return Err(error.into());
                }
                ensure!(ready > 0, "Core ML helper timed out");
                return Ok(());
            }
        }
    }

    impl Drop for Process {
        fn drop(&mut self) {
            let _ = self.child.kill();
            let _ = self.child.wait();
        }
    }
}
