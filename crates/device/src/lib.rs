//! Shared adapter selection for local inference, TCP ranks and mobile workers.
use anyhow::{Context, Result, bail, ensure};
use infer_backend::{Backend, Kernel, Op, Projection};
use infer_cpu::Cpu;
use std::panic::{AssertUnwindSafe, catch_unwind};

pub struct Device {
    backend: Box<dyn Backend>,
    allow_fallback: bool,
    warnings: Vec<String>,
}

// Driver wrappers can panic on unavailable dynamic libraries or a lost device.
// Always discard the affected adapter before allowing another operation.
fn guarded<T>(f: impl FnOnce() -> Result<T>) -> Result<T> {
    catch_unwind(AssertUnwindSafe(f)).map_err(|_| anyhow::anyhow!("GPU driver failed"))?
}

fn checked(backend: &mut dyn Backend, p: Projection<'_>) -> Result<Vec<f32>> {
    let (m, n, _) = p.shape();
    let y = backend.multiply(p)?;
    ensure!(
        y.len() == m * n && y.iter().all(|v| v.is_finite()),
        "invalid projection output"
    );
    Ok(y)
}
fn open(name: &str) -> Result<Box<dyn Backend>> {
    let (kind, index) = name.split_once(':').unwrap_or((name, "0"));
    let index = index.parse::<u16>()? as usize;
    let mut backend = match kind {
        "cpu" if index == 0 => return Ok(Box::new(Cpu::default())),
        "cuda" => infer_cuda::open(index)?,
        "vulkan" => infer_vulkan::open(index)?,
        "metal" => infer_vulkan::open_metal(index)?,
        _ => bail!("unknown backend {name}"),
    };
    let probe = checked(
        backend.as_mut(),
        Projection::new(&[1., 2., 3., 4.], &[1., 0., 0., 1., 1., 1.], 2)?,
    )?;
    ensure!(
        probe == [1., 2., 3., 3., 4., 7.],
        "GPU projection self-test failed"
    );
    // Exercise shader branches on the actual adapter before announcing it.
    // Two cached positions with equal scores must average to 3 in both heads.
    let mut values = [0.; 32];
    values[16..24].fill(2.);
    values[24..].fill(4.);
    for (op, x, w, expected) in [
        (Op::Add, &[1.][..], &[2.][..], &[3.][..]),
        (Op::SwiGlu, &[1.], &[1.], &[0.7310586]),
        (Op::RmsNorm, &[1.; 64], &[1.; 64], &[0.999995; 64]),
        (
            Op::Rotary,
            &[1.; 8],
            &[1., 0., 1., 0., 1., 0., 1., 0.],
            &[-1., 1., -1., 1., -1., 1., -1., 1.],
        ),
        (
            Op::Attention {
                heads: 2,
                offset: 1,
            },
            &[0.; 16],
            values.as_slice(),
            &[3.; 16],
        ),
    ] {
        let result = backend
            .kernel(Kernel::new(op, x, w)?)?
            .context("operator unavailable")?;
        ensure!(
            result.len() == expected.len()
                && result
                    .iter()
                    .zip(expected)
                    .all(|(a, b)| (a - b).abs() <= 1e-5),
            "GPU kernel self-test failed"
        );
    }
    Ok(backend)
}

impl Device {
    /// Explicit selections are strict. Only auto can retry on CPU.
    pub fn new(name: &str) -> Result<Self> {
        let mut warnings = Vec::new();
        let allow_fallback = name == "auto";
        let candidates: &[&str] = if allow_fallback {
            if cfg!(all(target_os = "macos", target_arch = "aarch64")) {
                &["metal", "cpu"]
            } else {
                &["cuda", "vulkan", "cpu"]
            }
        } else {
            &[name]
        };
        for &candidate in candidates {
            match guarded(|| open(candidate)).with_context(|| format!("opening {candidate}")) {
                Ok(backend) => {
                    return Ok(Self {
                        backend,
                        allow_fallback,
                        warnings,
                    });
                }
                Err(e) if allow_fallback => warnings.push(format!("{e:#}")),
                Err(e) => return Err(e),
            }
        }
        bail!("no available backend")
    }
    pub fn name(&self) -> &str {
        self.backend.name()
    }

    pub fn into_parts(self) -> (Box<dyn Backend>, bool, Vec<String>) {
        (self.backend, self.allow_fallback, self.warnings)
    }
    pub fn label(&self) -> &str {
        self.name().split_whitespace().next().unwrap_or("unknown")
    }
    pub fn is_cpu(&self) -> bool {
        self.name() == "cpu:theta"
    }
    pub fn logged(name: &str) -> Result<Self> {
        let this = Self::new(name)?;
        for warning in &this.warnings {
            eprintln!("Theta: {warning}");
        }
        eprintln!("Theta backend: {}", this.name());
        Ok(this)
    }
    // The caller supplies the budgeted CPU path for its specific operation.
    pub fn gpu(&mut self, p: Projection<'_>) -> Result<Option<Vec<f32>>> {
        if self.is_cpu() {
            return Ok(None);
        }
        self.attempt(|backend| checked(backend, p))
    }
    fn attempt(
        &mut self,
        run: impl FnOnce(&mut dyn Backend) -> Result<Vec<f32>>,
    ) -> Result<Option<Vec<f32>>> {
        match guarded(|| run(self.backend.as_mut())) {
            Ok(y) => Ok(Some(y)),
            Err(err) => {
                let reason = format!("{}: {err:#}", self.name());
                if !self.allow_fallback {
                    self.backend = Box::new(Failed(reason.clone()));
                    bail!("{reason}")
                }
                eprintln!("Theta: {reason}, switching to CPU");
                self.backend = Box::new(Cpu::default());
                Ok(None)
            }
        }
    }
}
struct Failed(String);
impl Backend for Failed {
    fn name(&self) -> &str {
        "unavailable"
    }
    fn multiply(&mut self, _: Projection<'_>) -> Result<Vec<f32>> {
        bail!("{}", self.0)
    }
}
impl Backend for Device {
    fn kernel(&mut self, op: infer_backend::Kernel<'_>) -> Result<Option<Vec<f32>>> {
        if self.is_cpu() {
            return Ok(None);
        }
        self.attempt(|backend| {
            let result = backend.kernel(op)?.context("missing GPU operator")?;
            ensure!(
                result.len() == op.buffers().0.len() && result.iter().all(|v| v.is_finite()),
                "invalid GPU result"
            );
            Ok(result)
        })
    }
    fn active_bytes(&self) -> usize {
        self.backend.active_bytes()
    }
    fn name(&self) -> &str {
        self.backend.name()
    }
    fn multiply(&mut self, p: Projection<'_>) -> Result<Vec<f32>> {
        match self.gpu(p)? {
            Some(y) => Ok(y),
            None => checked(self.backend.as_mut(), p),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn device_error_replays_only_in_auto() {
        for allow_fallback in [false, true] {
            let mut device = Device {
                backend: Box::new(Failed("lost".into())),
                allow_fallback,
                warnings: vec![],
            };
            let p = Projection::new(&[1., 2.], &[3., 4.], 2).unwrap();
            let y = device.multiply(p);
            if allow_fallback {
                assert_eq!(y.unwrap(), [11.]);
                assert!(device.is_cpu());
            } else {
                assert!(y.is_err());
                assert!(!device.is_cpu());
            }
        }
    }

    #[test]
    fn gpu_index_is_checked() {
        for bad in ["vulkan:-1", "cuda:65536", "cpu:4", "auto:0"] {
            assert!(Device::new(bad).is_err());
        }
    }
}
