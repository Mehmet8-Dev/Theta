use super::*;
use anyhow::{Context, bail};

pub struct Session {
    backend: Box<dyn Backend>,
    allow_fallback: bool,
    pub warnings: Vec<String>,
}

fn open(name: &str) -> Result<Box<dyn Backend>> {
    let (kind, index) = name.split_once(':').unwrap_or((name, "0"));
    let index = index.parse::<u16>()? as usize;
    let mut backend = match kind {
        "cpu" if index == 0 => return Ok(Box::new(Cpu::default())),
        "cuda" => infer_cuda::open(index)?,
        "vulkan" => infer_vulkan::open(index)?,
        _ => bail!("unknown backend {name}"),
    };
    let probe = project(
        backend.as_mut(),
        &[1., 2., 3., 4.],
        &[1., 0., 0., 1., 1., 1.],
        2,
    )?;
    ensure!(
        probe == [1., 2., 3., 3., 4., 7.],
        "GPU projection self-test failed"
    );
    Ok(backend)
}

impl Session {
    /// Explicit selections are strict. Only auto can retry on CPU.
    pub fn new(name: &str) -> Result<Self> {
        let mut warnings = Vec::new();
        let allow_fallback = name == "auto";
        let candidates: &[&str] = if allow_fallback {
            &["cuda", "vulkan", "cpu"]
        } else {
            &[name]
        };
        for &candidate in candidates {
            match open(candidate).with_context(|| format!("opening {candidate}")) {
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
    pub fn logits(&mut self, model: &Model, ids: &[usize]) -> Result<Vec<f32>> {
        ensure!(
            (1..=128).contains(&ids.len()) && ids.iter().all(|&i| i < 512),
            "invalid C1 token sequence"
        );
        self.execute(|backend| run(model, ids, backend))
    }

    pub(crate) fn execute<T>(
        &mut self,
        mut compute: impl FnMut(&mut dyn Backend) -> Result<T>,
    ) -> Result<T> {
        let result = compute(self.backend.as_mut());
        match result {
            Err(e)
                if self.allow_fallback
                    && !e.is::<generation::Cancelled>()
                    && !e.is::<infer_tensor::Error>()
                    && !self.name().starts_with("cpu:") =>
            {
                self.warnings.push(format!("{} failed: {e:#}", self.name()));
                self.backend = Box::new(Cpu::default());
                compute(self.backend.as_mut())
            }
            other => other,
        }
    }
}
#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn explicit_selection_never_silently_falls_back() {
        assert!(Session::new("npu").is_err());
        assert!(Session::new("cuda:-1").is_err());
        assert_eq!(Session::new("cpu").unwrap().name(), "cpu:ggml");
    }

    #[test]
    fn auto_restarts_once_on_cpu_after_device_error() {
        struct Failed;
        impl Backend for Failed {
            fn name(&self) -> &str {
                "fake"
            }
            fn multiply(&mut self, _: Projection<'_>) -> Result<Vec<f32>> {
                bail!("lost device")
            }
        }
        for fallback in [false, true] {
            let mut session = Session {
                backend: Box::new(Failed),
                allow_fallback: fallback,
                warnings: Vec::new(),
            };
            let mut calls = 0;
            let result = session.execute(|backend| {
                calls += 1;
                project(backend, &[1., 2.], &[3., 4.], 2)
            });
            if fallback {
                assert_eq!(result.unwrap(), [11.]);
                assert_eq!(calls, 2);
                assert_eq!(session.name(), "cpu:ggml");
                assert!(session.warnings[0].contains("lost device"));
            } else {
                assert!(result.is_err());
                assert_eq!(calls, 1);
            }
        }
    }
}
