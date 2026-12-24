use super::*;
use infer_tensor::{Layout, Pool, Tensor};

const LIMIT: usize = 128;
const LAYERS: usize = 5;
const WIDTH: usize = 4 * 8;
pub const KV_BYTES_PER_TOKEN: usize = 2 * LAYERS * WIDTH * size_of::<f32>();

pub(super) struct Cache {
    storage: Tensor,
    capacity: usize,
    pub(super) len: usize,
}
impl Cache {
    fn new(pool: &Pool, capacity: usize) -> Result<Self> {
        ensure!((1..=LIMIT).contains(&capacity), "invalid context capacity");
        let layout = Layout::contiguous(&[LAYERS, 2, capacity, WIDTH])?;
        Ok(Self {
            storage: Tensor::zeros(pool, layout)?,
            capacity,
            len: 0,
        })
    }
    pub(super) fn attend(
        &mut self,
        backend: &mut dyn Backend,
        layer: usize,
        q: &[f32],
        k: &[f32],
        v: &[f32],
    ) -> Result<Vec<f32>> {
        let stride = self.capacity * WIDTH;
        let base = layer * 2 * stride;
        let (keys, values) = self.storage.data_mut()[base..base + 2 * stride].split_at_mut(stride);
        let start = self.len * WIDTH;
        let end = start + k.len();
        keys[start..end].copy_from_slice(k);
        values[start..end].copy_from_slice(v);
        attend(backend, q, &keys[..end], &values[..end], self.len, 8)
    }
    fn append(
        &mut self,
        model: &Model,
        backend: &mut dyn Backend,
        ids: &[usize],
        cancel: &dyn Fn() -> bool,
    ) -> Result<Vec<f32>> {
        ensure!(
            !ids.is_empty()
                && ids.len() <= self.capacity - self.len
                && ids.iter().all(|&i| i < 512),
            "invalid cache append"
        );
        ensure!(self.len == 0 || ids.len() == 1, "decode requires one token");
        let y = forward(model, ids, backend, Some(self), cancel, &mut |_, _| Ok(()))?;
        self.len += ids.len();
        Ok(y)
    }
}

#[derive(Debug)]
pub(super) struct Cancelled;
impl std::fmt::Display for Cancelled {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str("generation cancelled")
    }
}
impl std::error::Error for Cancelled {}
pub(super) fn check_cancel(cancel: &dyn Fn() -> bool) -> Result<()> {
    if cancel() {
        return Err(Cancelled.into());
    }
    Ok(())
}

#[derive(Clone, Copy)]
pub enum Sampling {
    Greedy,
    Temperature { seed: u64, temperature: f32 },
}
impl Sampling {
    pub(super) fn sample(&mut self, scores: &[f32]) -> Result<usize> {
        ensure!(
            !scores.is_empty() && scores.iter().all(|v| v.is_finite()),
            "invalid logits"
        );
        let best = (1..scores.len()).fold(0, |i, j| if scores[j] > scores[i] { j } else { i });
        let Self::Temperature { seed, temperature } = self else {
            return Ok(best);
        };
        ensure!(
            temperature.is_finite() && *temperature > 0.,
            "invalid temperature"
        );
        // SplitMix64 for reproducible non-cryptographic sampling.
        *seed = seed.wrapping_add(0x9e3779b97f4a7c15);
        let mut z = *seed;
        z = (z ^ (z >> 30)).wrapping_mul(0xbf58476d1ce4e5b9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94d049bb133111eb);
        let uniform = ((z ^ (z >> 31)) >> 11) as f64 / (1u64 << 53) as f64;
        let weights: Vec<_> = scores
            .iter()
            .map(|&x| ((x as f64 - scores[best] as f64) / *temperature as f64).exp())
            .collect();
        let mut target = uniform * weights.iter().sum::<f64>();
        for (id, w) in weights.into_iter().enumerate() {
            target -= w;
            if target < 0. {
                return Ok(id);
            }
        }
        Ok(best)
    }
}
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Stop {
    Eos,
    Limit,
    Context,
}
#[derive(Debug, PartialEq, Eq)]
pub struct Generation {
    pub ids: Vec<usize>,
    pub text: String,
    pub stop: Stop,
}
impl Session {
    /// One synchronous request. The caller's pool accounts for KV only.
    pub fn generate(
        &mut self,
        model: &Model,
        prompt: &str,
        max_new: usize,
        sampling: Sampling,
        pool: &Pool,
        cancel: impl Fn() -> bool,
    ) -> Result<Generation> {
        check_cancel(&cancel)?;
        let input = model.encode(prompt)?;
        ensure!(input.len() <= LIMIT, "prompt exceeds 128-token context");
        if let Sampling::Temperature { temperature, .. } = sampling {
            ensure!(
                temperature.is_finite() && temperature > 0.,
                "invalid temperature"
            );
        }
        let count = max_new.min(LIMIT - input.len());
        let stop = if count < max_new {
            Stop::Context
        } else {
            Stop::Limit
        };
        if count == 0 {
            return Ok(Generation {
                ids: vec![],
                text: String::new(),
                stop,
            });
        }
        // On fallback, discard device-dependent state and replay with the original seed.
        self.execute(|backend| {
            let mut sampler = sampling;
            let mut cache = Cache::new(pool, input.len() + count)?;
            let mut scores = cache.append(model, backend, &input, &cancel)?;
            let mut ids = Vec::with_capacity(count);
            let mut reason = stop;
            for i in 0..count {
                check_cancel(&cancel)?;
                let token = sampler.sample(&scores)?;
                if token == 2 {
                    reason = Stop::Eos;
                    break;
                }
                ids.push(token);
                if i + 1 < count {
                    scores = cache.append(model, backend, &[token], &cancel)?;
                }
            }
            let mut text = model.decode(&ids)?;
            if input.len() == 1 && text.starts_with(' ') {
                text.remove(0);
            }
            Ok(Generation {
                ids,
                text,
                stop: reason,
            })
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn cache_budget_is_exact_and_released() {
        let pool = Pool::new(163840);
        let cache = Cache::new(&pool, 128).unwrap();
        assert_eq!(pool.usage().active_bytes, 128 * KV_BYTES_PER_TOKEN);
        assert!(Cache::new(&pool, 1).is_err());
        drop(cache);
        assert_eq!(pool.usage().active_bytes, 0);
        assert!(Cache::new(&pool, 129).is_err());
    }
    #[test]
    fn sampling_is_stable_and_rejects_invalid_values() {
        assert_eq!(Sampling::Greedy.sample(&[0., 1., 1.]).unwrap(), 1);
        assert!(Sampling::Greedy.sample(&[f32::NAN]).is_err());
        let draw = |seed| {
            let mut s = Sampling::Temperature {
                seed,
                temperature: 1.,
            };
            (0..20)
                .map(|_| s.sample(&[1.; 4]).unwrap())
                .collect::<Vec<_>>()
        };
        assert_eq!(draw(0), draw(0));
        assert_ne!(draw(0), draw(42));
    }
}

#[cfg(test)]
mod fixture {
    use super::*;
    use std::{cell::Cell, env};

    #[test]
    #[ignore = "needs pinned model, see benchmarks/inference/c2"]
    fn reference_and_request_lifecycle() -> Result<()> {
        let path = env::var("THETA_MODEL")?;
        let model = Model::load(&path)?;
        let mut session =
            Session::new(&env::var("THETA_BACKEND").unwrap_or_else(|_| "cpu".into()))?;
        let pool = Pool::new(LIMIT * KV_BYTES_PER_TOKEN);
        let mut peak = 0f32;
        for prompt in [
            "",
            "Once upon a time",
            "Türkçe 🦊",
            "  Hello  world!",
            "<s>test</s>",
        ] {
            let mut prefix = model.encode(prompt)?;
            if prompt == "Once upon a time" {
                assert_eq!(prefix, [1, 403, 407, 261, 378]);
            }
            assert_eq!(model.decode(&prefix)?, prompt);
            let generated =
                session.generate(&model, prompt, 16, Sampling::Greedy, &pool, || false)?;
            if prompt == "Once upon a time" {
                assert_eq!(
                    generated.ids,
                    [
                        432, 383, 286, 261, 376, 298, 315, 421, 395, 317, 426, 338, 401, 396, 267,
                        337
                    ]
                );
            }
            assert!(!generated.ids.is_empty());
            assert_eq!(pool.usage().active_bytes, 0);
            let mut cache = Cache::new(&pool, LIMIT)?;

            let mut actual =
                session.execute(|backend| cache.append(&model, backend, &prefix, &|| false))?;
            for token in generated.ids {
                let full = logits(&model, &prefix)?;
                assert_eq!(
                    token,
                    full.iter()
                        .enumerate()
                        .max_by(|a, b| a.1.total_cmp(b.1))
                        .unwrap()
                        .0
                );
                assert_eq!(actual.len(), 512);
                for (i, (a, b)) in actual.iter().zip(full).enumerate() {
                    let delta = (a - b).abs();
                    assert!(
                        delta <= 1e-4 + 1e-5 * b.abs(),
                        "position {} logit {i}: {delta}",
                        prefix.len() - 1
                    );
                    peak = peak.max(delta);
                }
                prefix.push(token);
                actual = session
                    .execute(|backend| cache.append(&model, backend, &[token], &|| false))?;
            }
        }
        println!("{} cached vs full CPU max_abs={peak:e}", session.name());
        let seeded = || Sampling::Temperature {
            seed: 42,
            temperature: 0.8,
        };
        let first = session.generate(&model, "Once", 20, seeded(), &pool, || false)?;
        assert_eq!(
            first,
            session.generate(&model, "Once", 20, seeded(), &pool, || false)?
        );
        assert_eq!(first.stop, Stop::Limit);
        // Nearly uniform sampling with seed 196 selects EOS on the first draw.
        let eos = session.generate(
            &model,
            "Once",
            8,
            Sampling::Temperature {
                seed: 196,
                temperature: 1e8,
            },
            &pool,
            || false,
        )?;
        assert_eq!(eos.stop, Stop::Eos);
        assert!(eos.ids.is_empty() && eos.text.is_empty());
        assert_eq!(pool.usage().active_bytes, 0);
        let checks = Cell::new(0);
        let err = session
            .generate(&model, "Once", 8, Sampling::Greedy, &pool, || {
                checks.set(checks.get() + 1);
                checks.get() == 9
            })
            .unwrap_err();
        assert!(err.is::<Cancelled>());
        assert_eq!(pool.usage().active_bytes, 0);
        assert_eq!(
            session
                .generate(&model, "", 0, Sampling::Greedy, &pool, || false)?
                .ids
                .len(),
            0
        );
        assert!(
            session
                .generate(&model, &"🦊".repeat(40), 1, seeded(), &pool, || false)
                .is_err()
        );
        assert!(
            session
                .generate(&model, "Once", 5, seeded(), &Pool::new(1), || false)
                .is_err()
        );
        let last = session.generate(
            &model,
            &"x".repeat(125),
            10,
            Sampling::Greedy,
            &pool,
            || false,
        )?;
        assert_eq!(last.stop, Stop::Context);
        assert_eq!(last.ids.len(), 1);
        assert_eq!(pool.usage().active_bytes, 0);
        assert_eq!(model.decode(&[1, 403, 2, 403])?, "Once");
        Ok(())
    }
}
