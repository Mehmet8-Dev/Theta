//! Resident linear maps and a request-local grouped-query decoder.
use anyhow::{Context, Result, ensure};
use infer_backend::Backend;
use infer_cpu::packed;
use serde::Deserialize;
use sha2::{Digest, Sha256};
use std::{collections::BTreeMap, io::Read, time::Instant};

#[derive(Deserialize)]
pub struct Spec {
    pub dim: usize,
    pub heads: usize,
    pub kv: usize,
    pub ffn: usize,
    pub vocab: usize,
    pub layers: usize,
    pub context: usize,
    pub eps: f32,
    pub base: f32,
    pub eos: usize,
    pub tied: bool,
}
#[derive(Deserialize)]
pub struct Tensor {
    pub name: String,
    pub kind: u32,
    pub cols: usize,
    pub rows: usize,
}
#[derive(Deserialize)]
pub struct Plan {
    #[serde(default)]
    pub direct: bool,
    pub hub: std::net::SocketAddr,
    pub spec: Spec,
    pub cuts: Vec<usize>,
    pub split: Vec<usize>,
    pub weights: Vec<Vec<Tensor>>,
    pub hashes: Vec<String>,
    pub pins: Vec<String>,
}
impl Plan {
    pub fn check(&self, rank: usize) -> Result<()> {
        let a = &self.spec;
        let n = self.weights.len();
        ensure!(
            (1..=4).contains(&n) && rank < n && self.hashes.len() == n && self.pins.len() == n,
            "invalid ranks"
        );
        ensure!(
            (1..=256).contains(&a.layers)
                && (1..=16384).contains(&a.dim)
                && (1..=65536).contains(&a.ffn)
                && (1..=262144).contains(&a.vocab)
                && a.eos < a.vocab
                && (1..=8192).contains(&a.context)
                && a.heads > 0
                && a.kv > 0
                && a.heads % a.kv == 0
                && a.dim % a.heads == 0
                && (a.dim / a.heads) % 2 == 0
                && a.base.is_finite()
                && a.base >= 1.
                && a.eps > 0.
                && a.eps.is_finite(),
            "unsupported decoder geometry"
        );
        for (i, (cuts, end)) in [(&self.cuts, a.layers), (&self.split, a.ffn)]
            .into_iter()
            .enumerate()
        {
            if i == 1 && cuts.is_empty() {
                continue;
            }
            ensure!(
                cuts.len() == n + 1
                    && cuts[0] == 0
                    && cuts[n] == end
                    && cuts.windows(2).all(|c| c[0] < c[1]),
                "invalid cuts"
            );
        }
        Ok(())
    }
}

enum Weights {
    Dense(Vec<f32>),
    Packed(u32, Vec<u8>),
    Resident(Vec<usize>),
}
struct Matrix {
    n: usize,
    k: usize,
    w: Weights,
}
impl Matrix {
    fn read(t: &Tensor, b: Vec<u8>, dev: &mut dyn Backend, gpu: bool) -> Result<Self> {
        let (k, n) = (t.cols, t.rows);
        let stride = packed::stride(t.kind, k)?;
        let w = if n == 1 || (!gpu && t.kind == 0) {
            let mut row = vec![0.; k * n];
            packed::unpack(t.kind, &b, &mut row)?;
            Weights::Dense(row)
        } else if gpu && matches!(t.kind, 6 | 8 | 12 | 14) {
            let gated = t.name.ends_with(".ffn_swiglu");
            ensure!(!gated || n % 2 == 0, "unpaired FFN rows");
            let mut slots = vec![];
            let tile = ((64 << 20) / stride).min(65535);
            ensure!(!gated || n <= tile, "oversized fused FFN");
            for bytes in b.chunks(tile * stride) {
                slots.push(dev.pin_quant(bytes, k, t.kind, gated)?);
            }
            return Ok(Self {
                k,
                n: if gated { n / 2 } else { n },
                w: Weights::Resident(slots),
            });
        } else if gpu {
            let tile = (4 * 1024 * 1024 / k).min(65536);
            let mut slots = vec![];
            for block in b.chunks(tile * stride) {
                let mut w = vec![0.; block.len() / stride * k];
                packed::unpack(t.kind, block, &mut w)?;
                slots.push(dev.pin_rows(&w, k)?);
            }
            Weights::Resident(slots)
        } else {
            Weights::Packed(t.kind, b)
        };
        Ok(Self { k, n, w })
    }
    fn at(&self, i: usize) -> Result<Vec<f32>> {
        ensure!(i < self.n, "row outside matrix");
        let k = self.k;
        match &self.w {
            Weights::Dense(w) => Ok(w[i * k..(i + 1) * k].to_vec()),
            Weights::Packed(t, w) => {
                let step = packed::stride(*t, k)?;
                let mut x = vec![0.; k];
                packed::unpack(*t, &w[i * step..(i + 1) * step], &mut x)?;
                Ok(x)
            }
            _ => anyhow::bail!("embedding table not on host"),
        }
    }
}
#[derive(Default)]
pub struct Cache {
    keys: Vec<f32>,
    values: Vec<f32>,
}
impl Cache {
    pub fn truncate(&mut self, pos: usize, width: usize) {
        self.keys.truncate(pos * width);
        self.values.truncate(pos * width);
    }
}
pub struct Stage {
    pub plan: Plan,
    pub rank: usize,
    weights: BTreeMap<String, Matrix>,
    device: Box<dyn Backend>,
    pub gpu_ns: u128,
    pub uploads: usize,
}
impl Stage {
    pub fn load(
        plan: Plan,
        rank: usize,
        backend: &str,
        mut input: impl Read,
        budget: usize,
    ) -> Result<Self> {
        plan.check(rank)?;
        let (mut device, _, _) = infer_device::Device::logged(backend)?.into_parts();
        let gpu = device.name().starts_with("cuda:") || device.name().starts_with("vulkan:");
        let mut hash = Sha256::new();
        let mut weights = BTreeMap::new();
        let a = &plan.spec;
        let mut used =
            8 * a.context * (a.dim / a.heads) * a.kv * (plan.cuts[rank + 1] - plan.cuts[rank]);
        let mut uploads = 0;
        for t in &plan.weights[rank] {
            ensure!(
                (1..=262144).contains(&t.rows) && (1..=65536).contains(&t.cols),
                "bad dimensions"
            );
            let bytes = t
                .rows
                .checked_mul(packed::stride(t.kind, t.cols)?)
                .context("overflow")?;
            let on_gpu = gpu && t.rows > 1 && t.name != "token_embd";
            let cost = if on_gpu && !matches!(t.kind, 6 | 8 | 12 | 14) {
                t.rows * t.cols * 4
            } else {
                bytes
            };
            if on_gpu {
                uploads += cost;
            }
            used = used.checked_add(cost).context("overflow")?;
            ensure!(used <= budget && bytes <= budget, "weight budget exceeded");
            let mut b = vec![0; bytes];
            input.read_exact(&mut b)?;
            hash.update(&b);
            if gpu && a.tied && t.name == "token_embd" && matches!(t.kind, 6 | 8 | 12 | 14) {
                used = used.checked_add(bytes).context("overflow")?;
                ensure!(used <= budget, "tied output budget exceeded");
                uploads += bytes;
                let head = Matrix::read(t, b.clone(), device.as_mut(), true)?;
                ensure!(
                    weights.insert("output".into(), head).is_none(),
                    "duplicate output"
                );
            }
            let mat = Matrix::read(t, b, device.as_mut(), on_gpu)?;
            ensure!(
                weights.insert(t.name.clone(), mat).is_none(),
                "duplicate tensor"
            );
        }
        ensure!(
            input.read(&mut [0])? == 0 && hex::encode(hash.finalize()) == plan.hashes[rank],
            "weight integrity failure"
        );
        Ok(Self {
            plan,
            rank,
            weights,
            device,
            gpu_ns: 0,
            uploads,
        })
    }
    pub fn name(&self) -> &str {
        self.device.name()
    }
    fn matrix(&self, name: &str) -> Result<&Matrix> {
        self.weights
            .get(name)
            .with_context(|| format!("missing {name}"))
    }
    pub fn embedding(&self, token: usize) -> Result<Vec<f32>> {
        let m = self.matrix("token_embd")?;
        ensure!(m.k == self.plan.spec.dim, "bad embedding");
        m.at(token)
    }
    fn project(&mut self, name: &str, x: &[f32], size: usize) -> Result<Vec<f32>> {
        let m = self
            .weights
            .get(name)
            .with_context(|| format!("missing {name}"))?;
        ensure!(m.k == x.len() && m.n == size, "invalid {name} geometry");
        let y: Vec<f32> = match &m.w {
            Weights::Dense(w) => w.chunks_exact(m.k).map(|r| infer_cpu::dot(x, r)).collect(),
            Weights::Packed(t, w) => packed::matvec(*t, w, x)?,
            Weights::Resident(slots) => {
                let start = Instant::now();
                let mut y = Vec::with_capacity(m.n);
                for &slot in slots {
                    y.extend(self.device.matvec(slot, x)?);
                }
                self.gpu_ns += start.elapsed().as_nanos();
                y
            }
        };
        ensure!(
            y.len() == size && y.iter().all(|v| v.is_finite()),
            "nonfinite projection"
        );
        Ok(y)
    }
    fn norm(&self, name: &str, x: &[f32]) -> Result<Vec<f32>> {
        let mut w = self.matrix(name)?.at(0)?;
        ensure!(w.len() == x.len(), "bad norm");
        let a = (infer_cpu::dot(x, x) / x.len() as f32 + self.plan.spec.eps)
            .sqrt()
            .recip();
        for (v, u) in w.iter_mut().zip(x) {
            *v *= *u * a;
        }
        Ok(w)
    }
    pub fn logits(&mut self, x: &[f32]) -> Result<Vec<f32>> {
        let a = self.norm("output_norm", x)?;
        self.project(
            if self.plan.spec.tied && !self.weights.contains_key("output") {
                "token_embd"
            } else {
                "output"
            },
            &a,
            self.plan.spec.vocab,
        )
    }
    pub fn ffn(&mut self, l: usize, x: &[f32]) -> Result<Vec<f32>> {
        let a = self.norm(&format!("blk.{l}.ffn_norm"), x)?;
        let width = if l == 0 && !self.plan.split.is_empty() {
            self.plan.split[self.rank + 1] - self.plan.split[self.rank]
        } else {
            self.plan.spec.ffn
        };
        let fused = format!("blk.{l}.ffn_swiglu");
        if self.weights.contains_key(&fused) {
            let up = self.matrix(&fused)?;
            let down = self.matrix(&format!("blk.{l}.ffn_down"))?;
            ensure!(
                up.k == x.len() && up.n == width && down.n == x.len() && down.k == width,
                "invalid FFN shape"
            );
            if let (Weights::Resident(u), Weights::Resident(d)) = (&up.w, &down.w) {
                if u.len() == 1 && d.len() == 1 {
                    let pair = (u[0], d[0]);
                    let start = Instant::now();
                    let y = self.device.gated_down(pair.0, pair.1, &a)?;
                    self.gpu_ns += start.elapsed().as_nanos();
                    ensure!(
                        y.len() == x.len() && y.iter().all(|v| v.is_finite()),
                        "invalid FFN result"
                    );
                    return Ok(y);
                }
            }
            let gate = self.project(&fused, &a, width)?;
            return self.project(&format!("blk.{l}.ffn_down"), &gate, x.len());
        }
        let mut gate = self.project(&format!("blk.{l}.ffn_gate"), &a, width)?;
        let up = self.project(&format!("blk.{l}.ffn_up"), &a, width)?;
        for (g, v) in gate.iter_mut().zip(up) {
            *g = (*g / (1. + (-*g).exp())) * v;
        }
        self.project(&format!("blk.{l}.ffn_down"), &gate, x.len())
    }
    pub fn attention(
        &mut self,
        l: usize,
        x: &mut [f32],
        cache: &mut Cache,
        pos: usize,
    ) -> Result<()> {
        let s = &self.plan.spec;
        let (n, h, kv, base) = (s.dim, s.heads, s.kv, s.base);
        let d = n / h;
        let width = d * kv;
        ensure!(
            x.len() == n && cache.keys.len() == pos * width && pos < s.context,
            "stale cache"
        );
        let a = self.norm(&format!("blk.{l}.attn_norm"), x)?;
        let fused = format!("blk.{l}.attn_qkv");
        let (mut q, mut k, v) = if self.weights.contains_key(&fused) {
            let mut q = self.project(&fused, &a, n + 2 * width)?;
            let v = q.split_off(n + width);
            let k = q.split_off(n);
            (q, k, v)
        } else {
            (
                self.project(&format!("blk.{l}.attn_q"), &a, n)?,
                self.project(&format!("blk.{l}.attn_k"), &a, width)?,
                self.project(&format!("blk.{l}.attn_v"), &a, width)?,
            )
        };
        for j in (0..d).step_by(2) {
            let (s, c) = (pos as f32 * base.powf(-(j as f32) / d as f32)).sin_cos();
            for row in q.chunks_exact_mut(d).chain(k.chunks_exact_mut(d)) {
                (row[j], row[j + 1]) = (row[j] * c - row[j + 1] * s, row[j] * s + row[j + 1] * c);
            }
        }
        cache.keys.extend(k);
        cache.values.extend(v);
        let mut merged = vec![0.; n];
        let mut scores = vec![0.; pos + 1];
        for (i, head) in q.chunks_exact(d).enumerate() {
            let start = i / (h / kv) * d;
            for (t, z) in scores.iter_mut().enumerate() {
                let a = t * width + start;
                *z = infer_cpu::dot(head, &cache.keys[a..a + d]) / (d as f32).sqrt();
            }
            let max = scores.iter().copied().fold(f32::NEG_INFINITY, f32::max);
            for z in &mut scores {
                *z = (*z - max).exp();
            }
            let total = scores.iter().sum::<f32>();
            for (t, z) in scores.iter().enumerate() {
                let a = t * width + start;
                for (dst, val) in merged[i * d..(i + 1) * d]
                    .iter_mut()
                    .zip(&cache.values[a..a + d])
                {
                    *dst += (*z / total) * val;
                }
            }
        }
        let y = self.project(&format!("blk.{l}.attn_output"), &merged, n)?;
        add(x, &y)
    }
}
pub fn add(x: &mut [f32], y: &[f32]) -> Result<()> {
    ensure!(x.len() == y.len(), "wrong residual length");
    for (v, u) in x.iter_mut().zip(y) {
        *v += u;
        ensure!(v.is_finite(), "nonfinite residual");
    }
    Ok(())
}
