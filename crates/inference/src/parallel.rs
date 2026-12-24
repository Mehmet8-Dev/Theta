//! One compute rank, pinned C3 plan and QUIC link per request.
use super::*;
use anyhow::Context;
use infer_model_manager::sharding::Plan;
use infer_transport::MatrixLink;
use std::{collections::BTreeMap, path::Path};

fn selection(index: usize, count: usize) -> Result<String> {
    let value = std::env::var("THETA_BACKEND").unwrap_or_else(|_| "cpu".into());
    if !value.contains(',') {
        return Ok(value);
    }
    let list: Vec<_> = value.split(',').collect();
    ensure!(
        list.len() == count && list.iter().all(|s| !s.is_empty()),
        "expected one backend per rank"
    );
    Ok(list[index].to_owned())
}

const HIDDEN: usize = 64;
const WORKSPACE: usize = 8 << 20;
pub type Observer<'a> = dyn FnMut(usize, &[f32]) -> Result<()> + 'a;

fn validate(ids: &[usize]) -> Result<()> {
    ensure!(
        (1..=128).contains(&ids.len()) && ids.iter().all(|&id| id < 512),
        "invalid prefill tokens"
    );
    Ok(())
}

/// Checkpoints 2*l and 2*l+1 are post-residual attention and MLP outputs.
pub fn reference(model: &Model, ids: &[usize], observe: &mut Observer<'_>) -> Result<Vec<f32>> {
    validate(ids)?;
    forward(model, ids, &mut Cpu::default(), None, &|| false, observe)
}

#[derive(Debug, Clone, Copy)]
pub struct Budget {
    pub weights: usize,
    pub kv: usize,
    pub activations: usize,
    pub workspace: usize,
    pub network: usize,
}
impl Budget {
    pub fn total(self) -> usize {
        self.weights + self.kv + self.activations + self.workspace + self.network
    }
}

struct LayerKv {
    keys: Vec<f32>,
    values: Vec<f32>,
}
impl LayerKv {
    fn allocate(groups: usize, capacity: usize) -> Vec<Self> {
        (0..5)
            .map(|_| Self {
                keys: Vec::with_capacity(groups * 8 * capacity),
                values: Vec::with_capacity(groups * 8 * capacity),
            })
            .collect()
    }
    fn append(&mut self, offset: usize, width: usize, k: &[f32], v: &[f32]) -> Result<()> {
        ensure!(
            self.keys.len() == offset * width && self.values.len() == offset * width,
            "stale KV cursor"
        );
        ensure!(
            k.len() == v.len()
                && k.len() % width == 0
                && self.keys.len() + k.len() <= self.keys.capacity(),
            "KV capacity or shape mismatch"
        );
        self.keys.extend_from_slice(k);
        self.values.extend_from_slice(v);
        Ok(())
    }
}

pub struct Tokens {
    pub ids: Vec<usize>,
    pub stop: Stop,
}

pub struct Rank {
    capacity: usize,
    index: u32,
    count: usize,
    digest: [u8; 32],
    ids: Vec<usize>,
    groups: usize,
    intermediate: usize,
    weights: BTreeMap<String, Vec<f32>>,
    device: infer_device::Device,
    budget: Budget,
}
impl Rank {
    pub fn load(plan: &Plan, index: u32, dir: &Path, ids: &[usize], limit: usize) -> Result<Self> {
        Self::load_for(plan, index, dir, ids, limit, 0)
    }
    pub fn load_for(
        plan: &Plan,
        index: u32,
        dir: &Path,
        ids: &[usize],
        limit: usize,
        max_new: usize,
    ) -> Result<Self> {
        validate(ids)?;
        let capacity = ids.len().saturating_add(max_new).min(128);
        let bytes = plan.bytes(index)?;
        let m = plan.manifest();
        let i = index as usize;
        let count = m.kv_offsets.len() - 1;
        let groups = (m.kv_offsets[i + 1] - m.kv_offsets[i]) as usize;
        let intermediate = (m.ffn_offsets[i + 1] - m.ffn_offsets[i]) as usize;
        let rows = ids.len();
        // Conservative upper bounds for live F32 vectors, including receive
        // slots, scores, SwiGLU, logits and a temporary shard during loading.
        let budget = Budget {
            weights: bytes,
            kv: 5 * 2 * capacity * groups * 8 * 4,
            activations: 4 * (rows * (10 * HIDDEN + 2 * intermediate + capacity) + 512),
            workspace: WORKSPACE + 512 * 64 * 4,
            network: rows * HIDDEN * 4 * if index == 0 { count - 1 } else { 1 },
        };
        ensure!(
            budget.total() <= limit,
            "rank {index} requires {} bytes, limit {limit}",
            budget.total()
        );
        let mut weights = BTreeMap::new();
        for s in m.shards.iter().filter(|s| s.rank == index) {
            weights.insert(s.tensor.clone(), plan.load_weight(index, &s.tensor, dir)?);
        }
        Ok(Self {
            capacity,
            index,
            count,
            digest: plan.digest(),
            ids: ids.to_vec(),
            groups,
            intermediate,
            weights,
            device: infer_device::Device::logged(&selection(index as usize, count)?)?,
            budget,
        })
    }
    pub fn budget(&self) -> Budget {
        self.budget
    }

    fn attention_part(
        &mut self,
        x: &[f32],
        layer: usize,
        cache: &mut LayerKv,
        offset: usize,
    ) -> Result<Vec<f32>> {
        let weights = &self.weights;
        let w = |s: &str| &weights[&format!("blk.{layer}.{s}")];
        let a = norm(&mut self.device, x, w("attn_norm"))?;
        let mut q = project(&mut self.device, &a, w("attn_q"), 64)?;
        let mut k = project(&mut self.device, &a, w("attn_k"), 64)?;
        let v = project(&mut self.device, &a, w("attn_v"), 64)?;
        let width = self.groups * 16;
        rope(&mut self.device, &mut q, width, offset)?;
        rope(&mut self.device, &mut k, width / 2, offset)?;
        cache.append(offset, width / 2, &k, &v)?;
        let local = attend(
            &mut self.device,
            &q,
            &cache.keys,
            &cache.values,
            offset,
            2 * self.groups,
        )?;
        project(&mut self.device, &local, w("attn_output"), width)
    }

    fn mlp_part(&mut self, x: &[f32], layer: usize) -> Result<Vec<f32>> {
        let weights = &self.weights;
        let w = |s: &str| &weights[&format!("blk.{layer}.{s}")];
        let a = norm(&mut self.device, x, w("ffn_norm"))?;
        let mut gate = project(&mut self.device, &a, w("ffn_gate"), 64)?;
        let up = project(&mut self.device, &a, w("ffn_up"), 64)?;
        swiglu(&mut self.device, &mut gate, &up)?;
        project(&mut self.device, &gate, w("ffn_down"), self.intermediate)
    }

    async fn all_reduce(
        &mut self,
        link: &MatrixLink,
        step: u32,
        part: Vec<f32>,
    ) -> Result<Vec<f32>> {
        let shape = [part.len() / HIDDEN, HIDDEN];
        if self.index != 0 {
            link.send(step, shape, &part).await?;
            return link.receive_from(0, step + 1, shape).await;
        }
        let mut sum = vec![0.; part.len()];
        let mut parts = vec![(0, part)];
        for peer in 1..self.count {
            parts.push((peer, link.receive_from(peer, step, shape).await?));
        }
        infer_collectives::reduce_with(Some(&mut self.device), self.count, parts, &mut sum)?;
        link.send(step + 1, shape, &sum).await?;
        Ok(sum)
    }

    fn check_link(&self, link: &MatrixLink) -> Result<()> {
        let p = link.transfer_plan();
        ensure!(
            p.rank == self.index
                && p.peers.len() == self.count
                && p.plan_hash == self.digest
                && infer_transport::required(p)? == self.budget.network as u64,
            "link does not match rank plan"
        );
        Ok(())
    }
    async fn pass(
        &mut self,
        link: &MatrixLink,
        cache: &mut [LayerKv],
        offset: usize,
        observe: &mut Observer<'_>,
    ) -> Result<Option<Vec<f32>>> {
        let rows = self.ids.len();
        ensure!(
            offset + rows <= self.capacity && (offset == 0 || rows == 1),
            "invalid decode cursor"
        );
        let base = 32 * offset as u32;
        let shape = [rows, HIDDEN];
        let mut x = if self.index == 0 {
            let emb = &self.weights["token_embd"];
            let mut data = Vec::with_capacity(self.ids.len() * HIDDEN);
            for &id in &self.ids {
                data.extend_from_slice(&emb[id * HIDDEN..][..HIDDEN]);
            }
            link.send(base + 1, shape, &data).await?;
            data
        } else {
            link.receive_from(0, base + 1, shape).await?
        };

        for phase in 0..10 {
            let part = if phase % 2 == 0 {
                self.attention_part(&x, phase / 2, &mut cache[phase / 2], offset)?
            } else {
                self.mlp_part(&x, phase / 2)?
            };
            let sum = self
                .all_reduce(link, base + 2 + 2 * phase as u32, part)
                .await
                .with_context(|| format!("rank {} phase {phase}", self.index))?;
            ensure!(sum.len() == x.len(), "invalid reduction length");
            add(&mut self.device, &mut x, &sum)?;
            ensure!(
                x.iter().all(|v| v.is_finite()),
                "nonfinite residual at phase {phase}"
            );
            observe(phase, &x)?;
        }
        let result = if self.index == 0 {
            let last = norm(
                &mut self.device,
                &x[x.len() - 64..],
                &self.weights["output_norm"],
            )?;
            Some(project(
                &mut self.device,
                &last,
                &self.weights["output"],
                64,
            )?)
        } else {
            None
        };
        Ok(result)
    }

    async fn finish(self, link: MatrixLink) -> Result<()> {
        link.seal().await?;
        link.verified().await?;
        ensure!(
            self.device.active_bytes() == 0,
            "workspace reservation leaked"
        );
        Ok(())
    }

    pub async fn prefill(
        mut self,
        link: MatrixLink,
        observe: &mut Observer<'_>,
    ) -> Result<Option<Vec<f32>>> {
        self.check_link(&link)?;
        let mut cache = LayerKv::allocate(self.groups, self.capacity);
        let result = self.pass(&link, &mut cache, 0, observe).await?;
        self.finish(link).await?;
        Ok(result)
    }

    /// The cache is scoped to this one link and dropped on any failure.
    /// Progress carries only the KV cursor. No output is returned before sealing.
    pub async fn generate(
        self,
        link: MatrixLink,
        max_new: usize,
        sampling: Sampling,
        progress: impl FnMut(usize) -> Result<()>,
    ) -> Result<Tokens> {
        self.stream(link, max_new, sampling, progress, |_, _| Ok(()))
            .await
    }
    /// Publish only after all peers acknowledge the token. Finish still requires the seal.
    pub async fn stream(
        mut self,
        link: MatrixLink,
        max_new: usize,
        mut sampling: Sampling,
        mut progress: impl FnMut(usize) -> Result<()>,
        mut publish: impl FnMut(usize, usize) -> Result<()>,
    ) -> Result<Tokens> {
        self.check_link(&link)?;
        let count = max_new.min(128 - self.ids.len());
        ensure!(
            self.ids.len() + count == self.capacity,
            "generation budget mismatch"
        );
        let mut cache = LayerKv::allocate(self.groups, self.capacity);
        let mut ids = Vec::with_capacity(count);
        let mut stop = if count < max_new {
            Stop::Context
        } else {
            Stop::Limit
        };
        let mut offset = 0;
        for _ in 0..count {
            let scores = self
                .pass(&link, &mut cache, offset, &mut |_, _| Ok(()))
                .await?;
            offset += self.ids.len();
            ensure!(
                cache
                    .iter()
                    .all(|kv| kv.keys.len() == offset * self.groups * 8
                        && kv.values.len() == kv.keys.len()),
                "inconsistent KV positions"
            );
            let choice = scores
                .map(|y| sampling.sample(&y).map(|t| t as u32))
                .transpose()?;
            progress(offset)?;
            let token = link.agree_token(offset as u32, choice, 512).await? as usize;
            if token == 2 {
                stop = Stop::Eos;
                break;
            }
            publish(ids.len(), token)?;
            ids.push(token);
            self.ids.clear();
            self.ids.push(token);
        }
        self.finish(link).await?;
        Ok(Tokens { ids, stop })
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn kv_rejects_replay_gaps_and_overflow() {
        let mut c = LayerKv::allocate(1, 2);
        let kv = &mut c[0];
        let append = |kv: &mut LayerKv, i| kv.append(i, 8, &[0.; 8], &[0.; 8]);
        append(kv, 0).unwrap();
        assert!(append(kv, 0).is_err());
        assert!(append(kv, 2).is_err());
        append(kv, 1).unwrap();
        assert!(append(kv, 2).is_err());
    }
    #[test]
    fn invalid_sequences_never_enter_prefill() {
        assert!(validate(&[]).is_err());
        assert!(validate(&[512]).is_err());
        assert!(validate(&[1; 129]).is_err());
        assert!(validate(&[511; 128]).is_ok());
    }

    #[test]
    fn uneven_groups_preserve_head_order_and_causality() {
        let q: Vec<_> = (0..192).map(|i| (i % 7) as f32 / 7.).collect();
        let k: Vec<_> = (0..96).map(|i| (i % 11) as f32 / 11.).collect();
        let v: Vec<_> = (0..96).map(|i| i as f32).collect();
        let full = attention(&q, &k, &v, 0);
        for (start, end) in [(0, 1), (1, 4)] {
            let slice = |x: &[f32], width: usize| -> Vec<f32> {
                x.chunks_exact(4 * width)
                    .flat_map(|row| row[start * width..end * width].iter().copied())
                    .collect()
            };
            let local = grouped_attention(
                &slice(&q, 16),
                &slice(&k, 8),
                &slice(&v, 8),
                0,
                2 * (end - start),
            );
            assert_eq!(local, slice(&full, 16));
        }
    }
}
