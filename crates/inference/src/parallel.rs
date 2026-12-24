//! C4: one CPU rank, one pinned C3 plan and one QUIC link per prefill.
use super::*;
use anyhow::Context;
use infer_model_manager::sharding::Plan;
use infer_transport::MatrixLink;
use std::{collections::BTreeMap, path::Path};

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

pub struct Rank {
    index: u32,
    count: usize,
    digest: [u8; 32],
    ids: Vec<usize>,
    groups: usize,
    intermediate: usize,
    weights: BTreeMap<String, Vec<f32>>,
    cpu: Cpu,
    budget: Budget,
}
impl Rank {
    pub fn load(plan: &Plan, index: u32, dir: &Path, ids: &[usize], limit: usize) -> Result<Self> {
        validate(ids)?;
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
            kv: 5 * 2 * rows * groups * 8 * 4,
            activations: 4 * (rows * (10 * HIDDEN + 2 * intermediate + rows) + 512),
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
            index,
            count,
            digest: plan.digest(),
            ids: ids.to_vec(),
            groups,
            intermediate,
            weights,
            cpu: Cpu(infer_tensor::Pool::new(WORKSPACE)),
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
        cache: &mut Vec<(Vec<f32>, Vec<f32>)>,
    ) -> Result<Vec<f32>> {
        let weights = &self.weights;
        let w = |s: &str| &weights[&format!("blk.{layer}.{s}")];
        let a = norm(x, w("attn_norm"));
        let mut q = project(&mut self.cpu, &a, w("attn_q"), 64)?;
        let mut k = project(&mut self.cpu, &a, w("attn_k"), 64)?;
        let v = project(&mut self.cpu, &a, w("attn_v"), 64)?;
        let width = self.groups * 16;
        rope(&mut q, width, 0);
        rope(&mut k, width / 2, 0);
        cache.push((k, v));
        let (k, v) = &cache[layer];
        let local = grouped_attention(&q, k, v, 0, 2 * self.groups);
        project(&mut self.cpu, &local, w("attn_output"), width)
    }

    fn mlp_part(&mut self, x: &[f32], layer: usize) -> Result<Vec<f32>> {
        let weights = &self.weights;
        let w = |s: &str| &weights[&format!("blk.{layer}.{s}")];
        let a = norm(x, w("ffn_norm"));
        let mut gate = project(&mut self.cpu, &a, w("ffn_gate"), 64)?;
        let up = project(&mut self.cpu, &a, w("ffn_up"), 64)?;
        for (g, u) in gate.iter_mut().zip(up) {
            *g = *g / (1. + (-*g).exp()) * u;
        }
        project(&mut self.cpu, &gate, w("ffn_down"), self.intermediate)
    }

    async fn all_reduce(
        &self,
        link: &MatrixLink,
        phase: usize,
        part: Vec<f32>,
    ) -> Result<Vec<f32>> {
        let step = 2 + 2 * phase as u32;
        let shape = [self.ids.len(), HIDDEN];
        if self.index != 0 {
            link.send(step, shape, &part).await?;
            return link.receive_from(0, step + 1, shape).await;
        }
        let mut sum = vec![0.; part.len()];
        let mut parts = vec![(0, part)];
        for peer in 1..self.count {
            parts.push((peer, link.receive_from(peer, step, shape).await?));
        }
        infer_collectives::reduce_into(self.count, parts, &mut sum)?;
        link.send(step + 1, shape, &sum).await?;
        Ok(sum)
    }

    /// Only rank zero owns the vocabulary projection. No partial logits escape
    /// before all ranks have acknowledged the final residual.
    pub async fn prefill(
        mut self,
        link: MatrixLink,
        observe: &mut Observer<'_>,
    ) -> Result<Option<Vec<f32>>> {
        let p = link.transfer_plan();
        ensure!(
            p.rank == self.index
                && p.peers.len() == self.count
                && p.plan_hash == self.digest
                && infer_transport::required(p)? == self.budget.network as u64,
            "link does not match rank plan"
        );
        let shape = [self.ids.len(), HIDDEN];
        let mut x = if self.index == 0 {
            let emb = &self.weights["token_embd"];
            let mut data = Vec::with_capacity(self.ids.len() * HIDDEN);
            for &id in &self.ids {
                data.extend_from_slice(&emb[id * HIDDEN..][..HIDDEN]);
            }
            link.send(1, shape, &data).await?;
            data
        } else {
            link.receive_from(0, 1, shape).await?
        };
        let mut cache = Vec::with_capacity(5);
        for phase in 0..10 {
            let part = if phase % 2 == 0 {
                self.attention_part(&x, phase / 2, &mut cache)?
            } else {
                self.mlp_part(&x, phase / 2)?
            };
            let sum = self
                .all_reduce(&link, phase, part)
                .await
                .with_context(|| format!("rank {} phase {phase}", self.index))?;
            ensure!(sum.len() == x.len(), "invalid reduction length");
            for (v, s) in x.iter_mut().zip(sum) {
                *v += s;
            }
            ensure!(
                x.iter().all(|v| v.is_finite()),
                "nonfinite residual at phase {phase}"
            );
            observe(phase, &x)?;
        }
        let result = if self.index == 0 {
            let last = norm(&x[x.len() - 64..], &self.weights["output_norm"]);
            Some(project(&mut self.cpu, &last, &self.weights["output"], 64)?)
        } else {
            None
        };
        link.seal().await?;
        link.verified().await?;
        ensure!(
            self.cpu.0.usage().active_bytes == 0,
            "workspace reservation leaked"
        );
        Ok(result)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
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
