//! Stories260K placement. A manifest digest must arrive from a trusted plan.
use super::*;
use infer_protocol::model::v1::{DType, Manifest, Shard};
use infer_scheduler::partition::{Profile, weighted};
use prost::Message;
use std::io::Write;
use tempfile::NamedTempFile;

const VERSION: u32 = 1;
const MAX_MANIFEST: usize = 64 * 1024;
const FFN_BYTES: u64 = 5 * 3 * 64 * 4;
const GROUP_BYTES: u64 = 5 * (16 + 8 + 8 + 16) * 64 * 4;
const NORMS: u64 = 5 * 2 * 64 * 4;
const HUB: u64 = (512 * 64 * 2 + 64) * 4;

fn fixed(rank: usize, groups: u32) -> u64 {
    NORMS + GROUP_BYTES * u64::from(groups) + if rank == 0 { HUB } else { 0 }
}

// Four KV heads give only eight possible sets of contiguous boundaries.
// Reserve attention and shared tensors first, then let B5 place the FFN.
fn placement(profiles: &[Profile]) -> Result<(Vec<u32>, Vec<u32>)> {
    ensure!((2..=4).contains(&profiles.len()), "need 2 to 4 ranks");
    ensure!(
        profiles.iter().all(|p| p.compute_ns_per_k > 0),
        "invalid compute cost"
    );
    let mut best = None;
    for mask in 0u32..8 {
        if mask.count_ones() as usize + 1 != profiles.len() {
            continue;
        }
        let mut kv = vec![0];
        kv.extend((1..4).filter(|i| mask & (1 << (i - 1)) != 0));
        kv.push(4);
        let available: Vec<_> = profiles
            .iter()
            .zip(kv.windows(2))
            .enumerate()
            .map(|(i, (p, g))| {
                let groups = g[1] - g[0];
                Profile {
                    slice_bytes: p.slice_bytes.saturating_sub(fixed(i, groups)),
                    // One GQA group has as many matrix elements as 16 FFN units.
                    network_ns: p
                        .network_ns
                        .saturating_add(p.compute_ns_per_k.saturating_mul(16 * u64::from(groups))),
                    ..*p
                }
            })
            .collect();
        let Ok(plan) = weighted(172, 1, FFN_BYTES, &available) else {
            continue;
        };
        // Prefer balanced KV memory when the projected deadlines tie.
        let widest = kv.windows(2).map(|g| g[1] - g[0]).max().unwrap();
        let score = (*plan.finish_ns.iter().max().unwrap(), widest);
        if best.as_ref().is_none_or(|(old, _, _)| score < *old) {
            best = Some((score, kv, plan.offsets));
        }
    }
    let (_, kv, ffn) = best.context("no feasible aligned placement")?;
    Ok((kv, ffn))
}

fn layout(kv: &[u32], ffn: &[u32]) -> Result<Vec<Shard>> {
    ensure!(
        (3..=5).contains(&kv.len()) && kv.len() == ffn.len(),
        "invalid rank count"
    );
    for (offsets, end) in [(kv, 4), (ffn, 172)] {
        ensure!(
            offsets[0] == 0
                && offsets.last() == Some(&end)
                && offsets.windows(2).all(|w| w[0] < w[1]),
            "invalid boundaries"
        );
    }
    let mut out = Vec::new();
    for rank in 0..kv.len() - 1 {
        let (a, b) = (kv[rank], kv[rank + 1]);
        let (u, v) = (ffn[rank], ffn[rank + 1]);
        for (tensor, k, n) in geometry() {
            let (rows, cols) = (n as u32, k as u32);
            let (row_start, row_end, col_start, col_end, block_elements) =
                match tensor.rsplit('.').next().unwrap() {
                    "attn_q" => (16 * a, 16 * b, 0, cols, 16),
                    "attn_k" | "attn_v" => (8 * a, 8 * b, 0, cols, 8),
                    "attn_output" => (0, rows, 16 * a, 16 * b, 16),
                    "ffn_gate" | "ffn_up" => (u, v, 0, cols, 1),
                    "ffn_down" => (0, rows, u, v, 1),
                    "attn_norm" | "ffn_norm" => (0, rows, 0, cols, 1),
                    _ if rank == 0 => (0, rows, 0, cols, 1),
                    _ => continue,
                };
            out.push(Shard {
                tensor,
                rank: rank as u32,
                dtype: DType::DtypeF32 as i32,
                rows,
                cols,
                row_start,
                row_end,
                col_start,
                col_end,
                block_elements,
                sha256: vec![],
            });
        }
    }
    Ok(out)
}

fn size(s: &Shard) -> usize {
    ((s.row_end - s.row_start) * (s.col_end - s.col_start) * 4) as usize
}

fn pack(model: &Model, s: &Shard) -> Result<Vec<u8>> {
    let data = model.weight(&s.tensor)?;
    let mut bytes = Vec::with_capacity(size(s));
    for row in s.row_start..s.row_end {
        let base = row * s.cols;
        for value in &data[(base + s.col_start) as usize..(base + s.col_end) as usize] {
            bytes.extend(value.to_le_bytes());
        }
    }
    Ok(bytes)
}

pub struct Plan(Manifest);
impl Plan {
    pub fn build(model: &Model, profiles: &[Profile]) -> Result<Self> {
        let (kv_offsets, ffn_offsets) = placement(profiles)?;
        let mut shards = layout(&kv_offsets, &ffn_offsets)?;
        for s in &mut shards {
            s.sha256 = Sha256::digest(pack(model, s)?).to_vec();
        }
        let model_sha256 = (0..64)
            .step_by(2)
            .map(|i| u8::from_str_radix(&SHA256[i..i + 2], 16).unwrap())
            .collect();
        Ok(Self(Manifest {
            version: VERSION,
            model_sha256,
            kv_offsets,
            ffn_offsets,
            shards,
        }))
    }
    pub fn manifest(&self) -> &Manifest {
        &self.0
    }
    pub fn encode(&self) -> Vec<u8> {
        self.0.encode_to_vec()
    }
    pub fn digest(&self) -> [u8; 32] {
        Sha256::digest(self.encode()).into()
    }

    pub fn decode(bytes: &[u8], trusted: [u8; 32]) -> Result<Self> {
        ensure!(
            bytes.len() <= MAX_MANIFEST && Sha256::digest(bytes)[..] == trusted,
            "manifest digest mismatch"
        );
        let m = Manifest::decode(bytes)?;
        ensure!(m.version == VERSION, "unsupported manifest version");
        ensure!(
            m.model_sha256.len() == 32 && hex(&m.model_sha256) == SHA256,
            "wrong model"
        );
        let mut expected = layout(&m.kv_offsets, &m.ffn_offsets)?;
        ensure!(m.shards.len() == expected.len(), "missing or extra shards");
        for (s, e) in m.shards.iter().zip(&mut expected) {
            ensure!(s.sha256.len() == 32, "invalid shard digest");
            e.sha256.clone_from(&s.sha256);
            ensure!(s == e, "unexpected shard geometry");
        }
        ensure!(m.encode_to_vec() == bytes, "noncanonical manifest");
        Ok(Self(m))
    }
    pub fn bytes(&self, rank: u32) -> Result<usize> {
        ensure!(
            (rank as usize) < self.0.kv_offsets.len() - 1,
            "unknown rank"
        );
        Ok(self
            .0
            .shards
            .iter()
            .filter(|s| s.rank == rank)
            .map(size)
            .sum())
    }
    pub fn payload(&self, model: &Model, index: usize) -> Result<Vec<u8>> {
        let s = self.0.shards.get(index).context("unknown shard")?;
        let data = pack(model, s)?;
        verify(s, &data)?;
        Ok(data)
    }

    /// Revalidate at consumption time, even after successful staging.
    pub fn load_weight(&self, rank: u32, tensor: &str, dir: &Path) -> Result<Vec<f32>> {
        let shard = self
            .0
            .shards
            .iter()
            .find(|s| s.rank == rank && s.tensor == tensor)
            .context("tensor outside rank")?;
        let file = File::open(dir.join(hex(&shard.sha256)))?;
        let data = read_verified(shard, file)?;
        Ok(data
            .chunks_exact(4)
            .map(|b| f32::from_le_bytes(b.try_into().unwrap()))
            .collect())
    }

    /// Request only missing shards. Cache entries are immutable content-addressed
    /// payloads. A damaged entry fails closed before the rank can become ready.
    pub fn stage(
        &self,
        rank: u32,
        budget: usize,
        dir: &Path,
        mut fetch: impl FnMut(usize, usize) -> Result<Vec<u8>>,
    ) -> Result<usize> {
        ensure!(self.bytes(rank)? <= budget, "weight budget exceeded");
        std::fs::create_dir_all(dir)?;
        let mut transferred = 0;
        for (index, s) in self
            .0
            .shards
            .iter()
            .enumerate()
            .filter(|(_, s)| s.rank == rank)
        {
            let path = dir.join(hex(&s.sha256));
            match File::open(&path) {
                Ok(file) => {
                    read_verified(s, file)?;
                }
                Err(e) if e.kind() == std::io::ErrorKind::NotFound => {
                    let data = fetch(index, size(s))?;
                    verify(s, &data)?;
                    let mut tmp = NamedTempFile::new_in(dir)?;
                    tmp.write_all(&data)?;
                    tmp.as_file().sync_all()?;
                    tmp.persist(path)?;
                    transferred += data.len();
                }
                Err(e) => return Err(e.into()),
            }
        }
        Ok(transferred)
    }
}
fn hex(bytes: &[u8]) -> String {
    use std::fmt::Write;
    bytes.iter().fold(String::new(), |mut out, b| {
        write!(out, "{b:02x}").unwrap();
        out
    })
}
fn verify(s: &Shard, data: &[u8]) -> Result<()> {
    ensure!(
        data.len() == size(s) && Sha256::digest(data)[..] == s.sha256,
        "bad shard {} rank {}",
        s.tensor,
        s.rank
    );
    Ok(())
}

fn read_verified(s: &Shard, file: File) -> Result<Vec<u8>> {
    let mut data = Vec::new();
    file.take(size(s) as u64 + 1).read_to_end(&mut data)?;
    verify(s, &data)?;
    Ok(data)
}

#[cfg(test)]
mod tests {
    use super::*;
    fn profile(bytes: u64) -> Profile {
        Profile {
            compute_ns_per_k: 1,
            network_ns: 0,
            slice_bytes: bytes,
        }
    }
    fn fixture() -> Model {
        let weights = geometry()
            .into_iter()
            .enumerate()
            .map(|(i, (name, k, n))| {
                (
                    name,
                    (0..k * n).map(|v| (v + i as u64 * 40000) as f32).collect(),
                )
            })
            .collect();
        Model {
            weights,
            tokens: vec![],
            scores: vec![],
        }
    }
    #[test]
    fn honors_memory_and_group_alignment() {
        let p = profile(2 << 20);
        assert_eq!(
            placement(&[p, p]).unwrap(),
            (vec![0, 2, 4], vec![0, 86, 172])
        );
        assert!(placement(&[p; 5]).is_err());
        assert!(placement(&[profile(300000), p]).is_err());
        assert!(placement(&[profile(500000); 2]).is_err());
        assert!(
            placement(&[
                Profile {
                    compute_ns_per_k: 0,
                    ..p
                },
                p
            ])
            .is_err()
        );
        let (kv, ffn) = placement(&[
            Profile {
                compute_ns_per_k: 3,
                ..p
            },
            p,
        ])
        .unwrap();
        assert!(kv[1] * 16 + ffn[1] < 118);
        let plan = Plan::build(&fixture(), &[profile(700000), profile(500000)]).unwrap();
        assert!(plan.bytes(0).unwrap() <= 700000 && plan.bytes(1).unwrap() <= 500000);
    }
    #[test]
    fn rejects_stale_and_malformed_manifests() {
        let p = Plan::build(&fixture(), &[profile(2 << 20); 2]).unwrap();
        assert!(Plan::decode(&p.encode(), [0; 32]).is_err());
        let bad = |edit: fn(&mut Manifest)| {
            let mut m = p.0.clone();
            edit(&mut m);
            let b = m.encode_to_vec();
            assert!(Plan::decode(&b, Sha256::digest(&b).into()).is_err());
        };
        bad(|m| m.version += 1);
        bad(|m| m.model_sha256[0] ^= 1);
        bad(|m| m.kv_offsets[1] = 4);
        bad(|m| m.ffn_offsets[1] = u32::MAX);
        bad(|m| m.shards[0].rank = 2);
        bad(|m| m.shards[2].dtype = 0);
        bad(|m| m.shards[3].block_elements = 1);
        bad(|m| m.shards[4].row_start += 1);
        bad(|m| {
            m.shards.pop();
        });
        bad(|m| m.shards[0].sha256.clear());
    }
    #[test]
    fn every_element_survives_rank_local_storage() -> Result<()> {
        let model = fixture();
        for count in 2..=4 {
            let plan = Plan::build(&model, &vec![profile(2 << 20); count])?;
            let decoded = Plan::decode(&plan.encode(), plan.digest())?;
            let tmp = tempfile::tempdir()?;
            for rank in 0..count as u32 {
                let dir = tmp.path().join(rank.to_string());
                let budget = plan.bytes(rank)?;
                assert!(
                    decoded
                        .stage(rank, budget - 1, &dir, |_, _| panic!())
                        .is_err()
                );
                assert_eq!(
                    decoded.stage(rank, budget, &dir, |i, _| plan.payload(&model, i))?,
                    budget
                );
                assert_eq!(decoded.stage(rank, budget, &dir, |_, _| panic!())?, 0);
            }
            for (name, original) in &model.weights {
                let mut seen = vec![0; original.len()];
                for s in decoded.0.shards.iter().filter(|s| s.tensor == *name) {
                    let part =
                        decoded.load_weight(s.rank, name, &tmp.path().join(s.rank.to_string()))?;
                    let mut it = part.into_iter();
                    for row in s.row_start..s.row_end {
                        for col in s.col_start..s.col_end {
                            let i = (row * s.cols + col) as usize;
                            assert_eq!(it.next(), Some(original[i]));
                            seen[i] += 1;
                        }
                    }
                    assert!(it.next().is_none());
                }
                let copies = if name.starts_with("blk.") && name.ends_with("_norm") {
                    count
                } else {
                    1
                };
                assert!(seen.iter().all(|&n| n == copies), "{name}");
            }
        }
        Ok(())
    }
    #[test]
    fn rejects_damage_before_publish_and_on_reuse() -> Result<()> {
        let model = fixture();
        let plan = Plan::build(&model, &[profile(2 << 20); 2])?;
        let tmp = tempfile::tempdir()?;
        let dir = tmp.path();
        assert!(
            plan.stage(0, 2 << 20, dir, |_, size| Ok(vec![1; size]))
                .is_err()
        );
        assert_eq!(dir.read_dir()?.count(), 0);
        plan.stage(0, 2 << 20, dir, |i, _| plan.payload(&model, i))?;
        let s = &plan.0.shards[0];
        std::fs::write(dir.join(hex(&s.sha256)), [0; 4])?;
        assert!(plan.stage(0, 2 << 20, dir, |_, _| panic!()).is_err());
        assert!(plan.load_weight(0, &s.tensor, dir).is_err());
        assert!(plan.load_weight(1, "output", dir).is_err());
        Ok(())
    }
}
