//! Strict GGUF v3 profile for the single C1 fixture. No untrusted shape allocations.
use anyhow::{Context, Result, ensure};
use sha2::{Digest, Sha256};
use std::{collections::BTreeMap, fs::File, io::Read, path::Path};

const SIZE: usize = 1_185_376;
pub const SHA256: &str = "270cba1bd5109f42d03350f60406024560464db173c0e387d91f0426d3bd256d";

pub mod sharding;
mod tokenizer;
fn geometry() -> Vec<(String, u64, u64)> {
    let mut expected = vec![
        ("token_embd".to_owned(), 64, 512),
        ("output_norm".to_owned(), 64, 1),
        ("output".to_owned(), 64, 512),
    ];
    for i in 0..5 {
        for (name, k, n) in [
            ("attn_q", 64, 64),
            ("attn_k", 64, 32),
            ("attn_v", 64, 32),
            ("attn_output", 64, 64),
            ("attn_norm", 64, 1),
            ("ffn_gate", 64, 172),
            ("ffn_down", 172, 64),
            ("ffn_up", 64, 172),
            ("ffn_norm", 64, 1),
        ] {
            expected.push((format!("blk.{i}.{name}"), k, n));
        }
    }
    expected
}

struct Reader<'a>(&'a [u8]);
impl<'a> Reader<'a> {
    fn take(&mut self, n: usize) -> Result<&'a [u8]> {
        let (data, rest) = self.0.split_at_checked(n).context("truncated GGUF")?;
        self.0 = rest;
        Ok(data)
    }
    fn word(&mut self) -> Result<u32> {
        Ok(u32::from_le_bytes(self.take(4)?.try_into()?))
    }
    fn long(&mut self) -> Result<u64> {
        Ok(u64::from_le_bytes(self.take(8)?.try_into()?))
    }
    fn string(&mut self) -> Result<&'a str> {
        let n = self.long()?.try_into()?;
        Ok(std::str::from_utf8(self.take(n)?)?)
    }
    fn key(&mut self, name: &str, kind: u32) -> Result<()> {
        ensure!(
            self.string()? == name && self.word()? == kind,
            "expected {name} with type {kind}"
        );
        Ok(())
    }
}

pub struct Model {
    weights: BTreeMap<String, Vec<f32>>,
    tokens: Vec<String>,
    scores: Vec<f32>,
}

impl Model {
    pub fn load(path: impl AsRef<Path>) -> Result<Self> {
        let mut data = Vec::new();
        File::open(path)?
            .take(SIZE as u64 + 1)
            .read_to_end(&mut data)?;
        Self::parse(&data)
    }
    pub fn token(&self, id: usize) -> Option<&str> {
        self.tokens.get(id).map(String::as_str)
    }
    pub fn weight(&self, name: &str) -> Result<&[f32]> {
        self.weights
            .get(name)
            .map(Vec::as_slice)
            .with_context(|| format!("unknown tensor {name}"))
    }
    fn parse(data: &[u8]) -> Result<Self> {
        ensure!(data.len() == SIZE, "wrong Stories260K file length");
        let mut r = Reader(data);
        ensure!(
            r.take(4)? == b"GGUF" && r.word()? == 3 && r.long()? == 48 && r.long()? == 19,
            "invalid GGUF v3 header"
        );
        let mut tokens = Vec::new();
        let mut scores = Vec::new();
        for (suffix, kind) in [("tokens", 8), ("scores", 6), ("token_type", 5)] {
            r.key(&format!("tokenizer.ggml.{suffix}"), 9)?;
            ensure!(
                r.word()? == kind && r.long()? == 512,
                "invalid tokenizer array"
            );
            for _ in 0..512 {
                match kind {
                    8 => tokens.push(r.string()?.to_owned()),
                    6 => {
                        let score = f32::from_bits(r.word()?);
                        ensure!(score.is_finite(), "invalid score");
                        scores.push(score);
                    }
                    _ => ensure!((1..=6).contains(&r.word()?), "invalid token type"),
                }
            }
        }
        ensure!(
            tokens[..3] == ["<unk>", "<s>", "</s>"],
            "invalid special tokens"
        );
        for key in [
            "tokenizer.ggml.model",
            "general.architecture",
            "general.name",
        ] {
            r.key(key, 8)?;
            ensure!(r.string()? == "llama", "unsupported {key}");
        }
        for (key, value) in [
            ("tokenizer.ggml.unknown_token_id", 0),
            ("tokenizer.ggml.bos_token_id", 1),
            ("tokenizer.ggml.eos_token_id", 2),
            ("tokenizer.ggml.seperator_token_id", u32::MAX),
            ("tokenizer.ggml.padding_token_id", u32::MAX),
            ("llama.context_length", 2048),
            ("llama.embedding_length", 64),
            ("llama.feed_forward_length", 172),
            ("llama.attention.head_count", 8),
            ("llama.attention.head_count_kv", 4),
            ("llama.block_count", 5),
            ("llama.rope.dimension_count", 8),
        ] {
            r.key(key, 4)?;
            ensure!(r.word()? == value, "invalid {key}");
        }
        r.key("llama.attention.layer_norm_rms_epsilon", 6)?;
        ensure!(r.word()? == 1e-5f32.to_bits(), "invalid epsilon");
        let expected = geometry();
        let mut offset = 0;
        for (name, k, n) in &expected {
            r.key(&format!("{name}.weight"), if *n == 1 { 1 } else { 2 })?;
            ensure!(
                r.long()? == *k && (*n == 1 || r.long()? == *n),
                "invalid shape {name}"
            );
            ensure!(r.word()? == 0, "expected F32 {name}");
            ensure!(r.long()? == offset, "invalid tensor offset {name}");
            offset += 4 * k * n;
        }
        let start = (data.len() - r.0.len()).next_multiple_of(32);
        ensure!(
            start + offset as usize == data.len(),
            "invalid tensor extent"
        );
        ensure!(
            format!("{:x}", Sha256::digest(data)) == SHA256,
            "model SHA-256 mismatch"
        );
        let mut r = Reader(&data[start..]);
        let mut weights = BTreeMap::new();
        for (name, k, n) in expected {
            let values = r
                .take((4 * k * n) as usize)?
                .chunks_exact(4)
                .map(|b| f32::from_le_bytes(b.try_into().unwrap()))
                .collect::<Vec<_>>();
            ensure!(values.iter().all(|x| x.is_finite()), "nonfinite weight");
            weights.insert(name, values);
        }
        Ok(Self {
            weights,
            tokens,
            scores,
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn rejects_missing_truncated_and_invalid_header() {
        assert!(Model::load("missing-c1.gguf").is_err());
        assert!(Model::parse(b"GGUF").is_err());
        assert!(Model::parse(&vec![0; SIZE]).is_err());
    }
    #[test]
    fn untrusted_lengths_cannot_overrun_input() {
        assert!(Reader(&u64::MAX.to_le_bytes()).string().is_err());
    }
}
