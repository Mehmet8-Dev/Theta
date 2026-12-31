//! Private on-host KV handoff. Each immutable layer file has a receipt from
//! the prefill group. Decode admits only complete, identity-bound F32 rows.
use super::{Cache, Stage};
use anyhow::{Context, Result, ensure};
use serde::Deserialize;
use sha2::{Digest, Sha256};
use std::{
    fs::{File, OpenOptions, rename},
    io::{BufReader, BufWriter, Read, Write},
    path::PathBuf,
};

#[derive(Clone, Copy, Deserialize, PartialEq, Eq)]
#[serde(rename_all = "snake_case")]
pub(super) enum Role {
    Prefill,
    Decode,
}

#[derive(Deserialize)]
pub(super) struct Config {
    pub directory: PathBuf,
    pub model: String,
    pub role: Role,
}

#[derive(Deserialize)]
#[serde(tag = "mode", rename_all = "snake_case")]
pub(super) enum Transfer {
    Export {
        id: String,
    },
    Import {
        id: String,
        source: String,
        layers: Vec<String>,
    },
}

fn digest<const N: usize>(s: &str) -> Result<[u8; N]> {
    let mut bytes = [0; N];
    hex::decode_to_slice(s, &mut bytes).context("invalid KV handoff identity")?;
    Ok(bytes)
}

impl Config {
    pub fn validate(&self) -> Result<()> {
        digest::<32>(&self.model)?;
        ensure!(
            self.directory.is_absolute() && self.directory.is_dir(),
            "missing private KV directory"
        );
        Ok(())
    }

    fn path(&self, id: &str) -> Result<PathBuf> {
        digest::<16>(id)?;
        Ok(self.directory.join(id))
    }
}

struct Snapshot {
    directory: PathBuf,
    identity: Vec<u8>,
    count: usize,
    width: usize,
}

impl Snapshot {
    fn new(stage: &Stage, id: &str, source: &str, tokens: &[usize], seed: usize) -> Result<Self> {
        let config = stage
            .plan
            .handoff
            .as_ref()
            .context("KV handoff is disabled")?;
        let spec = &stage.plan.spec;
        ensure!(
            !tokens.is_empty() && tokens.len() < spec.context,
            "invalid committed KV position"
        );
        let token_hash = tokens.iter().fold(Sha256::new(), |hash, &t| {
            hash.chain_update((t as u32).to_le_bytes())
        });
        let width = spec.kv * (spec.dim / spec.heads);
        let mut identity = b"THKV\x01F32".to_vec();
        identity.extend(digest::<16>(id)?);
        identity.extend(digest::<32>(&config.model)?);
        identity.extend(digest::<32>(source)?);
        identity.extend(token_hash.finalize());
        for value in [tokens.len(), seed, spec.context, spec.heads, spec.kv, width] {
            identity.extend((value as u32).to_le_bytes());
        }
        Ok(Self {
            directory: config.path(id)?,
            identity,
            count: tokens.len(),
            width,
        })
    }

    fn header(&self, layer: usize) -> Vec<u8> {
        let mut header = self.identity.clone();
        header.extend((layer as u32).to_le_bytes());
        header
    }

    fn filename(&self, layer: usize) -> PathBuf {
        self.directory.join(format!("{layer}.kv"))
    }

    fn write(&self, layer: usize, cache: &Cache) -> Result<(usize, String)> {
        let path = self.filename(layer);
        let temp = path.with_extension("tmp");
        let mut out = BufWriter::new(
            OpenOptions::new()
                .create_new(true)
                .write(true)
                .open(&temp)?,
        );
        let mut hash = Sha256::new();
        let mut append = |bytes: &[u8]| -> Result<()> {
            out.write_all(bytes)?;
            hash.update(bytes);
            Ok(())
        };
        append(&self.header(layer))?;
        for page in cache.share_prefix(self.count)? {
            for values in [page.key(), page.value()] {
                ensure!(values.len() == self.width, "invalid KV page width");
                #[cfg(target_endian = "little")]
                append(bytemuck::cast_slice(values))?;
                #[cfg(target_endian = "big")]
                for value in values {
                    append(&value.to_le_bytes())?;
                }
            }
        }
        out.flush()?;
        rename(temp, path)?;
        Ok((layer, hex::encode(hash.finalize())))
    }

    fn read(
        &self,
        layer: usize,
        expected: &str,
        pool: &super::pages::Pool,
        cache: &mut Cache,
    ) -> Result<()> {
        let expected = digest::<32>(expected)?;
        let header = self.header(layer);
        let file = File::open(self.filename(layer))?;
        ensure!(
            file.metadata()?.len() == (header.len() + self.count * self.width * 8) as u64,
            "truncated or extended KV layer"
        );
        let mut input = BufReader::new(file);
        let mut hash = Sha256::new();
        let mut read = |bytes: &mut [u8]| -> Result<()> {
            input.read_exact(bytes)?;
            hash.update(bytes);
            Ok(())
        };
        let mut actual = vec![0; header.len()];
        read(&mut actual)?;
        ensure!(
            actual == header,
            "KV layer belongs to another model, plan or sequence"
        );
        let mut values = vec![0_f32; self.width * 2];
        let mut pages = Vec::new();
        pages.try_reserve_exact(self.count)?;
        for _ in 0..self.count {
            read(bytemuck::cast_slice_mut(&mut values))?;
            #[cfg(target_endian = "big")]
            values
                .iter_mut()
                .for_each(|v| *v = f32::from_bits(u32::from_le(v.to_bits())));
            ensure!(values.iter().all(|v| v.is_finite()), "nonfinite KV row");
            pages.push(pool.write(&values[..self.width], &values[self.width..])?);
        }
        let actual: [u8; 32] = hash.finalize().into();
        ensure!(actual == expected, "KV layer checksum mismatch");
        cache.restore_prefix(pages);
        Ok(())
    }
}

impl Stage {
    pub fn export_kv(
        &self,
        id: &str,
        source: &str,
        input: &[usize],
        seed: usize,
        caches: &[Cache],
    ) -> Result<Vec<(usize, String)>> {
        let snapshot = Snapshot::new(self, id, source, input, seed)?;
        (self.plan.cuts[self.rank]..self.plan.cuts[self.rank + 1])
            .map(|layer| snapshot.write(layer, &caches[layer]))
            .collect()
    }

    pub fn import_kv(
        &self,
        id: &str,
        source: &str,
        layers: &[String],
        input: &[usize],
        caches: &mut [Cache],
    ) -> Result<usize> {
        ensure!(
            layers.len() == self.plan.spec.layers,
            "incomplete KV receipt"
        );
        let (&seed, tokens) = input.split_last().context("missing decode seed")?;
        let snapshot = Snapshot::new(self, id, source, tokens, seed)?;
        for layer in self.plan.cuts[self.rank]..self.plan.cuts[self.rank + 1] {
            snapshot.read(layer, &layers[layer], &self.host_pool, &mut caches[layer])?;
        }
        Ok(tokens.len())
    }
}
