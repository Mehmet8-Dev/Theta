//! Host pages are exclusive leases. Moving a cache into a worker transfers
//! ownership of its rows without copying or exposing a reusable raw index.
use anyhow::{Context, Result, ensure};
use infer_backend::PageStats;
use std::sync::{Arc, Mutex};

struct State {
    free: Vec<Storage>,
    max: usize,
    width: usize,
    stats: PageStats,
}
struct Storage {
    generation: u64,
    data: Box<[f32]>,
}
#[derive(Clone)]
pub struct Pool(Arc<Mutex<State>>);
pub struct Page {
    storage: Storage,
    owner: Pool,
}
impl Pool {
    pub fn new(bytes: usize, width: usize) -> Self {
        Self(Arc::new(Mutex::new(State {
            free: vec![],
            max: bytes / (width * 8),
            width,
            stats: Default::default(),
        })))
    }
    pub fn stats(&self) -> PageStats {
        self.0.lock().unwrap().stats
    }
    pub fn trim(&self) {
        self.0.lock().unwrap().free = vec![];
    }
    pub(super) fn prepare(&self, reserved: usize) -> Result<()> {
        let mut state = self.0.lock().unwrap();
        ensure!(
            reserved <= state.max,
            "host KV budget exhausted at admission"
        );
        let needed = reserved.saturating_sub(state.stats.live as usize + state.free.len());
        state.free.try_reserve_exact(needed)?;
        let width = state.width;
        for _ in 0..needed {
            state.free.push(Storage {
                generation: 0,
                data: vec![0.; 2 * width].into_boxed_slice(),
            });
        }
        Ok(())
    }
    pub fn write(&self, key: &[f32], value: &[f32]) -> Result<Page> {
        let start = std::time::Instant::now();
        let mut state = self.0.lock().unwrap();
        let width = state.width;
        ensure!(
            key.len() == width && value.len() == width,
            "wrong KV page geometry"
        );
        ensure!(
            state.stats.live < state.max as u64,
            "host KV budget exhausted"
        );
        let mut storage = state.free.pop().unwrap_or_else(|| Storage {
            generation: 0,
            data: vec![0.; 2 * width].into_boxed_slice(),
        });
        storage.generation = storage
            .generation
            .checked_add(1)
            .context("host page generation overflow")?;
        storage.data[..width].copy_from_slice(key);
        storage.data[width..].copy_from_slice(value);
        state.stats.live += 1;
        state.stats.peak = state.stats.peak.max(state.stats.live);
        state.stats.allocations += 1;
        state.stats.reused += u64::from(storage.generation > 1);
        state.stats.alloc_ns += start.elapsed().as_nanos() as u64;
        Ok(Page {
            storage,
            owner: self.clone(),
        })
    }
}
impl Page {
    pub fn key(&self) -> &[f32] {
        let data = &self.storage.data;
        &data[..data.len() / 2]
    }
    pub fn value(&self) -> &[f32] {
        let data = &self.storage.data;
        &data[data.len() / 2..]
    }
}
impl Drop for Page {
    fn drop(&mut self) {
        let mut state = self.owner.0.lock().unwrap();
        state.stats.live -= 1;
        state.free.push(Storage {
            generation: self.storage.generation,
            data: std::mem::take(&mut self.storage.data),
        });
    }
}
#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn rollback_reuses_only_returned_pages() -> Result<()> {
        let pool = Pool::new(32, 2);
        let mut history = vec![
            pool.write(&[1.; 2], &[2.; 2])?,
            pool.write(&[3.; 2], &[4.; 2])?,
        ];
        assert!(pool.write(&[0.; 2], &[0.; 2]).is_err());
        history.truncate(1);
        let next = pool.write(&[5.; 2], &[6.; 2])?;
        assert_eq!(next.storage.generation, 2);
        assert_eq!(next.value(), [6.; 2]);
        assert_eq!(history[0].key(), [1.; 2]);
        drop((history, next));
        assert_eq!(pool.stats().live, 0);
        assert_eq!(pool.stats().reused, 1);
        Ok(())
    }
}
