//! Host KV rows are immutable leases. Independent histories can share a
//! prefix, then append their own pages without changing the shared rows.
use anyhow::{Context, Result, ensure};
use infer_backend::PageStats;
use std::sync::{Arc, Mutex};

struct State {
    free: Vec<Arc<Storage>>,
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
#[derive(Clone)]
pub struct Page {
    storage: Option<Arc<Storage>>,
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
    fn allocate(width: usize) -> Result<Arc<Storage>> {
        let len = width.checked_mul(2).context("host KV page size overflow")?;
        let mut values = Vec::new();
        values
            .try_reserve_exact(len)
            .context("allocate host KV page")?;
        values.resize(len, 0.);
        Ok(Arc::new(Storage {
            generation: 0,
            data: values.into_boxed_slice(),
        }))
    }

    pub(super) fn prepare(&self, reserved: usize) -> Result<()> {
        let mut state = self.0.lock().unwrap();
        ensure!(
            reserved <= state.max,
            "host KV budget exhausted at admission"
        );
        let needed = reserved.saturating_sub(state.stats.live as usize + state.free.len());
        state.free.try_reserve_exact(needed)?;
        let mut allocated = Vec::new();
        allocated.try_reserve_exact(needed)?;
        for _ in 0..needed {
            allocated.push(Self::allocate(state.width)?);
        }
        state.free.extend(allocated);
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
        let mut allocation = match state.free.pop() {
            Some(page) => page,
            None => Self::allocate(width)?,
        };
        let storage = Arc::get_mut(&mut allocation).context("shared KV page in free pool")?;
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
            storage: Some(allocation),
            owner: self.clone(),
        })
    }
}
impl Page {
    pub fn key(&self) -> &[f32] {
        let data = &self.storage.as_ref().unwrap().data;
        &data[..data.len() / 2]
    }
    pub fn value(&self) -> &[f32] {
        let data = &self.storage.as_ref().unwrap().data;
        &data[data.len() / 2..]
    }
}
impl Drop for Page {
    fn drop(&mut self) {
        let mut state = self.owner.0.lock().unwrap();
        let allocation = self.storage.take().unwrap();
        // Drop references under the same lock so exactly one owner observes
        // the last lease, even when workers discard branches concurrently.
        if Arc::strong_count(&allocation) == 1 {
            state.stats.live -= 1;
            state.free.push(allocation);
        }
    }
}
#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn a_shared_page_returns_to_the_pool_only_after_both_branches_drop() -> Result<()> {
        let pool = Pool::new(32, 2);
        let left = pool.write(&[1., 2.], &[3., 4.])?;
        let right = left.clone();
        let branch_tail = pool.write(&[5., 6.], &[7., 8.])?;
        drop(left);
        assert_eq!(pool.stats().live, 2);
        assert!(pool.write(&[0.; 2], &[0.; 2]).is_err());
        drop(branch_tail);
        let rewritten_tail = pool.write(&[9.; 2], &[10.; 2])?;
        assert_eq!(right.key(), [1., 2.]);
        assert_eq!(right.value(), [3., 4.]);
        drop((right, rewritten_tail));
        assert_eq!(pool.stats().live, 0);
        Ok(())
    }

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
        assert_eq!(next.storage.as_ref().unwrap().generation, 2);
        assert_eq!(next.value(), [6.; 2]);
        assert_eq!(history[0].key(), [1.; 2]);
        drop((history, next));
        assert_eq!(pool.stats().live, 0);
        assert_eq!(pool.stats().reused, 1);
        Ok(())
    }
}
