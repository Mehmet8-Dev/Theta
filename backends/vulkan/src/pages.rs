//! A physical page holds one token's K and V rows. The page table, rather
//! than the host sequence, owns the rows until the last GPU reader drops it.
use super::pool::Lease;
use anyhow::{Context, Result, ensure};
use std::cell::RefCell;
use std::collections::HashMap;
use std::sync::{Arc, Mutex, Weak};
use wgpu::BufferUsages as Usage;

#[derive(Default)]
pub(super) struct Banks {
    pub context: usize,
    layers: RefCell<HashMap<usize, Weak<Bank>>>,
    stats: Arc<Mutex<infer_backend::PageStats>>,
}
struct Bank {
    storage: Lease,
    slots: Mutex<Slots>,
    stats: Arc<Mutex<infer_backend::PageStats>>,
}
struct Slots {
    free: Vec<usize>,
    generation: Vec<u64>,
}
impl Slots {
    fn new(count: usize) -> Self {
        Self {
            free: (0..count).rev().collect(),
            generation: vec![0; count],
        }
    }
    fn take(&mut self) -> Result<(usize, u64)> {
        let i = *self.free.last().context("KV pages exhausted")?;
        self.generation[i] = self.generation[i]
            .checked_add(1)
            .context("KV generation overflow")?;
        self.free.pop();
        Ok((i, self.generation[i]))
    }
    fn release(&mut self, (i, g): (usize, u64)) {
        assert_eq!(self.generation[i], g);
        self.free.push(i);
    }
}
pub(super) struct Table {
    bank: Arc<Bank>,
    owned: Mutex<Vec<(usize, u64)>>,
}
impl Banks {
    pub fn stats(&self) -> infer_backend::PageStats {
        *self.stats.lock().unwrap()
    }
    pub fn open(
        &self,
        gpu: &super::Vulkan,
        layer: usize,
        width: usize,
        capacity: usize,
    ) -> Result<Arc<Table>> {
        let bytes = width * 8;
        let shared = (1..=2048).contains(&self.context)
            && self.context <= gpu.device.limits().max_storage_buffer_binding_size as usize / bytes;
        let count = if shared { self.context } else { capacity };
        ensure!(capacity <= count, "sequence exceeds KV context");
        let mut layers = self.layers.borrow_mut();
        let existing = layers.get(&layer).and_then(Weak::upgrade);
        let bank = if let Some(bank) = existing {
            ensure!(
                bank.storage.buffer.size() == (count * bytes) as u64,
                "incompatible KV layer"
            );
            bank
        } else {
            let bank = Arc::new(Bank {
                storage: gpu.kv_pool.acquire(
                    &gpu.device,
                    (count * bytes) as u64,
                    Usage::STORAGE,
                )?,
                slots: Mutex::new(Slots::new(count)),
                stats: self.stats.clone(),
            });
            if shared {
                layers.insert(layer, Arc::downgrade(&bank));
            }
            bank
        };
        Ok(Arc::new(Table {
            bank,
            owned: Mutex::new(Vec::new()),
        }))
    }
}
impl Table {
    pub fn buffer(&self) -> &wgpu::Buffer {
        &self.bank.storage.buffer
    }
    pub fn map(&self, pos: usize) -> Result<Option<u32>> {
        let start = std::time::Instant::now();
        let mut owned = self.owned.lock().unwrap();
        if pos < owned.len() {
            return Ok(None);
        }
        ensure!(pos == owned.len(), "KV page gap");
        let page = self.bank.slots.lock().unwrap().take()?;
        owned.push(page);
        let mut stats = self.bank.stats.lock().unwrap();
        stats.live += 1;
        stats.peak = stats.peak.max(stats.live);
        stats.allocations += 1;
        stats.reused += u64::from(page.1 > 1);
        stats.alloc_ns += start.elapsed().as_nanos() as u64;
        Ok(Some(page.0 as u32))
    }
}
impl Drop for Table {
    fn drop(&mut self) {
        let mut slots = self.bank.slots.lock().unwrap();
        let pages = self.owned.get_mut().unwrap();
        self.bank.stats.lock().unwrap().live -= pages.len() as u64;
        for page in pages.drain(..) {
            slots.release(page);
        }
    }
}
#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn pages_recycle_with_fresh_generations() {
        let mut slots = Slots::new(2);
        let first = slots.take().unwrap();
        let second = slots.take().unwrap();
        assert!(slots.take().is_err());
        slots.release(first);
        let replacement = slots.take().unwrap();
        assert_eq!(replacement.0, first.0);
        assert_ne!(replacement.1, first.1);
        slots.release(second);
        slots.release(replacement);
        assert_eq!(slots.free.len(), 2);
    }
}
