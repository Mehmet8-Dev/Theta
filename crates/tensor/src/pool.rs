use super::{Error, Layout};
use std::sync::{Arc, Mutex};

const CACHE_SLOTS: usize = 16;

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Usage {
    pub active_bytes: usize,
    pub cached_bytes: usize,
    pub peak_active_bytes: usize,
}

struct State {
    limit: usize,
    usage: Usage,
    free: Vec<Box<[f32]>>,
}

/// Clones share one hard limit for live, pending and cached payloads.
#[derive(Clone)]
pub struct Pool(Arc<Mutex<State>>);

impl Pool {
    pub fn new(limit_bytes: usize) -> Self {
        Self(Arc::new(Mutex::new(State {
            limit: limit_bytes,
            usage: Usage::default(),
            free: Vec::with_capacity(CACHE_SLOTS),
        })))
    }
    pub fn usage(&self) -> Usage {
        self.0.lock().unwrap().usage
    }

    pub fn trim(&self) {
        let mut state = self.0.lock().unwrap();
        state.free.clear();
        state.usage.cached_bytes = 0;
    }

    pub(super) fn allocate(&self, layout: Layout) -> Result<Buffer, Error> {
        let bytes = layout.bytes();
        let cached = {
            let mut state = self.0.lock().unwrap();
            if bytes > state.limit - state.usage.active_bytes {
                return Err(Error::Budget);
            }
            let hit = state.free.iter().position(|b| b.len() == layout.elements());
            let cached = hit.map(|i| {
                state.usage.cached_bytes -= bytes;
                state.free.swap_remove(i)
            });
            state.usage.active_bytes += bytes;
            while state.usage.cached_bytes > state.limit - state.usage.active_bytes {
                let evicted = state.free.pop().unwrap();
                state.usage.cached_bytes -= size_of_val(&*evicted);
            }
            state.usage.peak_active_bytes =
                state.usage.peak_active_bytes.max(state.usage.active_bytes);
            cached
        };
        // Reserve under the lock, allocate and clear outside it. Drop rolls back
        // the charge even if try_reserve_exact fails.
        let mut buffer = Buffer {
            pool: self.clone(),
            bytes,
            values: Box::default(),
        };
        buffer.values = if let Some(mut block) = cached {
            block.fill(0.0);
            block
        } else {
            let mut data = Vec::new();
            data.try_reserve_exact(layout.elements())
                .map_err(|_| Error::Allocation)?;
            data.resize(layout.elements(), 0.0);
            data.into_boxed_slice()
        };
        Ok(buffer)
    }
}

pub(super) struct Buffer {
    pool: Pool,
    bytes: usize,
    pub(super) values: Box<[f32]>,
}

impl Drop for Buffer {
    fn drop(&mut self) {
        let mut state = self.pool.0.lock().unwrap();
        state.usage.active_bytes -= self.bytes;
        if !self.values.is_empty() && state.free.len() < CACHE_SLOTS {
            state.usage.cached_bytes += self.bytes;
            state.free.push(std::mem::take(&mut self.values));
        }
    }
}
