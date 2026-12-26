//! Bounded host suballocations. A writer holds the exclusive borrow until
//! validation completes. Abandoning a writer never publishes its bytes.
use crate::{Device, Error, Layout, Pool, Tensor};
use std::sync::atomic::{AtomicU64, Ordering};

static NEXT_OWNER: AtomicU64 = AtomicU64::new(1);

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct TensorHandle {
    owner: u64,
    generation: u64,
    offset: usize,
    layout: Layout,
}
impl TensorHandle {
    pub fn layout(self) -> Layout {
        self.layout
    }
    pub fn device(self) -> Device {
        Device::Cpu
    }
    pub fn byte_range(self) -> std::ops::Range<usize> {
        let start = self.offset * size_of::<f32>();
        start..start + self.layout.bytes()
    }
}

struct Slot {
    handle: TensorHandle,
    ready: bool,
}

pub struct Arena {
    backing: Tensor,
    owner: u64,
    generation: u64,
    slots: Vec<Slot>,
}
impl Arena {
    pub fn new(pool: &Pool, elements: usize) -> Result<Self, Error> {
        Ok(Self {
            backing: Tensor::zeros(pool, Layout::contiguous(&[elements])?)?,
            owner: NEXT_OWNER
                .fetch_update(Ordering::Relaxed, Ordering::Relaxed, |id| id.checked_add(1))
                .map_err(|_| Error::Overflow)?,
            generation: 0,
            slots: Vec::new(),
        })
    }
    /// First fit in address order. The alignment applies to the actual CPU address.
    pub fn reserve(&mut self, layout: Layout, alignment: usize) -> Result<TensorHandle, Error> {
        if !alignment.is_power_of_two() || alignment < align_of::<f32>() {
            return Err(Error::Stride);
        }
        let data = self.backing.data();
        let mut start = 0;
        for index in 0..=self.slots.len() {
            let padding = data[start..].as_ptr().align_offset(alignment);
            let offset = start.checked_add(padding).ok_or(Error::Overflow)?;
            let end = offset
                .checked_add(layout.elements())
                .ok_or(Error::Overflow)?;
            let next = self.slots.get(index);
            if end <= next.map_or(data.len(), |slot| slot.handle.offset) {
                self.slots.try_reserve(1).map_err(|_| Error::Allocation)?;
                self.generation = self.generation.checked_add(1).ok_or(Error::Overflow)?;
                let handle = TensorHandle {
                    owner: self.owner,
                    generation: self.generation,
                    layout,
                    offset,
                };
                self.slots.insert(
                    index,
                    Slot {
                        handle,
                        ready: false,
                    },
                );
                return Ok(handle);
            }
            if let Some(slot) = next {
                start = slot.handle.offset + slot.handle.layout.elements();
            }
        }
        Err(Error::Budget)
    }
    fn index(&self, h: TensorHandle) -> Result<usize, Error> {
        self.slots
            .binary_search_by_key(&h.offset, |s| s.handle.offset)
            .ok()
            .filter(|&i| self.slots[i].handle == h)
            .ok_or(Error::Cancelled)
    }
    pub fn release(&mut self, h: TensorHandle) -> Result<(), Error> {
        let index = self.index(h)?;
        self.slots.remove(index);
        Ok(())
    }
    pub fn writer(&mut self, h: TensorHandle) -> Result<Writer<'_>, Error> {
        let index = self.index(h)?;
        let slot = &mut self.slots[index];
        slot.ready = false;
        let data = &mut self.backing.data_mut()[h.offset..h.offset + h.layout.elements()];
        Ok(Writer { slot, data })
    }
    pub fn read(&self, h: TensorHandle) -> Result<&[f32], Error> {
        if !self.slots[self.index(h)?].ready {
            return Err(Error::Cancelled);
        }
        Ok(&self.backing.data()[h.offset..h.offset + h.layout.elements()])
    }
}
pub struct Writer<'a> {
    slot: &'a mut Slot,
    data: &'a mut [f32],
}
impl AsMut<[f32]> for Writer<'_> {
    fn as_mut(&mut self) -> &mut [f32] {
        self.data
    }
}
impl Writer<'_> {
    pub fn publish(self) -> TensorHandle {
        self.slot.ready = true;
        self.slot.handle
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn aligned_holes_reject_cross_owner_stale_and_partial_results() {
        let pool = Pool::new(512);
        let mut a = Arena::new(&pool, 64).unwrap();
        let mut b = Arena::new(&pool, 64).unwrap();
        let layout = Layout::contiguous(&[1, 8]).unwrap();
        let first = a.reserve(layout, 64).unwrap();
        let second = a.reserve(layout, 64).unwrap();
        assert!(first.byte_range().end <= second.byte_range().start);
        assert!(a.read(first).is_err());
        let mut write = a.writer(first).unwrap();
        assert_eq!(write.as_mut().as_ptr() as usize % 64, 0);
        write.as_mut().fill(3.);
        assert_eq!(write.publish(), first);
        assert_eq!(a.read(first).unwrap(), &[3.; 8]);
        a.writer(first).unwrap().as_mut()[0] = 4.;
        assert!(a.read(first).is_err());
        a.release(first).unwrap();
        let new = a.reserve(layout, 64).unwrap();
        assert_eq!(new.byte_range(), first.byte_range());
        assert!(a.release(first).is_err());
        b.reserve(layout, 64).unwrap();
        assert!(b.writer(new).is_err());
        assert!(a.reserve(layout, 3).is_err());
        assert!(a.reserve(Layout::contiguous(&[65]).unwrap(), 4).is_err());
        drop((a, b));
        assert_eq!(pool.usage().active_bytes, 0);
    }
}
