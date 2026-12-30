//! Constrain an Android compute worker to its allowed high-capacity CPUs
//! while the OS reports thermal headroom. Restore its original mask otherwise.
#[cfg(target_os = "android")]
mod android {
    use std::{ffi::c_void, mem::size_of_val};

    const WORDS: usize = 1024 / usize::BITS as usize;
    type Mask = [usize; WORDS];

    unsafe extern "C" {
        fn sched_getaffinity(pid: i32, size: usize, mask: *mut c_void) -> i32;
        fn sched_setaffinity(pid: i32, size: usize, mask: *const c_void) -> i32;
    }

    pub(super) struct Affinity {
        allowed: Mask,
        fast: Mask,
        pinned: bool,
    }

    impl Affinity {
        pub fn current(priority: usize) -> Option<Self> {
            let mut allowed: Mask = [0; WORDS];
            // SAFETY: mask has Android's cpu_set_t size and is writable.
            if unsafe { sched_getaffinity(0, size_of_val(&allowed), allowed.as_mut_ptr().cast()) }
                != 0
            {
                return None;
            }
            let mut cores = Vec::new();
            for cpu in 0..1024 {
                let word = cpu / usize::BITS as usize;
                let bit = 1 << (cpu % usize::BITS as usize);
                if allowed[word] & bit != 0 {
                    let capacity = std::fs::read_to_string(format!(
                        "/sys/devices/system/cpu/cpu{cpu}/cpu_capacity"
                    ))
                    .ok()?
                    .trim()
                    .parse::<u32>()
                    .ok()?;
                    cores.push((capacity, cpu));
                }
            }
            let peak = cores.iter().map(|&(capacity, _)| capacity).max()?;
            if cores.iter().all(|&(capacity, _)| capacity == peak) {
                return None;
            }
            // A flagship device can have just one prime core, followed by
            // several performance cores. Assign these independently. Leave
            // extra workers to the OS when the eligible set is exhausted.
            cores.retain(|&(capacity, _)| u64::from(capacity) * 4 >= u64::from(peak) * 3);
            cores.sort_unstable_by_key(|&(capacity, cpu)| (std::cmp::Reverse(capacity), cpu));
            let &(_, cpu) = cores.get(priority)?;
            let mut fast: Mask = [0; WORDS];
            fast[cpu / usize::BITS as usize] = 1 << (cpu % usize::BITS as usize);
            Some(Self {
                allowed,
                fast,
                pinned: false,
            })
        }

        pub fn update(&mut self, cool: bool) {
            if cool != self.pinned {
                let mask = if cool { &self.fast } else { &self.allowed };
                // SAFETY: mask is an initialized CPU set for this thread.
                if unsafe { sched_setaffinity(0, size_of_val(mask), mask.as_ptr().cast()) } == 0 {
                    self.pinned = cool;
                }
            }
        }
    }
}
#[cfg(target_os = "android")]
pub(super) fn worker(priority: usize) -> impl FnMut(bool) {
    let mut affinity = android::Affinity::current(priority);
    move |cool| {
        if let Some(affinity) = &mut affinity {
            affinity.update(cool);
        }
    }
}

#[cfg(not(target_os = "android"))]
pub(super) fn worker(_priority: usize) -> impl FnMut(bool) {
    |_| {}
}
