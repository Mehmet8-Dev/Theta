//! One optional recorder per submitted node. Only synchronous encoding runs
//! inside the scope. Completion workers own an explicit handle, never TLS.
use std::{
    cell::RefCell,
    sync::{Arc, Mutex},
    time::Instant,
};

#[derive(Default, Debug, Clone)]
pub struct Counters {
    pub write_bytes: u64,
    pub readback_bytes: u64,
    pub copy_bytes: u64,
    pub mapped_in: u64,
    pub mapped_out: u64,
    pub external: bool,
    pub host_copy_bytes: u64,
    pub admission_ns: u64,
    pub upload_ns: u64,
    pub submit_ns: u64,
    pub submits: u64,
    pub poll_ns: u64,
    pub map_ns: u64,
    pub encode_ns: u64,
    pub queue_ns: u64,
    pub completed_ns: u64,
    pub operators: Vec<(&'static str, usize, u64)>,
    pub invalid_timestamps: bool,
}
#[derive(Clone, Debug)]
pub struct Sample(Arc<(Instant, Mutex<Counters>)>);
thread_local! {static ACTIVE:RefCell<Option<Sample>>=const{RefCell::new(None)};}
struct Reset(Option<Sample>);
impl Drop for Reset {
    fn drop(&mut self) {
        ACTIVE.with(|s| s.replace(self.0.take()));
    }
}
impl Sample {
    pub fn start() -> Self {
        Self(Arc::new((Instant::now(), Mutex::default())))
    }
    pub fn same(&self, other: &Self) -> bool {
        Arc::ptr_eq(&self.0, &other.0)
    }
    pub fn host_copy<T>(&self, bytes: usize, f: impl FnOnce() -> T) -> T {
        let t = Instant::now();
        let r = f();
        self.update(|s| {
            s.host_copy_bytes += bytes as u64;
            s.operators
                .push(("host_copy", bytes, t.elapsed().as_nanos() as u64))
        });
        r
    }
    pub fn elapsed(&self) -> u64 {
        self.0.0.elapsed().as_nanos() as u64
    }
    pub fn update(&self, f: impl FnOnce(&mut Counters)) {
        f(&mut self.0.1.lock().unwrap())
    }
    pub fn snapshot(&self) -> Counters {
        self.0.1.lock().unwrap().clone()
    }
}
pub fn active() -> Option<Sample> {
    ACTIVE.with(|s| s.borrow().clone())
}
pub fn scope<T>(sample: Option<&Sample>, f: impl FnOnce() -> T) -> T {
    let Some(sample) = sample else { return f() };
    let _reset = Reset(ACTIVE.with(|s| s.replace(Some(sample.clone()))));
    let start = Instant::now();
    sample.update(|v| v.queue_ns = sample.elapsed());
    let result = f();
    sample.update(|v| v.encode_ns += start.elapsed().as_nanos() as u64);
    result
}
pub fn callback<T>(sample: Option<&Sample>, f: impl FnOnce() -> T) -> T {
    let _reset = Reset(ACTIVE.with(|s| s.replace(sample.cloned())));
    f()
}
pub fn count(f: impl FnOnce(&mut Counters)) {
    if let Some(s) = active() {
        s.update(f)
    }
}
pub fn timed<T>(op: &'static str, width: usize, f: impl FnOnce() -> T) -> T {
    let Some(s) = active() else { return f() };
    let start = Instant::now();
    let result = f();
    s.update(|v| {
        v.operators
            .push((op, width, start.elapsed().as_nanos() as u64))
    });
    result
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn cancelled_job_cannot_charge_the_next_submission() {
        let a = Sample::start();
        let b = Sample::start();
        let handle = scope(Some(&a), active).unwrap();
        scope(Some(&b), || {
            std::thread::spawn(move || handle.update(|s| s.copy_bytes = 9))
                .join()
                .unwrap();
            count(|v| v.mapped_out = 7);
        });
        assert_eq!(a.snapshot().copy_bytes, 9);
        assert_eq!(b.snapshot().copy_bytes, 0);
        assert_eq!(b.snapshot().mapped_out, 7);
        assert!(active().is_none());
    }
}
