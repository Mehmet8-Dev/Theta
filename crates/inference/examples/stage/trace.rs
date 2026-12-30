//! One position, one local monotonic clock. Keep serialized reports below
//! the 128 KiB control frame limit, even with maximum-width counters.
use serde::Serialize;
use std::time::Instant;

const LIMIT: usize = 310;

#[derive(Serialize)]
struct Dispatch {
    write_bytes: u64,
    readback_bytes: u64,
    copy_bytes: u64,
    submits: u64,
    submit_ns: u64,
    wait_ns: u64,
    kernel_ns: Option<u64>,
}

#[derive(Serialize)]
struct Event {
    #[serde(skip_serializing_if = "Option::is_none")]
    step: Option<u32>,
    #[serde(skip_serializing_if = "Option::is_none")]
    accepted_offset_ns: Option<u64>,
    layer: Option<usize>,
    op: &'static str,
    start_ns: u64,
    duration_ns: u64,
    bytes: usize,
    #[serde(skip_serializing_if = "Option::is_none")]
    gpu: Option<Dispatch>,
    #[serde(skip_serializing_if = "Option::is_none")]
    receive_offsets_ns: Option<[u64; 2]>,
}

#[derive(Default, Serialize)]
pub struct Trace {
    #[serde(skip)]
    origin: Option<Instant>,
    #[serde(skip)]
    pub layer: Option<usize>,
    position: Option<usize>,
    events: Vec<Event>,
    dropped: usize,
}

impl Trace {
    pub fn new(position: Option<usize>) -> Self {
        Self {
            position,
            events: Vec::with_capacity(if position.is_some() { LIMIT } else { 0 }),
            ..Self::default()
        }
    }
    // Reserve space in the 128 KiB frame for up to 8192 six-digit token IDs
    // and the rest of the profile. Truncate only at complete event boundaries.
    pub fn fit_report(&mut self) -> anyhow::Result<()> {
        let mut remaining = 68_000usize;
        for (i, event) in self.events.iter().enumerate() {
            let size = serde_json::to_vec(event)?.len() + 1;
            if size > remaining {
                self.dropped += self.events.len() - i;
                self.events.truncate(i);
                break;
            }
            remaining -= size;
        }
        Ok(())
    }
    pub fn select(&mut self, pos: usize, begin: Instant) {
        self.origin = (self.position == Some(pos)).then_some(begin);
        self.layer = None;
    }
    pub fn start(&self) -> Option<Instant> {
        self.origin.map(|_| Instant::now())
    }
    pub fn record(&mut self, op: &'static str, start: Instant, bytes: usize) {
        self.push(op, start, bytes, None, None);
    }
    pub fn exchange<T>(
        &mut self,
        start: Instant,
        step: u32,
        done: &infer_transport::collective::Completion<T>,
        bytes: usize,
    ) {
        let Some(times) = done.bytes_at else { return };
        let first = self.events.len();
        self.push("send", start, bytes, None, Some(done.sent));
        if let Some(event) = self.events.get_mut(first) {
            event.accepted_offset_ns = done
                .accepted
                .map(|t| t.duration_since(start).as_nanos() as u64);
        }
        let index = self.events.len();
        self.push("receive_wait", done.sent, bytes, None, Some(done.received));
        for event in &mut self.events[first..] {
            event.step = Some(step);
        }
        if let Some(event) = self.events.get_mut(index) {
            event.receive_offsets_ns =
                Some(times.map(|t| t.duration_since(done.sent).as_nanos() as u64));
        }
    }
    pub async fn receive_into<B: AsMut<[f32]>>(
        &mut self,
        link: &infer_transport::MatrixLink,
        peer: usize,
        step: u32,
        shape: [usize; 2],
        buffer: B,
        projection: Option<&mut [f32]>,
    ) -> anyhow::Result<B> {
        let Some(start) = self.start() else {
            return link
                .receive_chunks(peer, step, shape, buffer, None, projection)
                .await;
        };
        let mut times = [start; 2];
        let data = link
            .receive_chunks(peer, step, shape, buffer, Some(&mut times), projection)
            .await?;
        let index = self.events.len();
        self.record("receive_wait", start, shape[0] * shape[1] * 4);
        if let Some(event) = self.events.get_mut(index) {
            event.receive_offsets_ns =
                Some(times.map(|t| t.duration_since(start).as_nanos() as u64));
        }
        Ok(data)
    }
    pub fn gpu(
        &mut self,
        op: &'static str,
        start: Instant,
        stats: Option<infer_backend::DispatchStats>,
    ) {
        self.push(op, start, 0, stats, None);
    }
    fn push(
        &mut self,
        op: &'static str,
        start: Instant,
        bytes: usize,
        stats: Option<infer_backend::DispatchStats>,
        end: Option<Instant>,
    ) {
        let Some(origin) = self.origin else { return };
        if self.events.len() == LIMIT {
            self.dropped += 1;
            return;
        }
        self.events.push(Event {
            step: None,
            accepted_offset_ns: None,
            layer: self.layer,
            op,
            start_ns: start.duration_since(origin).as_nanos() as u64,
            duration_ns: end
                .unwrap_or_else(Instant::now)
                .duration_since(start)
                .as_nanos() as u64,
            bytes,
            receive_offsets_ns: None,
            gpu: stats.map(|s| Dispatch {
                write_bytes: s.writes,
                readback_bytes: s.readback,
                copy_bytes: s.copy_bytes,
                submits: s.submits,
                submit_ns: s.submit_ns,
                wait_ns: s.wait_ns,
                kernel_ns: s.kernel_ns,
            }),
        });
    }
}

#[test]
fn trace_filters_positions_and_bounds_wire_size() {
    let now = Instant::now();
    let mut trace = Trace::new(Some(2));
    trace.select(1, now);
    assert!(trace.start().is_none());
    trace.select(2, now);
    trace.layer = Some(usize::MAX);
    for _ in 0..=LIMIT {
        trace.gpu(
            "gpu_gated_down_host",
            now,
            Some(infer_backend::DispatchStats {
                writes: u64::MAX,
                readback: u64::MAX,
                copy_bytes: u64::MAX,
                submits: u64::MAX,
                submit_ns: u64::MAX,
                wait_ns: u64::MAX,
                kernel_ns: Some(u64::MAX),
            }),
        );
    }
    assert_eq!(trace.dropped, 1);
    trace.fit_report().unwrap();
    assert!(trace.dropped > 1);
    assert_eq!(trace.events.len() + trace.dropped, LIMIT + 1);
    assert!(serde_json::to_vec(&trace).unwrap().len() < 69_000);
}
