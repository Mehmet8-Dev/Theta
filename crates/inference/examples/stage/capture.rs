//! Bounded, opt-in measurements on the real execution path. A submission
//! belongs to one or more rows. Never charge its entire cost to every row.
use super::{Sequence, Work};
use infer_backend::profile::{Sample, scope};
use serde_json::{Value, json};

#[derive(Default)]
pub(super) struct Capture {
    enabled: bool,
    rows: Vec<(usize, usize, &'static str)>,
    events: Vec<Value>,
    fields: Vec<String>,
    bytes: usize,
    dropped: usize,
}
impl Capture {
    pub fn select(&mut self, position: Option<usize>, micro: &[Work], jobs: &[Sequence]) {
        self.enabled = position
            .is_some_and(|pos| micro.iter().any(|w| w.seq == 0 && w.pos == pos && !w.draft));
        if self.enabled {
            self.rows = micro
                .iter()
                .map(|w| {
                    (
                        w.seq,
                        w.pos,
                        if w.draft {
                            "draft"
                        } else if jobs[w.seq].output.is_empty() {
                            "prefill"
                        } else {
                            "decode"
                        },
                    )
                })
                .collect();
        }
    }
    pub fn sample(&self) -> Option<Sample> {
        self.enabled.then(Sample::start)
    }
    pub fn run<T>(
        &mut self,
        op: &str,
        layer: Option<usize>,
        lane: usize,
        f: impl FnOnce() -> T,
    ) -> T {
        let sample = self.sample();
        let result = scope(sample.as_ref(), f);
        if let Some(s) = sample {
            self.record(s, op, layer, &[lane], 0);
        }
        result
    }
    pub fn record(
        &mut self,
        s: Sample,
        op: &str,
        layer: Option<usize>,
        lanes: &[usize],
        wait: u128,
    ) {
        let c = s.snapshot();
        let rows: Vec<_> = lanes.iter().map(|&lane| self.rows[lane]).collect();
        let event = json!({
            "op":op,"layer":layer,"rows":rows,
            "admission_ns":c.admission_ns,"upload_ns":c.upload_ns,
            "queue_ns":c.queue_ns,"encode_ns":c.encode_ns,"submit_ns":c.submit_ns,"submits":c.submits,
            "wait_ns":wait,"poll_ns":c.poll_ns,"map_ns":c.map_ns,
            "ready_ns":(c.completed_ns>0).then_some(c.completed_ns),
            "write_bytes":c.write_bytes,"readback_bytes":c.readback_bytes,"copy_bytes":c.copy_bytes,
            "host_copy_bytes":c.host_copy_bytes,"mapped_in":c.mapped_in,"mapped_out":c.mapped_out,
            "external":c.external,"operators":c.operators,"invalid_timestamps":c.invalid_timestamps,
        });
        // Transmit column names once. Python restores the named records.
        let map = event.as_object().unwrap();
        if self.fields.is_empty() {
            self.fields = map.keys().cloned().collect();
        }
        let event = Value::Array(self.fields.iter().map(|key| map[key].clone()).collect());
        let n = event.to_string().len() + 1;
        if self.bytes + n > 67000 || self.events.len() >= 256 {
            self.dropped += 1;
            return;
        }
        self.bytes += n;
        self.events.push(event);
    }
    pub fn report(self, position: usize) -> Value {
        json!({"fields":self.fields,"position":position,"dropped":self.dropped,"events":self.events})
    }
}
