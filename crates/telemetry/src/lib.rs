//! Aggregates use no per-node labels. IDs only appear in the structured event log.
use serde_json::Value;
use std::collections::HashSet;
#[derive(Default)]
pub struct Metrics {
    ready: HashSet<String>,
    last: String,
    failed: u64,
    disconnected: u64,
    bytes: u64,
    rtt: u64,
    queued: u64,
}
impl Metrics {
    pub fn observe(&mut self, state: &Value) {
        let ready = state["nodes"]
            .as_array()
            .into_iter()
            .flatten()
            .filter(|n| n["state"] == "Ready")
            .filter_map(|n| n["id"].as_str().map(String::from))
            .collect::<HashSet<_>>();
        self.disconnected += self.ready.difference(&ready).count() as u64;
        self.ready = ready;
        let p = &state["plan"];
        let Some(id) = p["id"].as_str() else {
            self.queued = 0;
            return;
        };
        let status = p["state"].as_str().unwrap_or_default();
        let bytes = p["bytes"].as_u64().unwrap_or_default()
            * p["participants"]
                .as_array()
                .map_or(0, |a| a.len().saturating_sub(1)) as u64;
        self.queued = if matches!(status, "Preparing" | "Prepared") {
            bytes
        } else {
            0
        };
        let key = format!("{id}-{status}");
        if self.last == key {
            return;
        }
        self.last = key;
        eprintln!(
            "{}",
            serde_json::json!({"event":"run_state","trace_id":id,"run_id":id,"state":status})
        );
        if status == "Failed" {
            self.failed += 1
        }
        if status == "Completed" {
            let elapsed = p["elapsed_us"].as_array().unwrap();
            if let Some(total) = p["graph"]["wire_bytes"].as_u64() {
                self.bytes += total;
                return;
            }
            self.bytes += 2 * bytes * elapsed.len() as u64;
            self.rtt = elapsed.last().and_then(Value::as_u64).unwrap_or(0);
        }
    }
    pub fn render(&self) -> String {
        format!(
            "infer_workers_ready {}\ninfer_disconnects_total {}\ninfer_transfer_bytes_total {}\ninfer_errors_total {}\ninfer_pending_bytes {}\ninfer_rtt_seconds {}\n",
            self.ready.len(),
            self.disconnected,
            self.bytes,
            self.failed,
            self.queued,
            self.rtt as f64 / 1e6
        )
    }
}
#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn duplicate_snapshots_do_not_add_bytes() {
        let mut m = Metrics::default();
        let v = serde_json::json!({"plan":{"id":"aa","state":"Completed","participants":["a","b"],"bytes":8,"elapsed_us":[42,43]}});
        m.observe(&v);
        m.observe(&v);
        assert_eq!(m.bytes, 32);
    }
}
