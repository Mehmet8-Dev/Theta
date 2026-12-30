//! Rank-local observations. Only the controller changes the next request.
//! No driver, shell or filesystem calls on the token execution path.
use serde::{Deserialize, Serialize};
use serde_json::{Value, json};
use std::{
    fs,
    path::{Path, PathBuf},
    sync::mpsc,
    thread::{self, JoinHandle},
    time::{Duration, Instant, SystemTime, UNIX_EPOCH},
};

#[derive(Default, Clone, Copy, Serialize, Deserialize)]
#[serde(default)]
struct Reading {
    status: Option<u8>,
    gpu_mc: Option<i32>,
    battery_mc: Option<i32>,
    gpu_hz: Option<u64>,
    charging: Option<bool>,
    #[serde(skip_serializing)]
    timestamp_ms: Option<u64>,
}
impl Reading {
    fn valid(mut self) -> Self {
        self.status = self.status.filter(|s| *s <= 6);
        self.gpu_mc = self.gpu_mc.filter(|v| (-40000..=160000).contains(v));
        self.battery_mc = self.battery_mc.filter(|v| (-40000..=100000).contains(v));
        self.gpu_hz = self.gpu_hz.filter(|v| (1..=10_000_000_000).contains(v));
        self
    }
    fn missing(self) -> Vec<&'static str> {
        [
            ("status", self.status.is_none()),
            ("gpu_mc", self.gpu_mc.is_none()),
            ("battery_mc", self.battery_mc.is_none()),
            ("gpu_hz", self.gpu_hz.is_none()),
            ("charging", self.charging.is_none()),
        ]
        .into_iter()
        .filter_map(|(s, m)| m.then_some(s))
        .collect()
    }
}
fn number<T: std::str::FromStr>(path: &Path) -> Option<T> {
    fs::read_to_string(path).ok()?.trim().parse().ok()
}
fn field<'a>(text: &'a str, name: &str) -> Option<&'a str> {
    text.lines()
        .find_map(|line| line.trim().strip_prefix(name).map(str::trim))
}
fn android(thermal: &str, battery: &str) -> Reading {
    let gpu_mc = thermal
        .lines()
        .filter(|s| s.contains("mType=1,") && s.contains("mValue="))
        .filter_map(|s| {
            s.split_once("mValue=")?
                .1
                .split(',')
                .next()?
                .parse::<f32>()
                .ok()
        })
        .filter(|t| t.is_finite() && (-40.0..=160.0).contains(t))
        .map(|t| (t * 1000.).round() as i32)
        .max();
    Reading {
        status: field(thermal, "Thermal Status:").and_then(|s| s.parse().ok()),
        battery_mc: field(battery, "temperature:")
            .and_then(|s| s.parse::<i32>().ok())
            .and_then(|v| v.checked_mul(100)),
        charging: match field(battery, "status:") {
            Some("2" | "5") => Some(true),
            Some("3" | "4") => Some(false),
            _ => None,
        },
        gpu_mc,
        ..Default::default()
    }
}
#[derive(Clone)]
enum Source {
    App(PathBuf),
    Shell,
    Radeon(PathBuf),
    Unavailable,
}
impl Source {
    fn discover(name: &str) -> Self {
        if let Some(path) = std::env::var_os("THETA_THERMAL_FILE") {
            return Self::App(path.into());
        }
        if cfg!(target_os = "android") {
            return Self::Shell;
        }
        if name.starts_with("vulkan:") && name.to_lowercase().contains("radeon") {
            let paths: Vec<_> = fs::read_dir("/sys/class/hwmon")
                .into_iter()
                .flatten()
                .flatten()
                .map(|e| e.path())
                .filter(|p| fs::read_to_string(p.join("name")).is_ok_and(|s| s.trim() == "amdgpu"))
                .collect();
            if let [path] = &paths[..] {
                return Self::Radeon(path.clone());
            }
        }
        Self::Unavailable
    }
    fn label(&self) -> &'static str {
        match self {
            Self::App(_) => "android_app",
            Self::Shell => "android_shell",
            Self::Radeon(_) => "amdgpu",
            Self::Unavailable => "unavailable",
        }
    }
    fn read(&self) -> Reading {
        let mut r = match self {
            Self::Unavailable => return Reading::default(),
            Self::Radeon(path) => {
                return Reading {
                    gpu_mc: number(&path.join("temp1_input")),
                    gpu_hz: number(&path.join("freq1_input")),
                    ..Default::default()
                }
                .valid();
            }
            Self::App(path) => {
                let Some(sample) = fs::read(path)
                    .ok()
                    .and_then(|b| serde_json::from_slice::<Reading>(&b).ok())
                else {
                    return Reading::default();
                };
                let now = SystemTime::now()
                    .duration_since(UNIX_EPOCH)
                    .unwrap_or_default()
                    .as_millis() as u64;
                if !sample
                    .timestamp_ms
                    .is_some_and(|t| t <= now && now - t <= 12000)
                {
                    return Reading::default();
                }
                sample
            }
            Self::Shell => {
                let dump = |service: &str| {
                    std::process::Command::new("/system/bin/dumpsys")
                        .args(["-t", "1", service])
                        .stdin(std::process::Stdio::null())
                        .output()
                        .ok()
                        .filter(|r| r.status.success())
                        .map(|r| String::from_utf8_lossy(&r.stdout).into_owned())
                        .unwrap_or_default()
                };
                android(&dump("thermalservice"), &dump("battery"))
            }
        };
        r.gpu_hz = [
            "/sys/class/kgsl/kgsl-3d0/devfreq/cur_freq",
            "/sys/class/kgsl/kgsl-3d0/gpuclk",
        ]
        .iter()
        .find_map(|path| number(Path::new(path)));
        r.valid()
    }
}

#[derive(Default)]
struct Trend {
    baseline: Option<u64>,
    recent: [u64; 5],
    cursor: usize,
    recorded: usize,
}
impl Trend {
    fn add(&mut self, ns: u64) -> Option<u64> {
        self.recent[self.cursor] = ns;
        self.cursor = (self.cursor + 1) % self.recent.len();
        self.recorded = (self.recorded + 1).min(self.recent.len());
        if self.recorded < self.recent.len() {
            return None;
        }
        let mut sorted = self.recent;
        sorted.sort_unstable();
        let median = sorted[2].max(1);
        let base = *self.baseline.get_or_insert(median);
        Some(median.saturating_mul(100) / base)
    }
}
#[derive(Default)]
struct Policy {
    limited: bool,
    hot: u8,
    trigger: Option<Reading>,
    cool: u8,
    reason: &'static str,
}
impl Policy {
    fn vote(&mut self, r: Reading, ratio: Option<u64>) {
        let severe = r.status.is_some_and(|s| s >= 3);
        let warm = r.status.is_some_and(|s| s >= 2)
            || r.gpu_mc.is_some_and(|v| v >= 85000)
            || r.battery_mc.is_some_and(|v| v >= 42000);
        // Losing the sensor that raised the alert is not evidence of recovery.
        let fresh = self.trigger.is_none_or(|previous| {
            (previous.status.is_none_or(|s| s < 2) || r.status.is_some())
                && (previous.gpu_mc.is_none_or(|v| v < 85000) || r.gpu_mc.is_some())
                && (previous.battery_mc.is_none_or(|v| v < 42000) || r.battery_mc.is_some())
        });
        let cool = fresh
            && (r.status.is_some() || r.gpu_mc.is_some() || r.battery_mc.is_some())
            && r.status.is_none_or(|s| s <= 1)
            && r.gpu_mc.is_none_or(|v| v <= 75000)
            && r.battery_mc.is_none_or(|v| v <= 38000);
        if !self.limited {
            self.hot = if severe || (warm && ratio.is_some_and(|n| n >= 125)) {
                self.hot + 1
            } else {
                0
            };
            if self.hot >= 3 {
                self.limited = true;
                self.trigger = Some(r);
                self.reason = if severe {
                    "sustained_os_pressure"
                } else {
                    "sustained_heat_and_slowdown"
                };
                self.hot = 0;
            }
        } else {
            self.cool = if cool && ratio.is_none_or(|n| n <= 110) {
                self.cool + 1
            } else {
                0
            };
            if self.cool >= 3 {
                self.limited = false;
                self.trigger = None;
                self.reason = "recovered";
                self.cool = 0;
            }
        }
    }
}

struct Sampler {
    command: Option<mpsc::SyncSender<()>>,
    readings: mpsc::Receiver<(Instant, Reading)>,
    thread: Option<JoinHandle<()>>,
}

impl Sampler {
    fn start(source: Source) -> Option<Self> {
        if matches!(source, Source::Unavailable) {
            return None;
        }
        let (command, requests) = mpsc::sync_channel(1);
        let (results, readings) = mpsc::sync_channel(1);
        let thread = thread::Builder::new()
            .name("theta-thermal".into())
            .spawn(move || {
                while requests.recv().is_ok() {
                    let sample = source.read();
                    if results.try_send((Instant::now(), sample)).is_err() {
                        break;
                    }
                }
            })
            .ok()?;
        Some(Self {
            command: Some(command),
            readings,
            thread: Some(thread),
        })
    }
}

impl Drop for Sampler {
    fn drop(&mut self) {
        self.command.take();
        if let Some(thread) = self.thread.take() {
            let _ = thread.join();
        }
    }
}

pub struct Monitor {
    source: Source,
    sampler: Option<Sampler>,
    pending: bool,
    last_start: Option<Instant>,
    last_stamp: Option<u64>,
    latest: Option<(Instant, Reading)>,
    policy: Policy,
    trends: Box<[Trend; 16 * 7 * 2]>,
    ratio: Option<u64>,
    costs: Vec<u64>,
    samples: usize,
    first: Option<Reading>,
}
impl Monitor {
    pub fn new(name: &str, enabled: bool) -> Self {
        let source = if enabled {
            Source::discover(name)
        } else {
            Source::Unavailable
        };
        let mut monitor = Self {
            sampler: Sampler::start(source.clone()),
            source,
            pending: false,
            last_start: None,
            last_stamp: None,
            latest: None,
            policy: Policy {
                reason: "normal",
                ..Default::default()
            },
            trends: Box::new(std::array::from_fn(|_| Trend::default())),
            ratio: None,
            costs: vec![],
            samples: 0,
            first: None,
        };
        monitor.poll();
        monitor
    }
    pub fn begin(&mut self, observations: usize) {
        self.costs.clear();
        self.costs.reserve(observations);
        self.first = None;
        self.samples = 0;
        if self
            .last_start
            .is_some_and(|t| t.elapsed() > Duration::from_secs(12))
        {
            self.policy.hot = 0;
            self.policy.cool = 0;
            self.ratio = None;
        }
        self.poll();
    }
    pub fn performance_cores(&self) -> bool {
        !self.policy.limited
            && self.latest.is_some_and(|(t, r)| {
                t.elapsed() < Duration::from_secs(12) && r.status.is_some_and(|s| s <= 1)
            })
    }

    fn poll(&mut self) {
        let Some(sampler) = &self.sampler else { return };
        if let Ok((sampled, r)) = sampler.readings.try_recv() {
            self.pending = false;
            if sampled.elapsed() < Duration::from_secs(12)
                && (r.timestamp_ms.is_none() || r.timestamp_ms != self.last_stamp)
            {
                self.last_stamp = r.timestamp_ms;
                self.samples += 1;
                self.first.get_or_insert(r);
                self.latest = Some((sampled, r));
                self.policy.vote(r, self.ratio);
            }
        }
        if !self.pending
            && self
                .last_start
                .is_none_or(|t| t.elapsed() >= Duration::from_secs(2))
        {
            self.last_start = Some(Instant::now());
            self.pending = sampler.command.as_ref().unwrap().try_send(()).is_ok();
        }
    }

    pub fn observe(&mut self, width: usize, pos: usize, decode: bool, ns: u128) {
        if (1..=16).contains(&width) && pos < 8192 {
            let cost = (ns / width as u128) as u64;
            if cost > 0 {
                let bucket = (pos / 128 + 1).ilog2() as usize;
                let index = ((width - 1) * 7 + bucket) * 2 + usize::from(decode);
                self.ratio = self.trends[index].add(cost);
                if self.costs.len() < self.costs.capacity() {
                    self.costs.push(cost);
                }
            }
        }
        self.poll();
    }
    pub fn report(&mut self) -> Value {
        self.poll();
        let r = self
            .latest
            .filter(|(t, _)| t.elapsed() < Duration::from_secs(12))
            .map(|(_, r)| r)
            .unwrap_or_default();
        let q = self.costs.len() / 4;
        let mean = |values: &[u64]| {
            (!values.is_empty()).then(|| values.iter().sum::<u64>() / values.len() as u64)
        };
        json!({"source":self.source.label(),"samples":self.samples,"first":self.first,"last":r,"missing":r.missing(),
            "first_quarter_ns":mean(&self.costs[..q]),"last_quarter_ns":mean(&self.costs[self.costs.len()-q..]),
            "local_cost_pct":self.ratio,"limited":self.policy.limited,"reason":self.policy.reason,
            "hot_votes":self.policy.hot,"cool_votes":self.policy.cool})
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn no_spike_or_slow_network_triggers_a_transition() {
        let mut trend = Trend::default();
        for _ in 0..5 {
            trend.add(100);
        }
        assert_eq!(trend.add(800), Some(100));
        let mut policy = Policy::default();
        for _ in 0..6 {
            policy.vote(Reading::default(), Some(190));
        }
        let warm = Reading {
            gpu_mc: Some(86000),
            ..Default::default()
        };
        policy.vote(warm, Some(140));
        policy.vote(warm, Some(102));
        assert!(!policy.limited);
        for _ in 0..3 {
            policy.vote(warm, Some(125));
        }
        assert!(policy.limited);
        for _ in 0..4 {
            policy.vote(
                Reading {
                    gpu_mc: Some(79000),
                    ..Default::default()
                },
                Some(100),
            );
        }
        assert!(policy.limited);
        let cool = Reading {
            gpu_mc: Some(73000),
            ..Default::default()
        };
        for _ in 0..2 {
            policy.vote(cool, Some(109));
        }
        assert!(policy.limited);
        policy.vote(cool, Some(109));
        assert!(!policy.limited);
    }

    #[test]
    fn missing_readings_do_not_clear_sustained_os_pressure() {
        let mut policy = Policy::default();
        for _ in 0..3 {
            policy.vote(
                Reading {
                    status: Some(3),
                    ..Default::default()
                },
                None,
            );
        }
        assert!(policy.limited);
        for _ in 0..4 {
            policy.vote(Reading::default(), None);
        }
        for _ in 0..4 {
            policy.vote(
                Reading {
                    battery_mc: Some(30000),
                    ..Default::default()
                },
                None,
            );
        }
        assert!(policy.limited);
    }

    #[test]
    fn parse_android_units_and_ignore_unknown_fields() {
        let r=android("Thermal Status: 2\n Temperature{mValue=41.5, mType=1, mName=GPU}\n Temperature{mValue=80.0, mType=0, mName=CPU}", "  status: 2\n  temperature: 333").valid();
        assert_eq!(
            (r.gpu_mc, r.battery_mc, r.charging, r.status),
            (Some(41500), Some(33300), Some(true), Some(2))
        );
        assert_eq!(r.missing(), ["gpu_hz"]);
        assert_eq!(android("denied", "").missing().len(), 5);
    }

    #[test]
    fn compare_matching_width_and_phase_only() {
        let mut monitor = Monitor::new("cpu", false);
        for _ in 0..5 {
            monitor.observe(1, 5, true, 100);
        }
        for _ in 0..5 {
            monitor.observe(4, 6, false, 800);
        }
        assert_eq!(monitor.ratio, Some(100));
        monitor.observe(1, 200, true, 1000);
        assert_eq!(monitor.ratio, None);
        monitor.begin(8);
        for n in 1..=8 {
            monitor.observe(1, 4, true, 10 * n);
        }
        let report = monitor.report();
        assert_eq!(report["first_quarter_ns"], 15);
        assert_eq!(report["last_quarter_ns"], 75);
    }
}
