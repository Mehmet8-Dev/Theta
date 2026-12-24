//! Host resource probes. Missing memory information fails closed; sensors are optional.
use infer_core::Budget;
use std::{fs, path::Path};

#[cfg(any(test, not(any(windows, target_os = "macos"))))]
fn available(input: &str) -> u64 {
    input
        .lines()
        .find_map(|line| line.strip_prefix("MemAvailable:"))
        .and_then(|line| {
            line.split_whitespace()
                .next()?
                .parse::<u64>()
                .ok()?
                .checked_mul(1024)
        })
        .unwrap_or(0)
}
#[cfg(any(windows, target_os = "macos"))]
fn available_memory() -> u64 {
    let mut system = sysinfo::System::new();
    system.refresh_memory();
    system.available_memory()
}

#[cfg(not(any(windows, target_os = "macos")))]
fn available_memory() -> u64 {
    let mut bytes = available(&fs::read_to_string("/proc/meminfo").unwrap_or_default());
    let read = |name: &str| {
        fs::read_to_string(Path::new("/sys/fs/cgroup").join(name))
            .ok()?
            .trim()
            .parse::<u64>()
            .ok()
    };
    if let (Some(max), Some(current)) = (read("memory.max"), read("memory.current")) {
        bytes = bytes.min(max.saturating_sub(current));
    }
    bytes
}
pub fn budget(limit: u64, reserve: u64) -> Budget {
    Budget {
        available_bytes: available_memory(),
        user_limit_bytes: limit,
        reserve_bytes: reserve,
    }
}
fn read(dir: &Path, name: &str) -> Option<String> {
    Some(fs::read_to_string(dir.join(name)).ok()?.trim().to_owned())
}
pub fn battery() -> (Option<u32>, Option<bool>) {
    for entry in fs::read_dir("/sys/class/power_supply")
        .into_iter()
        .flatten()
        .flatten()
    {
        let dir = entry.path();
        if read(&dir, "type").as_deref() == Some("Battery")
            && read(&dir, "scope").as_deref() != Some("Device")
        {
            return (
                read(&dir, "capacity")
                    .and_then(|s| s.parse().ok())
                    .filter(|v| *v <= 100),
                match read(&dir, "status").as_deref() {
                    Some("Charging") => Some(true),
                    Some("Discharging" | "Full" | "Not charging") => Some(false),
                    _ => None,
                },
            );
        }
    }
    (None, None)
}
pub fn temperature() -> Option<i32> {
    fs::read_dir("/sys/class/thermal")
        .ok()?
        .flatten()
        .filter(|e| e.file_name().to_string_lossy().starts_with("thermal_zone"))
        .filter_map(|e| read(&e.path(), "temp")?.parse().ok())
        .filter(|v| (-40000..=150000).contains(v))
        .max()
}
#[cfg(test)]
mod tests {
    use super::*;
    #[cfg(any(windows, target_os = "macos"))]
    #[test]
    fn desktop_reports_a_usable_budget() {
        assert!(budget(256 << 20, 16 << 20).usable_bytes() > 0);
    }
    #[test]
    fn units_and_missing_probes() {
        assert_eq!(available("MemAvailable:  123 kB"), 123 * 1024);
        assert_eq!(available("MemTotal: 1 kB"), 0);
        assert_eq!(available("MemAvailable: 18446744073709551615 kB"), 0);
    }
}
