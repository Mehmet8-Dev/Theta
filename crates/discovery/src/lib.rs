//! Discovery yields untrusted addresses. Only the invitation anchors trust.
use anyhow::{Result, ensure};
use mdns_sd::{ServiceDaemon, ServiceEvent, ServiceInfo};
use std::{
    collections::BTreeSet,
    net::SocketAddr,
    time::{Duration, Instant},
};

const SERVICE: &str = "_infer-pair._tcp.local.";

pub struct Announcement(ServiceDaemon, String);
impl Drop for Announcement {
    fn drop(&mut self) {
        if let Ok(done) = self.0.unregister(&self.1) {
            let _ = done.recv_timeout(Duration::from_millis(300));
        }
        let _ = self.0.shutdown();
    }
}

pub fn announce(addr: SocketAddr, cluster: &str) -> Result<Announcement> {
    ensure!(
        !addr.ip().is_unspecified() && addr.port() != 0,
        "concrete address required"
    );
    let name = format!("infer-{cluster}");
    let info = ServiceInfo::new(
        SERVICE,
        &name,
        &format!("{name}.local."),
        addr.ip(),
        addr.port(),
        &[("version", "1"), ("cluster", cluster)][..],
    )?;
    let daemon = ServiceDaemon::new()?;
    let full = info.get_fullname().to_owned();
    daemon.register(info)?;
    Ok(Announcement(daemon, full))
}
pub fn browse(duration: Duration) -> Result<BTreeSet<(String, SocketAddr)>> {
    let daemon = ServiceDaemon::new()?;
    let events = daemon.browse(SERVICE)?;
    let end = Instant::now() + duration;
    let mut candidates = BTreeSet::new();
    while Instant::now() < end {
        let Ok(event) = events.recv_timeout(end.saturating_duration_since(Instant::now())) else {
            break;
        };
        if let ServiceEvent::ServiceResolved(info) = event {
            if info.get_property_val_str("version") != Some("1") {
                continue;
            }
            if let Some(id) = info.get_property_val_str("cluster") {
                if id.len() != 16 || !id.bytes().all(|b| b.is_ascii_hexdigit()) {
                    continue;
                }
                for ip in info.get_addresses() {
                    candidates.insert((id.to_owned(), SocketAddr::new(*ip, info.get_port())));
                }
            }
        }
    }
    daemon.shutdown()?;
    Ok(candidates)
}
