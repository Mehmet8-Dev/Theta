//! Two-sided activation transfer. The TCP/mTLS peer supplies rendezvous and
//! receive credits; the RNIC only sees one owned RX and TX window.
use anyhow::{Context, Result, ensure};
use std::{
    sync::{
        Mutex,
        atomic::{AtomicBool, AtomicU64, Ordering},
    },
    time::{Duration, Instant},
};

#[cfg(theta_tb_verbs)]
mod native;
#[cfg(all(test, not(theta_tb_verbs)))]
#[path = "rdma/mock.rs"]
mod native;
#[cfg(all(not(test), not(theta_tb_verbs)))]
mod native {
    use anyhow::{Result, bail};
    pub(super) enum Engine {}
    impl Engine {
        pub fn open(_: &str, _: usize) -> Result<(Self, [u8; 32])> {
            bail!("Thunderbolt RDMA requires Apple Silicon and a macOS SDK with Verbs")
        }
        pub fn connect(&mut self, _: &[u8; 32]) -> Result<()> {
            match *self {}
        }
        pub fn post_rx(&mut self, _: usize) -> Result<()> {
            match *self {}
        }
        pub fn post_tx(&mut self, _: &[u8], _: &[u8]) -> Result<()> {
            match *self {}
        }
        pub fn post_shared(&mut self, _: *const u8, _: usize, _: bool) -> Result<()> {
            match *self {}
        }
        pub fn prepare_shared(&mut self) -> Result<()> {
            match *self {}
        }
        pub fn quiesce(&mut self) -> bool {
            match *self {}
        }
        pub fn poll(&mut self) -> Result<(i32, usize)> {
            match *self {}
        }
        pub fn read(&mut self, _: &mut [u8], _: &mut [u8]) -> Result<()> {
            match *self {}
        }
    }
}

const RX: i32 = 1;
const TX: i32 = 2;
pub(super) const CREDIT_TAG: u32 = 32;
pub(super) const HELLO_TAG: u32 = 33;
pub(super) const RECEIPT_TAG: u32 = 34;
pub(super) const PROBE_TAG: u32 = 35;
pub(super) const SEQUENCE_OFFER_TAG: u32 = 36;
pub(super) const WIRE_VERSION: u8 = 1;

struct State {
    engine: native::Engine,
    ready: i32,
    received: usize,
}
pub(super) struct Lane {
    state: Mutex<State>,
    failed: AtomicBool,
    rx: tokio::sync::Mutex<()>,
    tx: tokio::sync::Mutex<()>,
    timeout: Duration,
    pub direct: bool,
    pub sent: AtomicU64,
    pub received: AtomicU64,
    pub observations: Mutex<[Observation; 2]>,
}

#[derive(Clone, Copy, Default)]
pub struct Observation {
    pub completions: u64,
    pub host_copy_bytes: u64,
    pub last_shared_span: Option<SharedSpan>,
    pub last_completion: Option<Instant>,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct SharedSpan {
    pub allocation: u64,
    pub offset: usize,
    pub bytes: usize,
    pub step: u32,
}
pub(super) struct Transfer<'a> {
    lane: &'a Lane,
    finished: bool,
    _exclusive: tokio::sync::MutexGuard<'a, ()>,
}
impl Drop for Transfer<'_> {
    fn drop(&mut self) {
        if !self.finished {
            self.lane.failed.store(true, Ordering::Release);
            let stopped = self.lane.state.lock().unwrap().engine.quiesce();
            if self.lane.direct && !stopped {
                // A caller could reuse this GPU buffer as soon as its lease
                // drops. Never continue if the driver cannot stop DMA.
                std::process::abort();
            }
        }
    }
}

pub(super) fn capacity(payload_bytes: usize) -> Result<usize> {
    payload_bytes
        .checked_add(72)
        .context("RDMA capacity overflow")
}

/// Check that the assigned local Verbs port can allocate a lane for this stage.
pub fn admit_thunderbolt_port(port: &str, payload_bytes: usize) -> Result<()> {
    Lane::open(
        port,
        capacity(payload_bytes)?,
        Duration::from_secs(30),
        false, // GPU allocations are registered at stage startup, after probing.
    )?;
    Ok(())
}

impl Lane {
    pub fn open(
        port: &str,
        capacity: usize,
        timeout: Duration,
        direct: bool,
    ) -> Result<(Self, [u8; 32])> {
        ensure!(
            port.strip_prefix("rdma_en")
                .is_some_and(|s| !s.is_empty() && s.bytes().all(|b| b.is_ascii_digit())),
            "expected a Thunderbolt RDMA port such as rdma_en2"
        );
        let (mut engine, info) = native::Engine::open(port, capacity)?;
        if direct {
            engine.prepare_shared()?;
        }
        Ok((Self::new(engine, timeout, direct), info))
    }

    fn new(engine: native::Engine, timeout: Duration, direct: bool) -> Self {
        Self {
            state: Mutex::new(State {
                engine,
                ready: 0,
                received: 0,
            }),
            failed: AtomicBool::new(false),
            rx: Default::default(),
            tx: Default::default(),
            timeout,
            direct,
            sent: Default::default(),
            received: Default::default(),
            observations: Default::default(),
        }
    }

    #[cfg(all(test, not(theta_tb_verbs)))]
    pub fn mock_pair(capacity: usize) -> [Self; 2] {
        native::Engine::pair(capacity)
            .map(|engine| Self::new(engine, Duration::from_secs(2), false))
    }

    #[cfg(all(test, not(theta_tb_verbs)))]
    pub fn mock_direct_pair(capacity: usize) -> [Self; 2] {
        native::Engine::pair(capacity).map(|engine| Self::new(engine, Duration::from_secs(2), true))
    }

    pub fn connect(&self, peer: &[u8; 32]) -> Result<()> {
        self.state.lock().unwrap().engine.connect(peer)
    }

    pub fn observe(&self, direction: usize, step: u32, bytes: &[u8]) -> Result<()> {
        let mut observations = self.observations.lock().unwrap();
        let record = &mut observations[direction];
        if self.direct {
            let (region, offset) = crate::SharedRegion::locate(bytes.as_ptr(), bytes.len())
                .ok_or_else(|| anyhow::anyhow!("completed RDMA span lost its Metal allocation"))?;
            record.last_shared_span = Some(SharedSpan {
                allocation: region.id(),
                offset,
                bytes: bytes.len(),
                step,
            });
        } else {
            record.host_copy_bytes += bytes.len() as u64;
        }
        record.completions += 1;
        record.last_completion = Some(Instant::now());
        Ok(())
    }

    pub async fn begin_receive(&self, len: usize) -> Result<Transfer<'_>> {
        let ticket = self.begin(&self.rx).await?;
        self.state.lock().unwrap().engine.post_rx(len)?;
        Ok(ticket)
    }

    pub async fn begin_receive_direct<'a>(&'a self, buffer: &'a mut [u8]) -> Result<Transfer<'a>> {
        let ticket = self.begin(&self.rx).await?;
        self.state
            .lock()
            .unwrap()
            .engine
            .post_shared(buffer.as_ptr(), buffer.len(), true)?;
        Ok(ticket)
    }

    pub async fn begin_send(&self) -> Result<Transfer<'_>> {
        self.begin(&self.tx).await
    }

    async fn begin<'a>(&'a self, direction: &'a tokio::sync::Mutex<()>) -> Result<Transfer<'a>> {
        let guard = direction.lock().await;
        ensure!(
            !self.failed.load(Ordering::Acquire),
            "Thunderbolt data lane aborted"
        );
        Ok(Transfer {
            lane: self,
            finished: false,
            _exclusive: guard,
        })
    }

    async fn wait(&self, flag: i32) -> Result<usize> {
        let deadline = Instant::now() + self.timeout;
        let mut attempts = 0;
        loop {
            ensure!(
                !self.failed.load(Ordering::Acquire),
                "Thunderbolt data lane aborted"
            );
            {
                let mut state = self.state.lock().unwrap();
                let (new, count) = state.engine.poll()?;
                state.ready |= new;
                if new & RX != 0 {
                    state.received = count;
                }
                if state.ready & flag != 0 {
                    state.ready &= !flag;
                    return Ok(if flag == RX { state.received } else { 0 });
                }
            }
            ensure!(
                Instant::now() < deadline,
                "Thunderbolt completion timed out"
            );
            attempts += 1;
            if attempts <= 8 {
                tokio::task::yield_now().await;
            } else {
                tokio::time::sleep(Duration::from_micros(100)).await;
            }
        }
    }
}

impl Transfer<'_> {
    pub async fn send(mut self, header: &[u8], bytes: &[u8]) -> Result<()> {
        self.lane
            .state
            .lock()
            .unwrap()
            .engine
            .post_tx(header, bytes)?;
        self.lane.wait(TX).await?;
        self.finished = true;
        Ok(())
    }

    pub async fn send_direct(mut self, bytes: &[u8]) -> Result<()> {
        self.lane
            .state
            .lock()
            .unwrap()
            .engine
            .post_shared(bytes.as_ptr(), bytes.len(), false)?;
        self.lane.wait(TX).await?;
        self.finished = true;
        Ok(())
    }

    pub async fn receive_direct(mut self, expected: usize) -> Result<()> {
        ensure!(
            self.lane.wait(RX).await? == expected,
            "unexpected direct RDMA receive length"
        );
        self.finished = true;
        Ok(())
    }

    pub async fn receive(mut self, header: &mut [u8], out: &mut [u8]) -> Result<()> {
        let n = self.lane.wait(RX).await?;
        ensure!(
            n == header.len() + out.len(),
            "unexpected Thunderbolt receive length"
        );
        self.lane.state.lock().unwrap().engine.read(header, out)?;
        self.finished = true;
        Ok(())
    }
}
