//! In-memory two-sided SEND/RECV with the same queue bound as the Verbs shim.
use super::{RX, TX};
use crate::SharedRegion;
use anyhow::{Result, bail, ensure};
use std::sync::{Arc, Mutex};

struct Peer {
    rx: Vec<u8>,
    posted: Option<usize>,
    shared: Option<(Arc<SharedRegion>, usize)>,
    received: usize,
    completed: i32,
    closed: bool,
}

pub(super) struct Engine {
    peers: Arc<Mutex<[Peer; 2]>>,
    rank: usize,
    capacity: usize,
}

impl Engine {
    pub fn pair(capacity: usize) -> [Self; 2] {
        let peers = Arc::new(Mutex::new(std::array::from_fn(|_| Peer {
            rx: Vec::with_capacity(capacity),
            posted: None,
            shared: None,
            received: 0,
            completed: 0,
            closed: false,
        })));
        std::array::from_fn(|rank| Self {
            peers: peers.clone(),
            rank,
            capacity,
        })
    }

    pub fn open(_: &str, _: usize) -> Result<(Self, [u8; 32])> {
        bail!("Thunderbolt Verbs unavailable")
    }

    pub fn connect(&mut self, _: &[u8; 32]) -> Result<()> {
        bail!("mock endpoints are paired at construction")
    }

    pub fn post_rx(&mut self, len: usize) -> Result<()> {
        let mut peers = self.peers.lock().unwrap();
        let peer = &mut peers[self.rank];
        ensure!(
            !peer.closed
                && peer.posted.is_none()
                && peer.completed & RX == 0
                && (1..=self.capacity).contains(&len),
            "mock RX queue unavailable"
        );
        peer.posted = Some(len);
        Ok(())
    }

    pub fn post_tx(&mut self, header: &[u8], bytes: &[u8]) -> Result<()> {
        let mut peers = self.peers.lock().unwrap();
        let local = &peers[self.rank];
        ensure!(
            !local.closed && local.completed & TX == 0,
            "mock TX queue unavailable"
        );
        let remote = &mut peers[1 - self.rank];
        ensure!(
            !remote.closed
                && remote
                    .posted
                    .is_some_and(|len| header.len() + bytes.len() <= len),
            "mock SEND requires a posted receive"
        );
        remote.posted = None;
        remote.rx.clear();
        remote.rx.extend_from_slice(header);
        remote.rx.extend_from_slice(bytes);
        remote.received = remote.rx.len();
        remote.completed |= RX;
        peers[self.rank].completed |= TX;
        Ok(())
    }

    pub fn post_shared(&mut self, ptr: *const u8, len: usize, receive: bool) -> Result<()> {
        let (region, offset) = SharedRegion::locate(ptr, len)
            .ok_or_else(|| anyhow::anyhow!("mock DMA range is outside a shared region"))?;
        if receive {
            self.post_rx(len)?;
            self.peers.lock().unwrap()[self.rank].shared = Some((region, offset));
            return Ok(());
        }
        let mut peers = self.peers.lock().unwrap();
        let local = &peers[self.rank];
        ensure!(
            !local.closed && local.completed & TX == 0,
            "mock shared TX unavailable"
        );
        let peer = &mut peers[1 - self.rank];
        ensure!(
            !peer.closed && peer.posted.is_some_and(|posted| len <= posted),
            "mock shared SEND requires a posted receive"
        );
        let (destination, target) = peer
            .shared
            .take()
            .ok_or_else(|| anyhow::anyhow!("missing mock shared RX"))?;
        // SAFETY: each region stays alive, both ranges were checked on submission,
        // and the exclusive transfer tickets hold the read and write leases.
        unsafe {
            std::ptr::copy(
                region.address().add(offset),
                destination.address().add(target),
                len,
            );
        }
        peer.posted = None;
        peer.received = len;
        peer.completed |= RX;
        peers[self.rank].completed |= TX;
        Ok(())
    }

    pub fn prepare_shared(&mut self) -> Result<()> {
        bail!("mock has no Metal allocation")
    }

    pub fn quiesce(&mut self) -> bool {
        let mut peers = self.peers.lock().unwrap();
        peers[self.rank].closed = true;
        true
    }

    pub fn poll(&mut self) -> Result<(i32, usize)> {
        let mut peers = self.peers.lock().unwrap();
        let peer = &mut peers[self.rank];
        ensure!(!peer.closed, "mock lane aborted");
        Ok((std::mem::take(&mut peer.completed), peer.received))
    }

    pub fn read(&mut self, header: &mut [u8], data: &mut [u8]) -> Result<()> {
        let peers = self.peers.lock().unwrap();
        let buffers = &peers[self.rank].rx;
        ensure!(buffers.len() == header.len() + data.len(), "mock RX length");
        let (head, body) = buffers.split_at(header.len());
        header.copy_from_slice(head);
        data.copy_from_slice(body);
        Ok(())
    }
}
