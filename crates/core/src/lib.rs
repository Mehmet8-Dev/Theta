//! Domain values shared by the coordinator and workers. No wire or storage types.
use std::{fmt, num::NonZeroU64};

pub const PROTOCOL_MAJOR: u32 = 1;
pub const MAX_PAYLOAD_BYTES: u64 = 16 * 1024 * 1024;

#[derive(Debug, Copy, Clone, PartialEq, Eq)]
pub enum Error {
    Version,
    InvalidId,
    InvalidBudget,
    InvalidPlan,
    Stale,
    BadFrame,
    Budget,
    Unauthorized,
    Timeout,
    PeerLost,
    Cancelled,
}
impl fmt::Display for Error {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "{self:?}")
    }
}
impl std::error::Error for Error {}

macro_rules! identifier {
    ($name:ident) => {
        #[derive(Debug, Copy, Clone, PartialEq, Eq, Hash, PartialOrd, Ord)]
        pub struct $name([u8; 16]);
        impl TryFrom<&[u8]> for $name {
            type Error = Error;
            fn try_from(raw: &[u8]) -> Result<Self, Error> {
                let bytes: [u8; 16] = raw.try_into().map_err(|_| Error::InvalidId)?;
                if bytes == [0; 16] {
                    return Err(Error::InvalidId);
                }
                Ok(Self(bytes))
            }
        }
        impl $name {
            pub fn as_bytes(&self) -> &[u8; 16] {
                &self.0
            }
        }
    };
}
identifier!(NodeId);
identifier!(BootId);
identifier!(SessionId);
identifier!(RunId);

#[derive(Debug, Copy, Clone, PartialEq, Eq, PartialOrd, Ord)]
pub struct Epoch(NonZeroU64);
impl Epoch {
    pub fn new(value: u64) -> Result<Self, Error> {
        NonZeroU64::new(value).map(Self).ok_or(Error::Stale)
    }
    pub fn get(self) -> u64 {
        self.0.get()
    }
    pub fn require(self, value: u64) -> Result<(), Error> {
        if self.get() == value {
            Ok(())
        } else {
            Err(Error::Stale)
        }
    }
}

#[derive(Debug, Copy, Clone, PartialEq, Eq)]
pub struct Budget {
    pub available_bytes: u64,
    pub user_limit_bytes: u64,
    pub reserve_bytes: u64,
}
impl Budget {
    pub fn usable_bytes(self) -> u64 {
        self.available_bytes
            .min(self.user_limit_bytes)
            .saturating_sub(self.reserve_bytes)
    }
    pub fn check_payload(self, bytes: u64) -> Result<(), Error> {
        if !(1..=MAX_PAYLOAD_BYTES).contains(&bytes) {
            return Err(Error::BadFrame);
        }
        if bytes > self.usable_bytes() {
            return Err(Error::Budget);
        }
        Ok(())
    }
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Registration {
    pub node_id: NodeId,
    pub boot_id: BootId,
    pub cpu_threads: u32,
    pub budget: Budget,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct TransferPlan {
    pub run_id: RunId,
    pub epoch: Epoch,
    pub plan_hash: [u8; 32],
    pub rank: u32,
    pub peers: Vec<NodeId>,
    pub payload_bytes: u64,
    pub timeout_ms: u32,
}
