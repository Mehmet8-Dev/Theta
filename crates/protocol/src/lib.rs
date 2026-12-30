//! The only crate that owns the generated v1 bindings.
use infer_core::{
    BootId, Budget, Epoch, Error, NodeId, PROTOCOL_MAJOR, Registration, RunId, TransferPlan,
};

pub const MODEL_STAGE_RDMA_CAPABILITY: &str = "model-stage-rdma-v1";
pub const MODEL_STAGE_CAPABILITY: &str = "model-stage-v1";

pub fn model_stage_backend(value: &str) -> bool {
    matches!(
        value,
        "cpu" | "metal:0" | "vulkan:0" | "vulkan:1" | "cuda:0"
    )
}

pub mod inference {
    pub mod v1 {
        tonic::include_proto!("infer.inference.v1");
    }
}
pub mod model {
    pub mod v1 {
        tonic::include_proto!("infer.model.v1");
    }
}
pub mod cluster {
    pub mod v1 {
        tonic::include_proto!("infer.cluster.v1");
    }
}
pub mod worker {
    pub mod v1 {
        tonic::include_proto!("infer.worker.v1");
    }
}

impl From<&cluster::v1::Budget> for Budget {
    fn from(b: &cluster::v1::Budget) -> Self {
        Self {
            available_bytes: b.available_bytes,
            user_limit_bytes: b.user_limit_bytes,
            reserve_bytes: b.reserve_bytes,
        }
    }
}

impl TryFrom<&cluster::v1::RegisterRequest> for Registration {
    type Error = Error;
    fn try_from(req: &cluster::v1::RegisterRequest) -> Result<Self, Error> {
        if req.protocol_major != PROTOCOL_MAJOR {
            return Err(Error::Version);
        }
        let node_id = NodeId::try_from(req.node_id.as_slice())?;
        let boot_id = BootId::try_from(req.boot_id.as_slice())?;
        let caps = req.capabilities.as_ref().ok_or(Error::InvalidBudget)?;
        if caps.cpu_threads == 0 {
            return Err(Error::InvalidBudget);
        }
        let budget = caps.budget.as_ref().ok_or(Error::InvalidBudget)?.into();
        Ok(Self {
            node_id,
            boot_id,
            cpu_threads: caps.cpu_threads,
            budget,
        })
    }
}

/// Validate against the authenticated worker and current lease before reserving any buffers.
pub fn validate_prepare(
    req: &worker::v1::Prepare,
    me: NodeId,
    epoch: Epoch,
    budget: Budget,
) -> Result<TransferPlan, Error> {
    epoch.require(req.epoch)?;
    budget.check_payload(req.payload_bytes)?;
    let run_id = RunId::try_from(req.run_id.as_slice())?;
    let plan_hash = req
        .plan_hash
        .as_slice()
        .try_into()
        .map_err(|_| Error::InvalidPlan)?;
    if req.timeout_ms == 0 || !(2..=256).contains(&req.peers.len()) {
        return Err(Error::InvalidPlan);
    }
    let mut peers = Vec::with_capacity(req.peers.len());
    for peer in &req.peers {
        let node = NodeId::try_from(peer.as_slice())?;
        if peers.contains(&node) {
            return Err(Error::InvalidPlan);
        }
        peers.push(node);
    }
    if peers.get(req.rank as usize) != Some(&me) {
        return Err(Error::Unauthorized);
    }
    Ok(TransferPlan {
        run_id,
        epoch,
        plan_hash,
        rank: req.rank,
        peers,
        payload_bytes: req.payload_bytes,
        timeout_ms: req.timeout_ms,
    })
}
