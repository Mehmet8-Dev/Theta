//! F32 projections. Device resources never escape an implementation.
pub mod profile;
use anyhow::{Result, ensure};

/// X[m,k] times W[n,k] transposed. Private dimensions protect device indexing.
#[derive(Clone, Copy)]
pub struct Projection<'a> {
    x: &'a [f32],
    w: &'a [f32],
    k: usize,
}
impl<'a> Projection<'a> {
    pub fn new(x: &'a [f32], w: &'a [f32], k: usize) -> Result<Self> {
        ensure!(
            k > 0 && !x.is_empty() && !w.is_empty() && x.len() % k == 0 && w.len() % k == 0,
            "invalid projection shape"
        );
        let (m, n) = (x.len() / k, w.len() / k);
        // Bound the C1 payload and shader dispatch before allocation or narrowing.
        ensure!(
            m <= 128 && n <= 512 && k <= 512,
            "outside C1 projection limits"
        );
        ensure!(
            x.iter().chain(w).all(|f| f.is_finite()),
            "nonfinite projection input"
        );
        Ok(Self { x, w, k })
    }
    pub fn inputs(self) -> (&'a [f32], &'a [f32]) {
        (self.x, self.w)
    }
    pub fn shape(self) -> (usize, usize, usize) {
        (self.x.len() / self.k, self.w.len() / self.k, self.k)
    }
}

/// Host-side submission and staging counters for one synchronous projection.
#[derive(Clone, Copy, Default)]
pub struct DispatchStats {
    pub writes: u64,
    pub readback: u64,
    /// Explicit device buffer copies, excluding timestamp instrumentation.
    pub copy_bytes: u64,
    pub submits: u64,
    pub submit_ns: u64,
    pub wait_ns: u64,
    pub kernel_ns: Option<u64>,
}

/// Resident Q/K/V projections, either one packed slot or three mixed formats.
/// The caller holds one opaque cache per sequence and layer.
pub struct Attention<'a> {
    pub slots: &'a [usize],
    pub output: usize,
    pub input: &'a [f32],
    pub heads: usize,
    pub kv: usize,
    pub dim: usize,
    pub pos: usize,
    pub capacity: usize,
    pub base: f32,
}

pub struct AttentionCacheConfig {
    pub context: usize,
    pub layers: usize,
    pub heads: usize,
    pub kv_heads: usize,
    pub dim: usize,
    pub base: f32,
    pub max_sequences: usize,
    pub workspace_budget: usize,
}

pub type DeviceCache = Box<dyn std::any::Any + Send>;

/// One GPU-resident projection row. Its lifetime pins the allocation while
/// the corresponding host values are sent to the peer.
pub type ReductionRow = Box<dyn std::any::Any + Send>;
pub enum ProjectionValues {
    Host(Vec<f32>),
    Mapped(Box<dyn DecoderRead>),
}
impl ProjectionValues {
    pub fn into_host(self) -> Vec<f32> {
        match self {
            Self::Host(v) => v,
            Self::Mapped(slot) => {
                let view = slot.read();
                let values = view.as_ref().as_ref();
                profile::count(|s| s.host_copy_bytes += std::mem::size_of_val(values) as u64);
                values.to_vec()
            }
        }
    }
}

pub type TensorProjection = std::pin::Pin<
    Box<dyn std::future::Future<Output = Result<(ProjectionValues, Vec<ReductionRow>)>> + Send>,
>;

pub type MappedProjection =
    std::pin::Pin<Box<dyn Future<Output = Result<Box<dyn DecoderRead>>> + Send>>;
pub type SequenceState = Box<dyn std::any::Any + Send>;
pub enum SequenceResidual<'a> {
    Initial(&'a [f32]),
    Resident(SequenceState),
}
pub type SequenceMerge = std::pin::Pin<Box<dyn Future<Output = Result<SequenceState>> + Send>>;

pub type SequencePack =
    std::pin::Pin<Box<dyn Future<Output = Result<(Box<dyn DecoderRead>, SequenceState)>> + Send>>;

pub enum Pending {
    Mapped(MappedProjection),
    Tensor(TensorProjection),
    Ready(Vec<f32>),
    Async(std::pin::Pin<Box<dyn std::future::Future<Output = Result<Vec<f32>>> + Send>>),
}
impl Pending {
    pub fn immediate(self) -> Result<Vec<f32>> {
        match self {
            Self::Ready(v) => Ok(v),
            Self::Async(_) | Self::Tensor(_) | Self::Mapped(_) => {
                anyhow::bail!("unexpected deferred projection")
            }
        }
    }
    pub async fn complete(self) -> Result<Vec<f32>> {
        match self {
            Self::Ready(v) => Ok(v),
            Self::Async(f) => f.await,
            Self::Mapped(f) => Ok(ProjectionValues::Mapped(f.await?).into_host()),
            Self::Tensor(f) => Ok(f.await?.0.into_host()),
        }
    }
}

#[derive(Default, Clone, Copy)]
pub struct PageStats {
    pub live: u64,
    pub peak: u64,
    pub allocations: u64,
    pub reused: u64,
    pub alloc_ns: u64,
}
/// Immutable projection handles and the two host RMSNorm scales.
pub struct DecoderLayer<'a> {
    /// One fused slot or three independent Q, K and V slots, in that order.
    pub qkv: Vec<usize>,
    pub output: usize,
    /// The packed SwiGLU handle or the independent dense gate handle.
    pub gate: usize,
    pub up: Option<usize>,
    pub down: usize,
    pub norms: [&'a [f32]; 2],
}

/// Per-layer handles for a device-resident chain. The FFN either uses one
/// packed SwiGLU matrix or two independent gate and up projections.
pub struct ChainLayer<'a> {
    pub qkv: &'a [usize],
    pub attention_output: usize,
    pub gate: usize,
    pub up: Option<usize>,
    pub down: usize,
    pub ffn: usize,
    pub norms: [&'a [f32]; 2],
}

pub struct ChainHead<'a> {
    pub matrix: usize,
    pub norm: &'a [f32],
    pub rows: usize,
}

pub struct ChainConfig<'a> {
    pub layers: &'a [ChainLayer<'a>],
    pub embedding: Option<(usize, usize)>,
    pub head: Option<ChainHead<'a>>,
    pub width: usize,
    pub eps: f32,
}

pub enum ChainInput<'a> {
    Token(usize),
    Activation(&'a [f32]),
}

pub enum ChainOutput<'a> {
    Discard,
    Activation(&'a mut [f32]),
    Token,
}

pub struct DecoderRow<'a> {
    pub input: Vec<f32>,
    pub pos: usize,
    pub capacity: usize,
    pub caches: Vec<&'a mut Option<DeviceCache>>,
}

/// Exclusive, CPU-writable activation window. Submission consumes the lease.
pub trait DecoderInput: std::any::Any + Send {
    fn hardware_buffer(&self) -> bool {
        false
    }
    fn metal_allocation(&self) -> Option<u64> {
        None
    }
    fn index(&self) -> usize;
    fn write(&mut self) -> Box<dyn AsMut<[f32]> + '_>;
}

pub use bytes::Bytes;
/// A completed mapping stays pinned through retransmission and final release.
pub trait DecoderRead: std::any::Any + Send {
    fn metal_allocation(&self) -> Option<u64> {
        None
    }
    fn into_bytes(self: Box<Self>) -> Bytes;
    fn read(&self) -> Box<dyn AsRef<[f32]> + '_>;
}

pub enum Residual<'a> {
    Host(&'a [f32]),
    Mapped(Box<dyn DecoderRead>),
}

pub enum DecoderResult {
    Mapped(Box<dyn DecoderRead>),
    Activations(Vec<Vec<f32>>),
    Tokens(Vec<u32>),
}

pub type DecoderOutput =
    std::pin::Pin<Box<dyn std::future::Future<Output = Result<DecoderResult>> + Send>>;

/// A single sequence owns its residual and rounded FFN contribution across TCP.
pub enum TensorInput {
    Start(Vec<f32>),
    Mapped(Box<dyn DecoderInput>),
    Continue {
        state: ReductionRow,
        peer: Box<dyn DecoderInput>,
        tag: u8,
    },
}
pub struct TensorStep<'a> {
    pub layer: usize,
    pub pos: usize,
    pub capacity: usize,
    pub cache: &'a mut Option<DeviceCache>,
    pub input: TensorInput,
}
pub enum TensorResult {
    Contribution {
        state: ReductionRow,
        tag: u8,
        data: Bytes,
    },
    Complete(Box<dyn DecoderRead>),
}
pub type TensorOutput =
    std::pin::Pin<Box<dyn std::future::Future<Output = Result<TensorResult>> + Send>>;
pub trait Backend: Send {
    fn driver(&self) -> &str {
        self.name()
    }
    fn recommended_working_set_bytes(&self) -> Option<u64> {
        None
    }
    fn tensor_wait(&self) -> Option<std::pin::Pin<Box<dyn Future<Output = ()> + Send>>> {
        None
    }
    fn configure_tensor_chain(&mut self, _format: &str) -> Result<bool> {
        Ok(false)
    }
    fn tensor_step(&mut self, _step: TensorStep<'_>) -> Result<TensorOutput> {
        anyhow::bail!("unsupported resident tensor execution")
    }

    /// Only enabled for two-rank tensor stages with full-vector exchanges.
    fn configure_reduction(&mut self, _width: usize) -> Result<bool> {
        Ok(false)
    }
    fn reduction_input(&mut self) -> Result<Box<dyn DecoderInput>> {
        anyhow::bail!("shared reduction unavailable")
    }
    fn submit_reduction(
        &mut self,
        _local: ReductionRow,
        _remote: Box<dyn DecoderInput>,
        _residual: Residual<'_>,
        _mirror: Option<&[f32]>,
    ) -> Result<DecoderOutput> {
        anyhow::bail!("shared reduction unavailable")
    }
    fn configure_sequence_int8(&mut self, _width: usize) -> Result<bool> {
        Ok(false)
    }
    fn sequence_int8_pack(
        &mut self,
        _rows: Vec<ReductionRow>,
        _owned: std::ops::Range<usize>,
        _residual: SequenceResidual<'_>,
    ) -> Result<(Box<dyn DecoderInput>, SequencePack)> {
        anyhow::bail!("GPU sequence packing unavailable")
    }
    fn sequence_int8_merge(
        &mut self,
        _state: SequenceState,
        _remote: Box<dyn DecoderInput>,
        _tag: u8,
    ) -> Result<SequenceMerge> {
        anyhow::bail!("GPU sequence reduction unavailable")
    }
    fn sequence_export(&mut self, _residual: SequenceState) -> Result<MappedProjection> {
        anyhow::bail!("GPU sequence readback unavailable")
    }
    fn sequence_normalize(
        &mut self,
        _host: &[f32],
        _resident: &mut Option<SequenceState>,
        _scale: &[f32],
        _eps: f32,
        _incoming: usize,
    ) -> Result<(Box<dyn DecoderInput>, MappedProjection)> {
        anyhow::bail!("resident sequence normalization unavailable")
    }
    fn sequence_receive_slot(&mut self, _incoming: usize) -> Result<Box<dyn DecoderInput>> {
        anyhow::bail!("resident sequence receive unavailable")
    }
    fn sequence_gathered(
        &mut self,
        _local: Box<dyn DecoderRead>,
        _remote: Box<dyn DecoderInput>,
        _local_first: bool,
    ) -> Result<SequenceState> {
        anyhow::bail!("resident sequence gather unavailable")
    }
    fn sequence_attention(
        &mut self,
        _op: Attention<'_>,
        _cache: &mut Option<DeviceCache>,
        _input: &SequenceState,
        _row: usize,
    ) -> Result<Pending> {
        anyhow::bail!("resident sequence attention unavailable")
    }
    fn sequence_ffn(
        &mut self,
        _gate: usize,
        _down: usize,
        _input: &SequenceState,
    ) -> Result<Pending> {
        anyhow::bail!("resident sequence FFN unavailable")
    }
    /// Device workspace consumed by the chain, charged to the stage budget.
    fn configure_layer_chain(&mut self, _config: ChainConfig<'_>, _budget: usize) -> Result<usize> {
        anyhow::bail!("unsupported resident layer chain")
    }
    fn run_layer_chain(
        &mut self,
        _input: ChainInput<'_>,
        _output: ChainOutput<'_>,
        _pos: usize,
        _capacity: usize,
        _caches: &mut [&mut Option<DeviceCache>],
    ) -> Result<Option<u32>> {
        anyhow::bail!("unsupported resident layer chain")
    }
    fn chain_head(&mut self, _input: &[f32], _score: bool) -> Result<Option<(u32, f32)>> {
        Ok(None)
    }

    /// Zero indicates that the original per-projection path must be used.
    fn configure_decoder(
        &mut self,
        _layers: &[DecoderLayer<'_>],
        _heads: usize,
        _kv: usize,
        _base: f32,
        _eps: f32,
        _head: Option<(usize, &[f32])>,
    ) -> Result<usize> {
        Ok(0)
    }
    /// Require that resident activation slots can also be registered with
    /// the transport. Unsupported adapters fail before admitting requests.
    fn require_shared_decoder(&mut self) -> Result<()> {
        anyhow::bail!("backend has no shared decoder buffers")
    }
    fn decoder_wait(
        &self,
    ) -> Option<std::pin::Pin<Box<dyn std::future::Future<Output = ()> + Send>>> {
        None
    }
    fn decoder_input(&mut self, _rows: usize) -> Result<Option<Box<dyn DecoderInput>>> {
        Ok(None)
    }
    fn submit_mapped(
        &mut self,
        _rows: Vec<DecoderRow<'_>>,
        _predict: bool,
        _input: Box<dyn DecoderInput>,
    ) -> Result<DecoderOutput> {
        anyhow::bail!("unsupported mapped decoder")
    }
    fn submit_decoder(
        &mut self,
        _rows: Vec<DecoderRow<'_>>,
        _predict: bool,
    ) -> Result<DecoderOutput> {
        anyhow::bail!("unsupported resident decoder")
    }
    /// Register a logical resident projection at model load. Backends that can
    /// dispatch several stripes may return a synthetic handle.
    fn attention_matrix(&mut self, slots: &[usize]) -> Result<Option<usize>> {
        Ok(match slots {
            [id] => Some(*id),
            _ => None,
        })
    }
    fn configure_attention_cache(&mut self, _config: AttentionCacheConfig) -> Result<()> {
        Ok(())
    }
    /// Return an exclusive device lease per local layer, in layer order.
    fn reserve_attention_cache(&mut self, _capacity: usize) -> Result<Option<Vec<DeviceCache>>> {
        Ok(None)
    }
    /// Backends with caller-owned output may finish without allocating a result.
    fn attention_into(
        &mut self,
        _op: Attention<'_>,
        _cache: &mut Option<DeviceCache>,
        _output: &mut [f32],
    ) -> Result<bool> {
        Ok(false)
    }
    fn set_kv_context(&mut self, _context: usize) {}
    fn page_stats(&self) -> PageStats {
        PageStats::default()
    }
    fn attention_limit(&self, _qkv: &[usize], _out: usize, _width: usize, _dim: usize) -> usize {
        1
    }
    fn submit_attention_rows(
        &mut self,
        _ops: &[Attention<'_>],
        _caches: &mut [&mut Option<DeviceCache>],
    ) -> Result<Pending> {
        anyhow::bail!("unsupported attention batch")
    }
    fn batch_limit(&self, _gate: usize, _down: usize) -> usize {
        1
    }
    fn submit_ffn_rows(&mut self, _gate: usize, _down: usize, _rows: &[&[f32]]) -> Result<Pending> {
        anyhow::bail!("unsupported disjoint FFN batch")
    }
    fn submit_batch(
        &mut self,
        _gate: usize,
        _down: usize,
        _x: &[f32],
        _rows: usize,
    ) -> Result<Pending> {
        anyhow::bail!("unsupported FFN batch")
    }
    fn trim_idle(&mut self) {}
    fn set_kv_budget(&mut self, _bytes: usize) {}
    fn submit_attention(
        &mut self,
        op: Attention<'_>,
        cache: &mut Option<DeviceCache>,
    ) -> Result<Option<Pending>> {
        Ok(self.attention(op, cache)?.map(Pending::Ready))
    }
    fn submit_gated_down(&mut self, gate: usize, down: usize, x: &[f32]) -> Result<Pending> {
        self.gated_down(gate, down, x).map(Pending::Ready)
    }
    /// None is allowed only before the first KV write. A live sequence
    /// must never silently resume using an empty host cache.
    fn attention(
        &mut self,
        _op: Attention<'_>,
        _cache: &mut Option<DeviceCache>,
    ) -> Result<Option<Vec<f32>>> {
        Ok(None)
    }
    /// Return the winning local row and its finite FP32 logit.
    fn greedy_score(&mut self, _slot: usize, _x: &[f32]) -> Result<Option<(usize, f32)>> {
        Ok(None)
    }
    /// Greedy vocabulary projection. Equal scores choose the smaller global ID.
    fn greedy_pair(&mut self, _slot: usize, _x: &[f32]) -> Result<Option<[u32; 2]>> {
        Ok(None)
    }
    fn greedy(&mut self, _slot: usize, _x: &[f32]) -> Result<Option<usize>> {
        Ok(None)
    }
    fn trace_dispatch(&mut self, _enabled: bool) {}
    fn take_dispatch(&mut self) -> Option<DispatchStats> {
        None
    }

    /// Upload immutable row-major weights once. The handle belongs to this device.
    fn pin_rows(&mut self, _w: &[f32], _k: usize) -> Result<usize> {
        anyhow::bail!("resident weights unavailable")
    }
    fn dense_stripe_rows(&self, columns: usize) -> usize {
        dense_stripe_rows(columns)
    }
    /// Packed GGUF rows, optionally gate rows followed by matching up rows.
    fn pin_quant(&mut self, _bytes: &[u8], _k: usize, _kind: u32, _gated: bool) -> Result<usize> {
        anyhow::bail!("packed weights unavailable")
    }
    /// Run a packed SwiGLU projection and its down projection without host staging.
    fn gated_down(&mut self, gate: usize, down: usize, x: &[f32]) -> Result<Vec<f32>> {
        let h = self.matvec(gate, x)?;
        self.matvec(down, &h)
    }
    fn gated_down_into(
        &mut self,
        gate: usize,
        down: usize,
        x: &[f32],
        output: &mut [f32],
    ) -> Result<()> {
        let values = self.gated_down(gate, down, x)?;
        anyhow::ensure!(values.len() == output.len(), "invalid FFN output shape");
        output.copy_from_slice(&values);
        Ok(())
    }
    fn matvec_into(&mut self, slot: usize, x: &[f32], output: &mut [f32]) -> Result<()> {
        let values = self.matvec(slot, x)?;
        anyhow::ensure!(
            values.len() == output.len(),
            "invalid projection output shape"
        );
        output.copy_from_slice(&values);
        Ok(())
    }
    fn matvec(&mut self, _slot: usize, _x: &[f32]) -> Result<Vec<f32>> {
        anyhow::bail!("unknown weight handle")
    }
    /// None selects the reference implementation for this operation.
    fn kernel(&mut self, _: Kernel<'_>) -> Result<Option<Vec<f32>>> {
        Ok(None)
    }
    /// Outstanding temporary tensor reservations after synchronous dispatch.
    fn active_bytes(&self) -> usize {
        0
    }
    fn name(&self) -> &str;
    fn multiply(&mut self, p: Projection<'_>) -> Result<Vec<f32>>;
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn rejects_unsafe_dispatches() {
        for (x, k) in [
            (&[][..], 1),
            (&[1.][..], 0),
            (&[1.][..], 2),
            (&[f32::NAN][..], 1),
            (&[0.; 129][..], 1),
        ] {
            assert!(Projection::new(x, &[1.], k).is_err());
        }
        assert!(Projection::new(&[1.], &[0.; 513], 1).is_err());
    }
}

/// Additional transformer operations. The validation boundary is shared by
/// both hardware APIs. A GPU receives only bounded, complete F32 buffers.
#[derive(Clone, Copy)]
pub enum Op {
    Add,
    SwiGlu,
    RmsNorm,
    Rotary,
    Attention { heads: usize, offset: usize },
}

#[derive(Clone, Copy)]
pub struct Kernel<'a> {
    x: &'a [f32],
    aux: &'a [f32],
    args: [u32; 4],
}
impl<'a> Kernel<'a> {
    pub fn new(op: Op, x: &'a [f32], aux: &'a [f32]) -> Result<Self> {
        let count = x.len();
        ensure!((1..=128 * 512).contains(&count), "invalid kernel length");
        let (code, n, k, expected) = match op {
            Op::Add => (1, 0, 0, count),
            Op::SwiGlu => (2, 0, 0, count),
            Op::RmsNorm => {
                ensure!(count % 64 == 0, "invalid RMS row");
                (3, 0, 0, 64)
            }
            Op::Rotary => {
                ensure!(count % 8 == 0, "invalid rotary head");
                (4, 0, 0, count)
            }
            Op::Attention { heads, offset } => {
                ensure!(
                    matches!(heads, 2 | 4 | 6 | 8) && count % (8 * heads) == 0,
                    "invalid attention shape"
                );
                let rows = count / (8 * heads);
                ensure!(offset < 128 && offset + rows <= 128, "invalid KV cursor");
                (5, heads, offset, (offset + rows) * 8 * heads)
            }
        };
        ensure!(
            aux.len() == expected && x.iter().chain(aux).all(|v| v.is_finite()),
            "invalid kernel input"
        );
        Ok(Self {
            x,
            aux,
            args: [count as u32, n as u32, k as u32, code],
        })
    }
    pub fn buffers(self) -> (&'a [f32], &'a [f32], [u32; 4]) {
        (self.x, self.aux, self.args)
    }
}

/// RMS is row-wise, rotary is pair-wise and attention runs once per head.
pub fn threads(count: u32, op: u32) -> u32 {
    count
        / match op {
            3 => 64,
            4 => 2,
            5 => 8,
            _ => 1,
        }
}

#[cfg(test)]
mod kernel_tests {
    use super::*;

    #[test]
    fn rejects_bad_rows_and_out_of_bounds_cache_reads() {
        assert!(Kernel::new(Op::Add, &[1.], &[]).is_err());
        assert!(Kernel::new(Op::SwiGlu, &[f32::NAN], &[1.]).is_err());
        assert!(Kernel::new(Op::RmsNorm, &[0.; 63], &[0.; 64]).is_err());
        assert!(Kernel::new(Op::Rotary, &[1.; 9], &[2.; 9]).is_err());
        let valid = Op::Attention {
            heads: 2,
            offset: 127,
        };
        assert!(Kernel::new(valid, &[0.; 16], &[0.; 2048]).is_ok());
        assert!(Kernel::new(valid, &[0.; 16], &[0.; 2047]).is_err());
        assert!(Kernel::new(valid, &[0.; 32], &[0.; 2064]).is_err());
        for heads in [0, 1, 3, usize::MAX] {
            assert!(Kernel::new(Op::Attention { heads, offset: 0 }, &[0.; 16], &[0.; 16]).is_err());
        }
    }
}

/// Default upload bound used by backends that retain the baseline staging size.
pub fn dense_stripe_rows(columns: usize) -> usize {
    (4usize * 1024 * 1024)
        .checked_div(columns)
        .unwrap_or(0)
        .min(65536)
}

pub fn stripe(w: &[f32], k: usize) -> Result<usize> {
    stripe_with_row_limit(w, k, dense_stripe_rows(k))
}

pub fn stripe_with_row_limit(w: &[f32], k: usize, max_rows: usize) -> Result<usize> {
    ensure!(
        (1..=65536).contains(&k)
            && !w.is_empty()
            && w.len() % k == 0
            && w.len() / k <= max_rows
            && w.iter().all(|x| x.is_finite()),
        "invalid resident matrix"
    );
    Ok(w.len() / k)
}

/// Validate the exact storage footprint before indexing a packed device buffer.
pub fn quant_rows(bytes: usize, k: usize, kind: u32, gated: bool) -> Result<usize> {
    let (block, size) = match kind {
        6 => (32, 22),
        8 => (32, 34),
        12 => (256, 144),
        14 => (256, 210),
        _ => anyhow::bail!("unsupported GPU format"),
    };
    ensure!(
        (1..=65536).contains(&k) && k % block == 0 && bytes <= 64 << 20,
        "invalid packed shape"
    );
    let step = (k / block) * size * if gated { 2 } else { 1 };
    let n = bytes / step;
    ensure!(
        bytes % step == 0 && (1..=65535).contains(&n),
        "invalid packed row count"
    );
    Ok(n)
}
