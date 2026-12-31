//! Resident linear maps and a request-local grouped-query decoder.
use anyhow::{Context, Result, ensure};
use infer_backend::Backend;
use infer_cpu::packed;
use serde::Deserialize;
use sha2::{Digest, Sha256};
use std::{collections::BTreeMap, io::Read, time::Instant};

#[derive(Deserialize)]
pub struct Spec {
    pub dim: usize,
    pub heads: usize,
    pub kv: usize,
    pub ffn: usize,
    pub vocab: usize,
    pub layers: usize,
    pub context: usize,
    pub eps: f32,
    pub base: f32,
    pub eos: usize,
    pub tied: bool,
}
#[derive(Deserialize)]
pub struct Tensor {
    pub name: String,
    pub kind: u32,
    pub cols: usize,
    pub rows: usize,
}
#[derive(Deserialize)]
pub struct TensorLayout {
    #[serde(default)]
    pub replicate_attention: bool,
    pub kv_cut: usize,
    pub ffn_cuts: Vec<usize>,
    #[serde(default)]
    pub ffn_spans: Vec<usize>,
}
#[derive(Deserialize)]
pub struct Plan {
    #[serde(default)]
    pub sequence_parallel: bool,
    pub(super) handoff: Option<super::kv_handoff::Config>,
    #[serde(default)]
    pub prefix_cache: bool,
    #[serde(default)]
    pub collective: Option<String>,
    #[serde(default)]
    pub ane_bundle: Option<std::path::PathBuf>,
    #[serde(default)]
    pub ane_tensor_bundles: Option<[std::path::PathBuf; 2]>,
    #[serde(default)]
    pub metal4_ml_bundle: Option<std::path::PathBuf>,
    #[serde(default)]
    pub ane_auto: bool,
    #[serde(default)]
    pub rdma_ports: Vec<String>,
    #[serde(default)]
    pub rdma_edges: Vec<[(usize, String); 2]>,
    #[serde(default)]
    pub mac_ips: Vec<std::net::Ipv4Addr>,
    #[serde(default)]
    pub rdma_direct: bool,
    #[serde(default)]
    pub usb_bridge: Option<[std::net::Ipv4Addr; 2]>,
    #[serde(default)]
    pub usb_paths: Vec<[std::net::Ipv4Addr; 2]>,
    pub activation: Option<String>,
    #[serde(default)]
    pub thermal: bool,
    pub reduce_block: Option<usize>,
    pub vocab_shards: Option<String>,
    pub head_cut: Option<usize>,
    pub tensor_layout: Option<TensorLayout>,
    #[serde(default)]
    pub direct: bool,
    #[serde(default)]
    pub tensor: bool,
    pub hub: std::net::SocketAddr,
    pub spec: Spec,
    pub cuts: Vec<usize>,
    pub split: Vec<usize>,
    pub weights: Vec<Vec<Tensor>>,
    pub hashes: Vec<String>,
    pub pins: Vec<String>,
}
impl Plan {
    pub fn collective_algorithm(&self) -> Option<infer_transport::collective::Algorithm> {
        use infer_transport::collective::Algorithm;
        match self.collective.as_deref() {
            Some("ring") => Some(Algorithm::Ring),
            Some("recursive") => Some(Algorithm::Recursive),
            Some("tree") => Some(Algorithm::Tree),
            _ => None,
        }
    }

    pub fn sequence_dma(&self) -> bool {
        self.sequence_parallel && self.rdma_direct
    }

    pub fn activation_capacity(&self) -> usize {
        self.spec.dim * if self.sequence_parallel { 16 } else { 4 }
    }

    pub fn uses_rdma(&self) -> bool {
        !self.rdma_ports.is_empty() || !self.rdma_edges.is_empty()
    }

    pub fn rdma_links(&self, rank: usize) -> Vec<(usize, &str)> {
        if let Some(port) = self.rdma_ports.get(rank) {
            return vec![(1 - rank, port)];
        }
        let mut links: Vec<_> = self
            .rdma_edges
            .iter()
            .filter_map(|[(a, x), (b, y)]| {
                if rank == *a {
                    Some((*b, x.as_str()))
                } else if rank == *b {
                    Some((*a, y.as_str()))
                } else {
                    None
                }
            })
            .collect();
        links.sort_unstable();
        links
    }

    pub fn replicated_attention(&self) -> bool {
        self.tensor
            && self
                .tensor_layout
                .as_ref()
                .is_some_and(|t| t.replicate_attention)
    }

    pub fn local_kv(&self, rank: usize) -> usize {
        if !self.tensor || self.replicated_attention() {
            return self.spec.kv;
        }
        let cut = self
            .tensor_layout
            .as_ref()
            .map_or(self.spec.kv / 2, |t| t.kv_cut);
        if rank == 0 { cut } else { self.spec.kv - cut }
    }
    pub fn check(&self, rank: usize) -> Result<()> {
        let a = &self.spec;
        let n = self.weights.len();
        ensure!(
            self.collective.is_none()
                || (self.collective_algorithm().is_some()
                    && self.tensor
                    && (2..=4).contains(&n)
                    && a.dim >= n
                    && (self.collective.as_deref() == Some("ring")
                        || self.activation.as_deref().unwrap_or("fp32") == "fp32")
                    && !self.uses_rdma()
                    && self.usb_paths.is_empty()
                    && self.reduce_block.is_none()),
            "alternate collective requires two to four TCP tensor ranks and allows compact encoding on ring only"
        );
        if !self.mac_ips.is_empty() {
            ensure!(
                n >= 2 && self.mac_ips.len() == n - 1 && self.usb_paths.is_empty(),
                "invalid Mac TCP address plan"
            );
            let mut addresses = std::collections::BTreeSet::new();
            let std::net::IpAddr::V4(hub) = self.hub.ip() else {
                anyhow::bail!("Mac TCP plans require an IPv4 hub");
            };
            for ip in std::iter::once(hub).chain(self.mac_ips.iter().copied()) {
                ensure!(
                    !ip.is_loopback()
                        && !ip.is_multicast()
                        && !ip.is_unspecified()
                        && addresses.insert(ip),
                    "unsafe or duplicate Mac TCP address"
                );
            }
        }

        ensure!(
            !self.rdma_direct
                || (!self.rdma_ports.is_empty()
                    && (!self.tensor
                        || (self.sequence_dma()
                            && self.activation.as_deref() == Some("int8")
                            && self.reduce_block.is_none()))
                    && self.head_cut.is_none()
                    && self.ane_bundle.is_none()
                    && self.ane_tensor_bundles.is_none()
                    && self.metal4_ml_bundle.is_none()),
            "direct RDMA requires a two-rank resident Metal pipeline or INT8 sequence TP"
        );
        ensure!(
            !self.uses_rdma()
                || (cfg!(all(target_os = "macos", target_arch = "aarch64"))
                    && (2..=4).contains(&n)
                    && self.mac_ips.len() == n - 1
                    && self.usb_paths.is_empty()
                    && self.split.is_empty()
                    && (self.sequence_dma()
                        || self.activation.as_deref().unwrap_or("fp32") == "fp32")),
            "invalid Thunderbolt topology or activation format"
        );
        ensure!(
            self.rdma_ports.is_empty()
                || (n == 2 && self.rdma_ports.len() == 2 && self.rdma_edges.is_empty()),
            "two-rank Thunderbolt port plan is invalid"
        );
        if !self.rdma_edges.is_empty() {
            use std::collections::BTreeSet;
            let expected: BTreeSet<_> = if !self.tensor && self.direct {
                (0..n - 1)
                    .map(|rank| (rank, rank + 1))
                    .chain([(0, n - 1)])
                    .collect()
            } else if (!self.tensor || self.replicated_attention()) && !self.direct {
                (1..n).map(|peer| (0, peer)).collect()
            } else {
                anyhow::bail!(
                    "multi-rank Thunderbolt requires an FFN star, pipeline star or pipeline ring"
                );
            };
            let mut pairs = BTreeSet::new();
            let mut ports = BTreeSet::new();
            ensure!(
                n >= 3
                    && self.rdma_edges.iter().all(|[(a, x), (b, y)]| {
                        pairs.insert((*a, *b)) && ports.insert((*a, x)) && ports.insert((*b, y))
                    })
                    && pairs == expected,
                "missing, duplicate or unused Thunderbolt edge"
            );
        }
        ensure!(
            (1..=4).contains(&n) && rank < n && self.hashes.len() == n && self.pins.len() == n,
            "invalid ranks"
        );
        ensure!(
            (1..=256).contains(&a.layers)
                && (1..=16384).contains(&a.dim)
                && (1..=65536).contains(&a.ffn)
                && (1..=262144).contains(&a.vocab)
                && a.eos < a.vocab
                && (1..=8192).contains(&a.context)
                && a.heads > 0
                && a.kv > 0
                && a.heads % a.kv == 0
                && a.dim % a.heads == 0
                && (a.dim / a.heads) % 2 == 0
                && a.base.is_finite()
                && a.base >= 1.
                && a.eps > 0.
                && a.eps.is_finite(),
            "unsupported decoder geometry"
        );
        if let Some(cut) = self.head_cut {
            ensure!(
                n == 2
                    && !self.tensor
                    && !self.direct
                    && self.split.is_empty()
                    && self.cuts == [0, a.layers, a.layers]
                    && self.tensor_layout.is_none()
                    && self.reduce_block.is_none()
                    && self.activation.is_none()
                    && self.vocab_shards.as_deref() == Some("rank0")
                    && cut >= 2
                    && cut <= a.vocab.saturating_sub(2),
                "invalid head split"
            );
            return Ok(());
        }
        ensure!(
            self.tensor || (self.reduce_block.is_none() && self.vocab_shards.is_none()),
            "tensor features without tensor plan"
        );
        if let Some(mode) = &self.vocab_shards {
            ensure!(
                matches!(mode.as_str(), "pc" | "rank0") && a.vocab >= 2,
                "invalid vocabulary split"
            );
        }
        if self.tensor {
            ensure!(
                (n == 2
                    || (n > 2
                        && self.replicated_attention()
                        && self.vocab_shards.is_none()
                        && self.activation.as_deref().unwrap_or("fp32") == "fp32"))
                    && !self.direct
                    && self.tensor_layout.as_ref().is_none_or(|t| if n == 2 {
                        t.ffn_spans.is_empty()
                    } else {
                        t.ffn_spans.len() == n + 1
                            && t.ffn_spans[0] == 0
                            && t.ffn_spans[n] == a.ffn
                            && t.ffn_spans.windows(2).all(|w| w[0] < w[1])
                    })
                    && match &self.tensor_layout {
                        Some(t) =>
                            (if t.replicate_attention {
                                t.kv_cut == 0
                            } else {
                                (1..a.kv).contains(&t.kv_cut)
                            }) && t.ffn_cuts.len() == a.layers
                                && t.ffn_cuts.iter().all(|v| (1..a.ffn).contains(v)),
                        None => a.kv % 2 == 0 && a.ffn % 2 == 0,
                    }
                    && self.cuts.is_empty()
                    && self.split.is_empty(),
                "invalid tensor plan"
            );
            return Ok(());
        }
        for (i, (cuts, end)) in [(&self.cuts, a.layers), (&self.split, a.ffn)]
            .into_iter()
            .enumerate()
        {
            if i == 1 && cuts.is_empty() {
                continue;
            }
            ensure!(
                cuts.len() == n + 1
                    && cuts[0] == 0
                    && cuts[n] == end
                    && cuts.windows(2).all(|c| c[0] < c[1]),
                "invalid cuts"
            );
        }
        Ok(())
    }
}

enum Weights {
    Dense(Vec<f32>),
    Packed(u32, Vec<u8>),
    Resident(Vec<usize>),
}
struct Matrix {
    n: usize,
    k: usize,
    w: Weights,
    tile_rows: usize,
}
impl Matrix {
    fn dense_tile(dev: &dyn Backend, columns: usize, staging_bytes: usize) -> Result<usize> {
        let rows = dev
            .dense_stripe_rows(columns)
            .min(infer_backend::dense_stripe_rows(columns).max(staging_bytes / 4 / columns));
        ensure!(rows > 0, "dense matrix row exceeds device binding capacity");
        Ok(rows)
    }

    fn read(
        t: &Tensor,
        b: &mut Vec<u8>,
        dev: &mut dyn Backend,
        gpu: bool,
        staging_bytes: usize,
    ) -> Result<Self> {
        let (k, n) = (t.cols, t.rows);
        let stride = packed::stride(t.kind, k)?;
        let mut tile_rows = n;
        let w = if !gpu && (n == 1 || t.kind == 0) {
            let mut row = vec![0.; k * n];
            packed::unpack(t.kind, b, &mut row)?;
            Weights::Dense(row)
        } else if gpu && matches!(t.kind, 6 | 8 | 12 | 14) {
            let gated = t.name.ends_with(".ffn_swiglu");
            ensure!(!gated || n % 2 == 0, "unpaired FFN rows");
            let mut slots = vec![];
            let tile = ((64 << 20) / stride).min(65535);
            ensure!(!gated || n <= tile, "oversized fused FFN");
            for bytes in b.chunks(tile * stride) {
                slots.push(dev.pin_quant(bytes, k, t.kind, gated)?);
            }
            return Ok(Self {
                k,
                n: if gated { n / 2 } else { n },
                w: Weights::Resident(slots),
                tile_rows: if gated { n / 2 } else { tile },
            });
        } else if gpu {
            let tile = Self::dense_tile(dev, k, staging_bytes)?;
            tile_rows = tile;
            let mut slots = vec![];
            for block in b.chunks(tile * stride) {
                let mut w = vec![0.; block.len() / stride * k];
                packed::unpack(t.kind, block, &mut w)?;
                slots.push(dev.pin_rows(&w, k)?);
            }
            Weights::Resident(slots)
        } else {
            Weights::Packed(t.kind, std::mem::take(b))
        };
        Ok(Self { k, n, w, tile_rows })
    }
    fn read_row(&self, i: usize, row: &mut [f32]) -> Result<()> {
        ensure!(i < self.n && row.len() == self.k, "invalid matrix row");
        match &self.w {
            Weights::Dense(w) => row.copy_from_slice(&w[i * self.k..(i + 1) * self.k]),
            Weights::Packed(t, w) => {
                let step = packed::stride(*t, self.k)?;
                packed::unpack(*t, &w[i * step..(i + 1) * step], row)?;
            }
            _ => anyhow::bail!("embedding table not on host"),
        }
        Ok(())
    }
}
#[derive(Default)]
pub struct Cache {
    device: Option<infer_backend::DeviceCache>,
    capacity: usize,
    pub(super) cursor: usize,
    pages: Vec<super::pages::Page>,
}
impl Cache {
    pub fn new(capacity: usize) -> Self {
        Self {
            capacity,
            ..Default::default()
        }
    }
    pub(super) fn share_prefix(&self, length: usize) -> Result<Vec<super::pages::Page>> {
        Ok(self
            .pages
            .get(..length)
            .context("missing committed host KV prefix")?
            .to_vec())
    }

    pub(super) fn restore_prefix(&mut self, pages: Vec<super::pages::Page>) {
        self.cursor = pages.len();
        self.pages.extend(pages);
    }

    pub fn truncate(&mut self, pos: usize) {
        self.cursor = self.cursor.min(pos);
        self.pages.truncate(pos);
    }
}
use super::dag::{Graph, Workers};
use infer_backend::Pending;
use std::sync::{Arc, Mutex};
#[derive(Clone, Copy, PartialEq, Eq)]
pub enum Phase {
    Attention(usize),
    Ffn(usize),
}

fn packed_slot(weights: &BTreeMap<String, Matrix>, name: &str) -> Option<usize> {
    match &weights.get(name)?.w {
        Weights::Resident(ids) if ids.len() == 1 => Some(ids[0]),
        _ => None,
    }
}

struct LayerWeights {
    attn_norm: String,
    ffn_norm: String,
    q: String,
    k: String,
    v: String,
    qkv: String,
    attn_output: String,
    gate: String,
    up: String,
    down: String,
    swiglu: String,
    resident_attention: Option<(Vec<usize>, usize)>,
}

fn resident_matrix(device: &mut dyn Backend, matrix: Option<&Matrix>) -> Result<Option<usize>> {
    match matrix.map(|matrix| &matrix.w) {
        Some(Weights::Resident(stripes)) => device.attention_matrix(stripes),
        _ => Ok(None),
    }
}

impl LayerWeights {
    fn new(
        layer: usize,
        weights: &BTreeMap<String, Matrix>,
        device: &mut dyn Backend,
    ) -> Result<Self> {
        let key = |operator| format!("blk.{layer}.{operator}");
        let attn_output = key("attn_output");
        let mut register = |name: &str| resident_matrix(device, weights.get(name));
        let resident_attention = if let Some(output) = register(&attn_output)? {
            if let Some(qkv) = register(&key("attn_qkv"))? {
                Some((vec![qkv], output))
            } else {
                match (
                    register(&key("attn_q"))?,
                    register(&key("attn_k"))?,
                    register(&key("attn_v"))?,
                ) {
                    (Some(q), Some(k), Some(v)) => Some((vec![q, k, v], output)),
                    _ => None,
                }
            }
        } else {
            None
        };
        Ok(Self {
            attn_norm: key("attn_norm"),
            ffn_norm: key("ffn_norm"),
            q: key("attn_q"),
            k: key("attn_k"),
            v: key("attn_v"),
            qkv: key("attn_qkv"),
            attn_output,
            gate: key("ffn_gate"),
            up: key("ffn_up"),
            down: key("ffn_down"),
            swiglu: key("ffn_swiglu"),
            resident_attention,
        })
    }

    fn decoder_layer<'a>(
        &self,
        weights: &'a BTreeMap<String, Matrix>,
        device: &mut dyn Backend,
        dim: usize,
    ) -> Result<Option<infer_backend::DecoderLayer<'a>>> {
        let Some((qkv, output)) = &self.resident_attention else {
            return Ok(None);
        };
        let norm = |name: &str| match weights.get(name).map(|matrix| &matrix.w) {
            Some(Weights::Dense(values)) if values.len() == dim => Some(values.as_slice()),
            _ => None,
        };
        let (Some(attn_norm), Some(ffn_norm)) = (norm(&self.attn_norm), norm(&self.ffn_norm))
        else {
            return Ok(None);
        };
        let mut slot = |name: &str| resident_matrix(device, weights.get(name));
        let (gate, up) = if let Some(gate) = slot(&self.swiglu)? {
            (gate, None)
        } else {
            let (Some(gate), Some(up)) = (slot(&self.gate)?, slot(&self.up)?) else {
                return Ok(None);
            };
            (gate, Some(up))
        };
        Ok(slot(&self.down)?.map(|down| infer_backend::DecoderLayer {
            qkv: qkv.clone(),
            output: *output,
            gate,
            up,
            down,
            norms: [attn_norm, ffn_norm],
        }))
    }
}

#[derive(Default)]
struct AttentionScratch {
    q: Vec<f32>,
    k: Vec<f32>,
    v: Vec<f32>,
    qkv: Vec<f32>,
}

pub(super) enum Activation {
    Wait(futures_util::future::BoxFuture<'static, ()>),
    Ready(Option<Box<dyn infer_backend::DecoderInput>>),
}

pub struct Stage {
    pub(super) ane: Option<Arc<Mutex<super::ane::AppleFfn>>>,
    pub(super) ane_layers: [bool; 256],
    pub(super) ane_state_sequences: usize,
    pub(super) ane_admission_error: Option<String>,
    pub host_pool: super::pages::Pool,
    pub(super) prefix: Option<super::Prefix>,
    pub resident_limit: usize,
    pub gpu_reduction: bool,
    pub(super) sequence_int8: bool,
    pub tensor_chain: bool,
    pub batch_limits: Arc<Vec<(usize, usize)>>,
    pub graphs: Arc<[Graph; 4]>,
    pub resident_graphs: Arc<[Vec<Graph>; 4]>,
    pub workers: Option<Workers>,
    pub(super) schedule: super::dag::ScheduleScratch,
    pub(super) norm_rows: [Vec<f32>; 16],
    pub(super) host_rows: Vec<Vec<f32>>,
    layer_weights: Arc<[LayerWeights]>,
    rope_frequency: Arc<[f32]>,
    qkv_work: AttentionScratch,
    attention_scores: Vec<f32>,
    attention_output: Vec<f32>,
    swiglu: Vec<f32>,
    ffn_up: Vec<f32>,
    head_input: Vec<f32>,
    head_pair: Vec<f32>,
    serial_norm: Vec<f32>,
    serial_attention: Vec<f32>,
    pub(super) projection_rows: [Vec<f32>; 16],
    pub gpu: bool,
    attention_layers: std::ops::Range<usize>,
    cuda: bool,
    pub(super) cuda_chain: bool,
    cuda_head: bool,
    cuda_boundary: Vec<f32>,
    pub plan: Arc<Plan>,
    pub rank: usize,
    weights: Arc<BTreeMap<String, Matrix>>,
    pub(super) device: Arc<Mutex<Box<dyn Backend>>>,
    pub trace: super::trace::Trace,
    pub gpu_ns: u128,
    pub uploads: usize,
}
impl Stage {
    pub fn load(
        plan: Plan,
        rank: usize,
        backend: &str,
        mut input: impl Read,
        budget: usize,
    ) -> Result<Self> {
        plan.check(rank)?;
        let has_apple_ffn = plan.ane_bundle.is_some() || plan.metal4_ml_bundle.is_some();
        ensure!(
            !(plan.ane_bundle.is_some() && plan.metal4_ml_bundle.is_some())
                && (!has_apple_ffn
                    || (matches!(backend, "metal" | "metal:0")
                        && !plan.tensor
                        && plan.weights.len() == 1
                        && plan.split.is_empty())),
            "Apple FFN selection requires one engine and a single Metal stage"
        );
        ensure!(
            plan.ane_tensor_bundles.is_none()
                || (matches!(backend, "metal" | "metal:0")
                    && plan.sequence_parallel
                    && plan.tensor
                    && plan.weights.len() == 2
                    && !plan.ane_auto
                    && !has_apple_ffn),
            "rank-specific Core ML FFNs require a Metal TP2 sequence plan"
        );
        let (mut device, _, _) = infer_device::Device::logged(backend)?.into_parts();
        let cuda = device.name().starts_with("cuda:");
        let shader_gpu =
            device.name().starts_with("vulkan:") || device.name().starts_with("metal:");
        let gpu = cuda || shader_gpu;
        ensure!(
            !plan.sequence_parallel
                || (plan.tensor
                    && plan.weights.len() == 2
                    && !plan.replicated_attention()
                    && plan.split.is_empty()
                    && plan.vocab_shards.is_none()
                    && plan.head_cut.is_none()
                    && plan.collective.is_none()
                    && plan.handoff.is_none()
                    && (!plan.uses_rdma() || plan.sequence_dma())),
            "sequence parallel prefill requires two tensor ranks with split attention"
        );
        if let Some(handoff) = &plan.handoff {
            ensure!(
                backend == "cpu"
                    && !plan.tensor
                    && plan.split.is_empty()
                    && !plan.prefix_cache
                    && !plan.uses_rdma(),
                "KV handoff requires CPU pipeline stages"
            );
            handoff.validate()?;
        }
        ensure!(
            !plan.prefix_cache
                || (!gpu
                    && plan.weights.len() == 1
                    && !plan.tensor
                    && plan.split.is_empty()
                    && backend == "cpu"),
            "prefix cache requires an exclusive standalone CPU stage"
        );
        let use_cuda_chain = cuda && !plan.tensor && plan.split.is_empty();
        let attention_layers = if plan.tensor {
            0..plan.spec.layers
        } else {
            plan.cuts[rank]..plan.cuts[rank + 1]
        };
        let mut hash = Sha256::new();
        let mut weights = BTreeMap::new();
        let a = &plan.spec;
        let mut used = 8
            * a.context
            * (a.dim / a.heads)
            * if plan.tensor {
                plan.local_kv(rank) * a.layers
            } else {
                a.kv * (plan.cuts[rank + 1] - plan.cuts[rank])
            };
        let host_pool = super::pages::Pool::new(used, plan.local_kv(rank) * (a.dim / a.heads));
        device.set_kv_budget(used);
        device.set_kv_context(a.context);
        let mut uploads = 0;
        for t in &plan.weights[rank] {
            ensure!(
                (1..=262144).contains(&t.rows) && (1..=65536).contains(&t.cols),
                "bad dimensions"
            );
            let bytes = t
                .rows
                .checked_mul(packed::stride(t.kind, t.cols)?)
                .context("overflow")?;
            let chain_ffn_row =
                use_cuda_chain && (t.name.ends_with(".ffn_gate") || t.name.ends_with(".ffn_up"));
            let on_gpu =
                gpu && (t.rows > 1 || chain_ffn_row) && (t.name != "token_embd" || use_cuda_chain);
            let cost = if on_gpu && !matches!(t.kind, 6 | 8 | 12 | 14) {
                t.rows * t.cols * 4
            } else {
                bytes
            };
            if on_gpu {
                uploads += cost;
            }
            used = used.checked_add(cost).context("overflow")?;
            ensure!(used <= budget && bytes <= budget, "weight budget exceeded");
            // Read native FP32 directly into its final aligned CPU array, or
            // one device stripe at a time. Hash exactly the on-disk bytes.
            #[cfg(target_endian = "little")]
            if t.kind == 0 {
                let k = t.cols;
                let n = t.rows;
                let mut read = |rows: usize| -> Result<Vec<f32>> {
                    let mut values = vec![0f32; k * rows];
                    let raw = bytemuck::cast_slice_mut(&mut values);
                    input.read_exact(raw)?;
                    hash.update(raw);
                    ensure!(
                        values.iter().all(|v| v.is_finite()),
                        "nonfinite FP32 weight"
                    );
                    Ok(values)
                };
                let tile_rows = if on_gpu {
                    Matrix::dense_tile(device.as_ref(), k, budget.saturating_sub(used))?
                } else {
                    n
                };
                let w = if on_gpu {
                    let tile = tile_rows;
                    let mut slots = Vec::new();
                    for start in (0..n).step_by(tile) {
                        slots.push(device.pin_rows(&read(tile.min(n - start))?, k)?);
                    }
                    Weights::Resident(slots)
                } else {
                    Weights::Dense(read(n)?)
                };
                ensure!(
                    weights
                        .insert(t.name.clone(), Matrix { k, n, w, tile_rows })
                        .is_none(),
                    "duplicate tensor"
                );
                continue;
            }
            let mut b = vec![0; bytes];
            input.read_exact(&mut b)?;
            hash.update(&b);
            if rank == 0
                && !use_cuda_chain
                && plan.vocab_shards.is_none()
                && gpu
                && a.tied
                && t.name == "token_embd"
                && matches!(t.kind, 6 | 8 | 12 | 14)
            {
                used = used.checked_add(bytes).context("overflow")?;
                ensure!(used <= budget, "tied output budget exceeded");
                uploads += bytes;
                let head = Matrix::read(t, &mut b, device.as_mut(), true, 0)?;
                ensure!(
                    weights.insert("output".into(), head).is_none(),
                    "duplicate output"
                );
            }
            let staging_bytes = budget.saturating_sub(used).saturating_sub(bytes);
            let mat = Matrix::read(t, &mut b, device.as_mut(), on_gpu, staging_bytes)?;
            ensure!(
                weights.insert(t.name.clone(), mat).is_none(),
                "duplicate tensor"
            );
        }
        ensure!(
            input.read(&mut [0])? == 0 && hex::encode(hash.finalize()) == plan.hashes[rank],
            "weight integrity failure"
        );
        let layers = attention_layers.len();
        // Charge the duplicate scales and four activation slots of up to four rows.
        let decoder_extra = (2 * layers + 16) * a.dim * 4 + 16 * (1 + layers);
        if shader_gpu && plan.weights.len() == 1 && a.tied && !weights.contains_key("output") {
            let embedding = weights
                .get("token_embd")
                .context("missing tied embedding")?;
            let values = embedding.n * embedding.k;
            let bytes = values * 4;
            // Keep the host lookup table and pin a separate head only when a
            // single checked stripe and its upload staging fit the budget.
            if embedding.n <= 65535
                && embedding.n <= device.dense_stripe_rows(embedding.k)
                && 2 * bytes + decoder_extra + a.dim * 4 <= budget.saturating_sub(used)
            {
                let slot = match &embedding.w {
                    Weights::Dense(row) => Some(device.pin_rows(row, embedding.k)?),
                    Weights::Packed(1, row) => {
                        let mut dense = vec![0.; values];
                        packed::unpack(1, row, &mut dense)?;
                        Some(device.pin_rows(&dense, embedding.k)?)
                    }
                    _ => None,
                };
                if let Some(slot) = slot {
                    let head = Matrix {
                        n: embedding.n,
                        k: embedding.k,
                        w: Weights::Resident(vec![slot]),
                        tile_rows: embedding.n,
                    };
                    weights.insert("output".into(), head);
                    used += bytes;
                    uploads += bytes;
                }
            }
        }
        let layer_weights: Arc<[LayerWeights]> = (0..a.layers)
            .map(|layer| LayerWeights::new(layer, &weights, &mut *device))
            .collect::<Result<Vec<_>>>()?
            .into();
        let batch_limits = Arc::new(
            (0..a.layers)
                .map(|l| {
                    let slot = |name: &str| packed_slot(&weights, name);
                    let attention = match &layer_weights[l].resident_attention {
                        Some((q, out)) => device.attention_limit(
                            q,
                            *out,
                            plan.local_kv(rank) * (a.dim / a.heads),
                            a.dim / a.heads,
                        ),
                        _ => 1,
                    };
                    let ffn = match (
                        slot(&format!("blk.{l}.ffn_swiglu")),
                        slot(&format!("blk.{l}.ffn_down")),
                    ) {
                        (Some(g), Some(d)) => device.batch_limit(g, d),
                        _ => 1,
                    };
                    (attention, ffn)
                })
                .collect(),
        );
        if plan.rdma_direct {
            device.require_shared_decoder()?;
        }
        let tensor_bundle = plan
            .ane_tensor_bundles
            .as_ref()
            .map(|bundles| &bundles[rank]);
        let ane = tensor_bundle
            .or(plan.ane_bundle.as_ref())
            .or(plan.metal4_ml_bundle.as_ref())
            .map(|bundle| {
                super::ane::AppleFfn::open(
                    bundle,
                    &plan.hashes[rank],
                    a,
                    attention_layers.clone(),
                    budget.saturating_sub(used),
                    plan.metal4_ml_bundle.is_some(),
                    tensor_bundle.map(|_| rank),
                )
                .map(|engine| Arc::new(Mutex::new(engine)))
            })
            .transpose();
        let (ane, ane_admission_error) = match ane {
            Ok(engine) => (engine, None),
            Err(error) if plan.ane_auto && plan.metal4_ml_bundle.is_none() => {
                (None, Some(format!("{error:#}")))
            }
            Err(error) => return Err(error),
        };
        let mut ane_layers = [false; 256];
        let mut ane_state_sequences = 0;
        if let Some(engine) = &ane {
            let engine = engine.lock().unwrap();
            ane_state_sequences = engine.state_sequences();
            for &layer in engine.layers() {
                ane_layers[layer] = true;
            }
        }
        let mut resident_limit = 0;
        let tensor_candidate =
            plan.replicated_attention() && plan.reduce_block.is_none() && a.dim <= 4096;
        // The fused Metal graph would bypass a layer delegated to an Apple helper.
        if ane.is_none()
            && (!plan.tensor || tensor_candidate)
            && plan.split.is_empty()
            && shader_gpu
        {
            let range = if tensor_candidate {
                0..a.layers
            } else {
                plan.cuts[rank]..plan.cuts[rank + 1]
            };
            // Keep the host path available for traces and shared-sequence prefill.
            let extra = decoder_extra;
            if extra
                + if tensor_candidate {
                    44 * a.dim * 4 + 80
                } else {
                    0
                }
                <= budget.saturating_sub(used)
            {
                let layers = range
                    .map(|l| layer_weights[l].decoder_layer(&weights, &mut *device, a.dim))
                    .collect::<Result<Option<Vec<_>>>>()?;
                if let Some(layers) = layers {
                    let head = match (weights.get("output"), weights.get("output_norm")) {
                        (
                            Some(Matrix {
                                w: Weights::Resident(ids),
                                n,
                                k,
                                ..
                            }),
                            Some(Matrix {
                                w: Weights::Dense(norm),
                                ..
                            }),
                        ) if plan.weights.len() == 1
                            && *n <= 65535
                            && *n == a.vocab
                            && *k == a.dim
                            && norm.len() == a.dim
                            && extra + a.dim * 4 <= budget - used =>
                        {
                            device
                                .attention_matrix(ids)?
                                .map(|id| (id, norm.as_slice()))
                        }
                        _ => None,
                    };
                    resident_limit =
                        device.configure_decoder(&layers, a.heads, a.kv, a.base, a.eps, head)?;
                    if resident_limit > 0 {
                        uploads += (2 * layers.len() + usize::from(head.is_some())) * a.dim * 4;
                    }
                }
            }
        }
        // Charge four batched TX and four local projection buffers plus eight
        // extra shared RX rows only on full-vector tensor plans.
        ensure!(
            !plan.rdma_direct || plan.sequence_dma() || resident_limit > 0,
            "the model could not be configured with shared Metal decoder slots"
        );
        let gpu_reduction = !matches!(plan.activation.as_deref(), Some("int4" | "q4"))
            && plan.collective.is_none()
            && plan.tensor
            && plan.weights.len() == 2
            && plan.reduce_block.is_none()
            && 40 * a.dim * 4 <= budget.saturating_sub(used)
            && device.configure_reduction(a.dim)?;
        let sequence_int8 = plan.sequence_parallel
            && plan.activation.as_deref() == Some("int8")
            && gpu_reduction
            && 56 * a.dim * 4 <= budget.saturating_sub(used)
            && device.configure_sequence_int8(a.dim)?;
        let tensor_chain = !plan.uses_rdma()
            && tensor_candidate
            && gpu_reduction
            && resident_limit > 0
            && device.configure_tensor_chain(plan.activation.as_deref().unwrap_or("fp32"))?;
        if plan.tensor {
            resident_limit = 0;
        }
        if cuda && !attention_layers.is_empty() {
            ensure!(
                attention_layers
                    .clone()
                    .all(|layer| layer_weights[layer].resident_attention.is_some()),
                "CUDA stage requires resident QKV and attention output matrices"
            );
            let kv = plan.local_kv(rank);
            device.configure_attention_cache(infer_backend::AttentionCacheConfig {
                context: a.context,
                layers: attention_layers.len(),
                heads: kv * (a.heads / a.kv),
                kv_heads: kv,
                dim: a.dim / a.heads,
                base: a.base,
                max_sequences: 32,
                workspace_budget: budget.saturating_sub(used),
            })?;
        }
        let cuda_chain = use_cuda_chain && !attention_layers.is_empty();
        let cuda_head = use_cuda_chain && (rank == 0 || plan.head_cut.is_some());
        if use_cuda_chain {
            let resident = |device: &mut dyn Backend, name: &str| -> Result<(usize, usize)> {
                let matrix = weights
                    .get(name)
                    .with_context(|| format!("missing CUDA weight {name}"))?;
                let Weights::Resident(slots) = &matrix.w else {
                    anyhow::bail!("CUDA weight {name} is not resident");
                };
                Ok((
                    device
                        .attention_matrix(slots)?
                        .context("missing CUDA matrix handle")?,
                    matrix.n,
                ))
            };
            let norm = |name: &str| -> Result<&[f32]> {
                match weights.get(name) {
                    Some(Matrix {
                        w: Weights::Dense(values),
                        ..
                    }) if values.len() == a.dim => Ok(values),
                    _ => anyhow::bail!("invalid CUDA norm {name}"),
                }
            };
            let mut chain = Vec::with_capacity(attention_layers.len());
            for layer in &layer_weights[attention_layers.clone()] {
                let (qkv, output) = layer
                    .resident_attention
                    .as_ref()
                    .context("missing CUDA attention")?;
                let (gate, up, ffn) = if weights.contains_key(&layer.swiglu) {
                    let (gate, width) = resident(&mut *device, &layer.swiglu)?;
                    (gate, None, width)
                } else {
                    let (gate, width) = resident(&mut *device, &layer.gate)?;
                    let (up, up_width) = resident(&mut *device, &layer.up)?;
                    ensure!(width == up_width, "invalid CUDA FFN pairing");
                    (gate, Some(up), width)
                };
                chain.push(infer_backend::ChainLayer {
                    qkv,
                    attention_output: *output,
                    gate,
                    up,
                    ffn,
                    down: resident(&mut *device, &layer.down)?.0,
                    norms: [norm(&layer.attn_norm)?, norm(&layer.ffn_norm)?],
                });
            }
            let embedding = (rank == 0)
                .then(|| resident(&mut *device, "token_embd"))
                .transpose()?;
            let head = if cuda_head {
                let name = if a.tied && !weights.contains_key("output") {
                    "token_embd"
                } else {
                    "output"
                };
                let (matrix, rows) = resident(&mut *device, name)?;
                let expected = plan
                    .head_cut
                    .map_or(a.vocab, |cut| if rank == 0 { cut } else { a.vocab - cut });
                ensure!(rows == expected, "invalid CUDA vocabulary shape");
                Some(infer_backend::ChainHead {
                    matrix,
                    rows,
                    norm: norm("output_norm")?,
                })
            } else {
                None
            };
            device.configure_layer_chain(
                infer_backend::ChainConfig {
                    layers: &chain,
                    head,
                    embedding,
                    width: a.dim,
                    eps: a.eps,
                },
                budget.saturating_sub(used),
            )?;
            uploads += (2 * chain.len() + usize::from(cuda_head)) * a.dim * 4;
            if cuda_chain {
                resident_limit = 4;
            }
        }
        let head_dim = a.dim / a.heads;
        let rope_frequency = (0..head_dim)
            .step_by(2)
            .map(|j| a.base.powf(-(j as f32) / head_dim as f32))
            .collect();
        let full_layers = if ane_state_sequences == 0 {
            [false; 256]
        } else {
            ane_layers
        };
        let graphs = Arc::new(std::array::from_fn(|i| {
            Graph::compile(&plan, rank, i + 1, &full_layers)
        }));
        Ok(Self {
            ane,
            ane_layers,
            ane_state_sequences,
            ane_admission_error,
            host_pool,
            prefix: None,
            resident_limit,
            gpu_reduction,
            sequence_int8,
            tensor_chain,
            batch_limits,
            graphs,
            resident_graphs: Arc::new(std::array::from_fn(|i| {
                let depth = i + 1;
                let max = if depth == 1 || plan.weights.len() > 1 {
                    resident_limit * depth
                } else {
                    0
                };
                (1..=max)
                    .map(|width| {
                        Graph::resident(
                            rank,
                            if plan.head_cut.is_some() {
                                1
                            } else {
                                plan.weights.len()
                            },
                            plan.direct,
                            width,
                            depth,
                        )
                    })
                    .collect()
            })),
            workers: None,
            schedule: Default::default(),
            norm_rows: Default::default(),
            host_rows: Vec::new(),
            layer_weights,
            rope_frequency,
            qkv_work: Default::default(),
            attention_scores: Vec::new(),
            attention_output: Vec::new(),
            swiglu: Vec::new(),
            ffn_up: Vec::new(),
            head_input: Vec::new(),
            head_pair: Vec::new(),
            serial_norm: Vec::new(),
            serial_attention: Vec::new(),
            projection_rows: Default::default(),
            gpu,
            attention_layers,
            cuda,
            cuda_chain,
            cuda_head,
            cuda_boundary: Vec::new(),
            plan: Arc::new(plan),
            rank,
            weights: Arc::new(weights),
            device: Arc::new(Mutex::new(device)),
            trace: Default::default(),
            gpu_ns: 0,
            uploads,
        })
    }
    pub fn worker(&self) -> Self {
        Self {
            ane: self.ane.clone(),
            ane_layers: self.ane_layers,
            ane_state_sequences: self.ane_state_sequences,
            ane_admission_error: None,
            host_pool: self.host_pool.clone(),
            prefix: None,
            resident_limit: self.resident_limit,
            gpu_reduction: self.gpu_reduction,
            sequence_int8: self.sequence_int8,
            tensor_chain: self.tensor_chain,
            batch_limits: self.batch_limits.clone(),
            graphs: self.graphs.clone(),
            resident_graphs: self.resident_graphs.clone(),
            workers: None,
            schedule: Default::default(),
            norm_rows: Default::default(),
            host_rows: Vec::new(),
            layer_weights: self.layer_weights.clone(),
            rope_frequency: self.rope_frequency.clone(),
            qkv_work: Default::default(),
            attention_scores: Vec::with_capacity(self.plan.spec.context),
            attention_output: Vec::with_capacity(self.plan.spec.dim),
            swiglu: Vec::with_capacity(if self.gpu { 0 } else { self.plan.spec.ffn }),
            ffn_up: Vec::new(),
            head_input: Vec::with_capacity(self.plan.spec.dim),
            head_pair: Vec::new(),
            serial_norm: Vec::new(),
            serial_attention: Vec::new(),
            projection_rows: Default::default(),
            gpu: self.gpu,
            attention_layers: self.attention_layers.clone(),
            cuda: self.cuda,
            cuda_chain: self.cuda_chain,
            cuda_head: self.cuda_head,
            cuda_boundary: Vec::new(),
            plan: self.plan.clone(),
            rank: self.rank,
            weights: self.weights.clone(),
            device: self.device.clone(),
            trace: Default::default(),
            gpu_ns: 0,
            uploads: 0,
        }
    }
    // Check and reserve on the worker under one lock. The executor receives
    // a notification future without a guard when TCP still pins every slot.
    pub(super) fn activation_input(&self, rows: usize) -> Result<Activation> {
        let mut device = self.device.lock().unwrap();
        if let Some(wait) = device.decoder_wait() {
            return Ok(Activation::Wait(wait));
        }
        Ok(Activation::Ready(device.decoder_input(rows)?))
    }
    pub(super) async fn tensor_credit(&self) -> Result<()> {
        loop {
            let wait = self.device.lock().unwrap().tensor_wait();
            let Some(wait) = wait else { return Ok(()) };
            tokio::time::timeout(std::time::Duration::from_secs(30), wait)
                .await
                .context("tensor TX ring stalled")?;
        }
    }
    pub(super) fn tensor_step(
        &self,
        layer: usize,
        pos: usize,
        cache: &mut Cache,
        input: infer_backend::TensorInput,
    ) -> Result<infer_backend::TensorOutput> {
        ensure!(
            cache.cursor == pos && pos < cache.capacity,
            "stale tensor KV"
        );
        self.device
            .lock()
            .unwrap()
            .tensor_step(infer_backend::TensorStep {
                layer,
                pos,
                capacity: cache.capacity,
                cache: &mut cache.device,
                input,
            })
    }
    pub(super) fn reduction_input(&self) -> Result<Box<dyn infer_backend::DecoderInput>> {
        self.device.lock().unwrap().reduction_input()
    }
    pub(super) fn submit_reduction(
        &self,
        local: infer_backend::ReductionRow,
        remote: Box<dyn infer_backend::DecoderInput>,
        residual: infer_backend::Residual<'_>,
        mirror: Option<&[f32]>,
    ) -> Result<infer_backend::DecoderOutput> {
        self.device
            .lock()
            .unwrap()
            .submit_reduction(local, remote, residual, mirror)
    }
    pub(super) fn embed_into(&self, token: usize, row: &mut [f32]) -> Result<()> {
        self.matrix("token_embd")?.read_row(token, row)?;
        ensure!(row.iter().all(|v| v.is_finite()), "invalid embedding");
        Ok(())
    }
    pub(super) fn cuda_handoff(&self, predict: bool) -> bool {
        self.plan.weights.len() > 1 && (self.plan.head_cut.is_none() || predict)
    }

    /// The caller advances the host KV cursors only after this row completed.
    pub(super) fn run_cuda_row(
        &mut self,
        token: usize,
        pos: usize,
        capacity: usize,
        caches: &mut [Cache],
        x: &mut Vec<f32>,
        predict: bool,
    ) -> Result<Option<u32>> {
        use infer_backend::{ChainInput, ChainOutput};
        let mut device_caches = arrayvec::ArrayVec::<_, 256>::new();
        for cache in &mut caches[self.attention_layers.clone()] {
            ensure!(
                cache.cursor == pos && cache.capacity == capacity && pos < capacity,
                "stale CUDA decoder KV cursor"
            );
            device_caches.push(&mut cache.device);
        }
        let mut boundary = std::mem::take(&mut self.cuda_boundary);
        let handoff = self.cuda_handoff(predict);
        let input = if self.rank == 0 {
            ChainInput::Token(token)
        } else {
            ChainInput::Activation(x)
        };
        let output = if handoff {
            boundary.resize(self.plan.spec.dim, 0.);
            ChainOutput::Activation(&mut boundary)
        } else if self.plan.weights.len() == 1 && predict {
            ChainOutput::Token
        } else {
            ChainOutput::Discard
        };
        let start = Instant::now();
        let result = self.device.lock().unwrap().run_layer_chain(
            input,
            output,
            pos,
            capacity,
            &mut device_caches,
        );
        self.gpu_ns += start.elapsed().as_nanos();
        if result.is_ok() && handoff {
            std::mem::swap(x, &mut boundary);
        }
        self.cuda_boundary = boundary;
        result
    }

    pub(super) fn submit_resident(
        &self,
        batch: &mut [super::dag::ResidentRow],
        predict: bool,
        input: Option<Box<dyn infer_backend::DecoderInput>>,
    ) -> Result<infer_backend::DecoderOutput> {
        let range = self.plan.cuts[self.rank]..self.plan.cuts[self.rank + 1];
        let mut rows = Vec::with_capacity(batch.len());
        for row in batch {
            let local = &mut row.caches[range.clone()];
            ensure!(
                local
                    .iter()
                    .all(|c| c.cursor == row.pos && c.cursor < c.capacity),
                "stale resident KV"
            );
            rows.push(infer_backend::DecoderRow {
                input: std::mem::take(&mut row.x),
                pos: row.pos,
                capacity: row.capacity,
                caches: local.iter_mut().map(|c| &mut c.device).collect(),
            });
        }
        let mut device = self.device.lock().unwrap();
        match input {
            Some(slot) => device.submit_mapped(rows, predict, slot),
            None => device.submit_decoder(rows, predict),
        }
    }
    pub(super) fn sequence_resident_window(&self, rows: usize) -> bool {
        let spec = &self.plan.spec;
        self.sequence_int8
            && spec.context <= 2048
            && matches!(spec.dim / spec.heads, 64 | 128)
            && (0..spec.layers).all(|l| {
                self.layer_weights[l].resident_attention.is_some()
                    && !self.ane_layers[l]
                    && rows <= self.batch_limits[l].1
            })
    }

    pub(super) fn sequence_norm_weights(&self, phase: Phase) -> Result<&[f32]> {
        let name = match phase {
            Phase::Attention(l) => &self.layer_weights[l].attn_norm,
            Phase::Ffn(l) => &self.layer_weights[l].ffn_norm,
        };
        let Weights::Dense(weights) = &self.matrix(name)?.w else {
            anyhow::bail!("invalid sequence norm weights")
        };
        Ok(weights)
    }

    pub(super) fn sequence_resident_attention(
        &self,
        layer: usize,
        cache: &mut Cache,
        pos: usize,
        input: &infer_backend::SequenceState,
        row: usize,
    ) -> Result<Pending> {
        let spec = &self.plan.spec;
        let kv = self.plan.local_kv(self.rank);
        let (slots, output) = self.layer_weights[layer]
            .resident_attention
            .as_ref()
            .context("missing resident sequence attention bindings")?;
        ensure!(
            cache.cursor == pos && pos < cache.capacity && cache.pages.is_empty(),
            "invalid resident sequence KV position"
        );
        let op = infer_backend::Attention {
            slots,
            output: *output,
            input: &[],
            heads: kv * (spec.heads / spec.kv),
            kv,
            dim: spec.dim / spec.heads,
            pos,
            capacity: cache.capacity,
            base: spec.base,
        };
        let pending =
            self.device
                .lock()
                .unwrap()
                .sequence_attention(op, &mut cache.device, input, row)?;
        cache.cursor += 1;
        Ok(pending)
    }

    pub(super) fn sequence_resident_ffn(
        &self,
        layer: usize,
        input: &infer_backend::SequenceState,
    ) -> Result<Pending> {
        let names = &self.layer_weights[layer];
        let gate =
            packed_slot(&self.weights, &names.swiglu).context("missing resident sequence gate")?;
        let down =
            packed_slot(&self.weights, &names.down).context("missing resident sequence down")?;
        self.device.lock().unwrap().sequence_ffn(gate, down, input)
    }

    pub fn normalize_into(&self, phase: Phase, x: &[f32], out: &mut Vec<f32>) -> Result<()> {
        let name = match phase {
            Phase::Attention(l) => &self.layer_weights[l].attn_norm,
            Phase::Ffn(l) => &self.layer_weights[l].ffn_norm,
        };
        self.norm_into(name, x, out)
    }

    fn with_normalized<T>(
        &mut self,
        phase: Phase,
        x: &[f32],
        run: impl FnOnce(&mut Self, &[f32]) -> Result<T>,
    ) -> Result<T> {
        let mut normalized = std::mem::take(&mut self.serial_norm);
        let result = self
            .normalize_into(phase, x, &mut normalized)
            .and_then(|()| run(self, &normalized));
        self.serial_norm = normalized;
        result
    }
    pub(super) fn prepare_cpu_kv(&self, tokens: usize) -> Result<()> {
        if !self.gpu {
            self.host_pool
                .prepare(tokens * self.attention_layers.len())?;
        }
        Ok(())
    }

    pub(super) fn admit_attention(&self, caches: &mut [Cache], capacity: usize) -> Result<()> {
        if !self.gpu {
            for cache in &mut caches[self.attention_layers.clone()] {
                cache.pages.try_reserve_exact(capacity)?;
            }
        }
        if self.cuda && !self.attention_layers.is_empty() {
            let leases = self
                .device
                .lock()
                .unwrap()
                .reserve_attention_cache(capacity)?
                .context("missing CUDA KV arena")?;
            ensure!(
                leases.len() == self.attention_layers.len(),
                "incomplete CUDA KV lease"
            );
            for (cache, lease) in caches[self.attention_layers.clone()].iter_mut().zip(leases) {
                cache.device = Some(lease);
            }
        }
        Ok(())
    }

    pub fn page_stats(&self) -> infer_backend::PageStats {
        self.device.lock().unwrap().page_stats()
    }
    pub fn trim_idle(&mut self) {
        self.prefix = None;
        self.host_pool.trim();
        self.device.lock().unwrap().trim_idle();
    }
    pub fn select_trace(&mut self, pos: usize, begin: Instant, enabled: bool) {
        self.trace.select(pos, begin);
        self.device.lock().unwrap().trace_dispatch(enabled);
    }
    pub fn driver(&self) -> String {
        self.device.lock().unwrap().driver().to_owned()
    }
    pub fn name(&self) -> String {
        self.device.lock().unwrap().name().to_owned()
    }
    fn matrix(&self, name: &str) -> Result<&Matrix> {
        self.weights
            .get(name)
            .with_context(|| format!("missing {name}"))
    }
    fn project_into(
        &mut self,
        name: &str,
        x: &[f32],
        size: usize,
        out: &mut Vec<f32>,
    ) -> Result<()> {
        let m = self
            .weights
            .get(name)
            .with_context(|| format!("missing {name}"))?;
        ensure!(m.k == x.len() && m.n == size, "invalid {name} geometry");
        let label = match name.rsplit('.').next().unwrap_or(name) {
            "attn_q" => "host_q",
            "attn_k" => "host_k",
            "attn_v" => "host_v",
            "attn_qkv" => "host_qkv",
            "attn_output" => "host_output",
            "ffn_gate" => "host_gate",
            "ffn_up" => "host_up",
            "ffn_down" => "host_down",
            "ffn_swiglu" => "host_gate_up",
            _ => "host_logits",
        };
        out.clear();
        out.reserve(size);
        infer_backend::profile::timed(label, size, || -> Result<()> {
            match &m.w {
                Weights::Dense(w) => out.extend(w.chunks_exact(m.k).map(|r| infer_cpu::dot(x, r))),
                Weights::Packed(t, w) => {
                    let rows = packed::Rows::new(*t, w, m.k)?;
                    for score in rows.dots(x)? {
                        out.push(score?);
                    }
                }
                Weights::Resident(slots) => {
                    let start = Instant::now();
                    let mut device = self.device.lock().unwrap();
                    ensure!(
                        m.tile_rows > 0 && slots.len() == size.div_ceil(m.tile_rows),
                        "invalid resident projection stripes"
                    );
                    out.resize(size, 0.);
                    for (&slot, stripe) in slots.iter().zip(out.chunks_mut(m.tile_rows)) {
                        device.matvec_into(slot, x, stripe)?;
                    }
                    self.gpu_ns += start.elapsed().as_nanos();
                    self.trace
                        .gpu("gpu_matvec_host", start, device.take_dispatch());
                }
            }
            Ok(())
        })?;
        ensure!(
            out.len() == size && out.iter().all(|v| v.is_finite()),
            "nonfinite projection"
        );
        Ok(())
    }
    fn norm_into(&self, name: &str, x: &[f32], out: &mut Vec<f32>) -> Result<()> {
        out.clear();
        self.append_norm(name, x, out)
    }

    fn append_norm(&self, name: &str, x: &[f32], out: &mut Vec<f32>) -> Result<()> {
        let Weights::Dense(w) = &self.matrix(name)?.w else {
            anyhow::bail!("invalid norm storage")
        };
        ensure!(w.len() == x.len(), "bad norm");
        let a = (infer_cpu::dot(x, x) / x.len() as f32 + self.plan.spec.eps)
            .sqrt()
            .recip();
        out.extend(w.iter().zip(x).map(|(v, u)| v * (u * a)));
        Ok(())
    }
    pub(super) fn select_window(
        &mut self,
        work: &[super::Work],
    ) -> Result<arrayvec::ArrayVec<u32, 16>> {
        let name = if self.plan.spec.tied && !self.weights.contains_key("output") {
            "token_embd"
        } else {
            "output"
        };
        let slot = match &self.matrix(name)?.w {
            Weights::Resident(ids) if !self.cuda_head && ids.len() == 1 => Some(ids[0]),
            _ => None,
        };
        let mut tokens = arrayvec::ArrayVec::new();
        for pair in work.chunks(2) {
            if let (Some(slot), [a, b]) = (slot, pair) {
                let dim = self.plan.spec.dim;
                if a.activation.len() == dim
                    && b.activation.len() == dim
                    && a.mapped.is_none()
                    && b.mapped.is_none()
                    && a.selected.is_none()
                    && b.selected.is_none()
                {
                    let mut inputs = std::mem::take(&mut self.head_pair);
                    let result = (|| -> Result<()> {
                        self.norm_into("output_norm", &a.activation, &mut inputs)?;
                        self.append_norm("output_norm", &b.activation, &mut inputs)?;
                        let start = Instant::now();
                        let greedy = self.device.lock().unwrap().greedy_pair(slot, &inputs)?;
                        if let Some(ids) = greedy {
                            self.gpu_ns += start.elapsed().as_nanos();
                            tokens.extend(ids);
                        } else {
                            for row in inputs.chunks_exact(dim) {
                                tokens.push(self.select_normalized(row)?.0);
                            }
                        }
                        Ok(())
                    })();
                    self.head_pair = inputs;
                    result?;
                    continue;
                }
            }
            for w in pair {
                let id = if let Some(id) = w.selected {
                    id
                } else if let Some(mapped) = &w.mapped {
                    let view = mapped.read();
                    self.select_token(view.as_ref().as_ref())?.0
                } else {
                    self.select_token(&w.activation)?.0
                };
                tokens.push(id);
            }
        }
        Ok(tokens)
    }
    pub fn select_token(&mut self, x: &[f32]) -> Result<(u32, f32)> {
        if self.cuda_head {
            let start = Instant::now();
            let (id, score) = self
                .device
                .lock()
                .unwrap()
                .chain_head(x, self.plan.head_cut.is_some())?
                .context("missing CUDA decoder head")?;
            let offset = if self.rank == 0 {
                0
            } else {
                self.plan.head_cut.unwrap_or(0)
            };
            self.gpu_ns += start.elapsed().as_nanos();
            self.trace.record("logits_argmax", start, 0);
            return Ok((id + offset as u32, score));
        }
        let mut normalized = std::mem::take(&mut self.head_input);
        let result = self
            .norm_into("output_norm", x, &mut normalized)
            .and_then(|()| self.select_normalized(&normalized));
        self.head_input = normalized;
        result
    }

    fn select_normalized(&mut self, x: &[f32]) -> Result<(u32, f32)> {
        let begin = Instant::now();
        let name = if self.plan.spec.tied && !self.weights.contains_key("output") {
            "token_embd"
        } else {
            "output"
        };
        let head = self.weights.get(name).context("missing output head")?;
        let total = self.plan.spec.vocab;
        let split = self.plan.vocab_shards.is_some();
        let cut = self.plan.head_cut.unwrap_or(total / 2);
        let (offset, rows) = match (split, self.rank) {
            (false, _) => (0, total),
            (true, 0) => (0, cut),
            _ => (cut, total - cut),
        };
        ensure!(
            head.n == rows && head.k == x.len(),
            "invalid vocabulary shape"
        );
        let mut best = None;
        let mut accept = |id: usize, value: f32| -> Result<()> {
            ensure!(id < rows && value.is_finite(), "bad local candidate");
            if best.is_none_or(|(prior, score)| value > score || (value == score && id < prior)) {
                best = Some((id, value));
            }
            Ok(())
        };
        match &head.w {
            Weights::Resident(slots) => {
                let mut device = self.device.lock().unwrap();
                ensure!(
                    head.tile_rows > 0 && slots.len() == rows.div_ceil(head.tile_rows),
                    "invalid vocabulary stripes"
                );
                for (tile, &slot) in slots.iter().enumerate() {
                    let start = tile * head.tile_rows;
                    let width = head.tile_rows.min(rows - start);
                    if let Some((id, score)) = device.greedy_score(slot, x)? {
                        ensure!(id < width, "invalid vocabulary stripe candidate");
                        accept(start + id, score)?;
                    } else {
                        let stripe = device.matvec(slot, x)?;
                        ensure!(stripe.len() == width, "invalid vocabulary stripe width");
                        for (id, score) in stripe.into_iter().enumerate() {
                            accept(start + id, score)?;
                        }
                    }
                }
                self.gpu_ns += begin.elapsed().as_nanos();
                self.trace
                    .gpu("gpu_greedy_host", begin, device.take_dispatch());
            }
            Weights::Dense(w) => {
                infer_backend::profile::timed("host_logits", rows, || -> Result<()> {
                    for (id, row) in w.chunks_exact(head.k).enumerate() {
                        accept(id, infer_cpu::dot(x, row))?;
                    }
                    Ok(())
                })?
            }
            Weights::Packed(kind, w) => {
                infer_backend::profile::timed("host_logits", rows, || -> Result<()> {
                    let stripes = packed::Rows::new(*kind, w, head.k)?;
                    for (id, score) in stripes.dots(x)?.enumerate() {
                        accept(id, score?)?;
                    }
                    Ok(())
                })?
            }
        }
        let (id, score) = best.context("empty output head")?;
        self.trace.record("logits_argmax", begin, 0);
        Ok(((id + offset) as u32, score))
    }
    pub fn ffn_into(&mut self, l: usize, x: &[f32], out: &mut Vec<f32>) -> Result<()> {
        self.with_normalized(Phase::Ffn(l), x, |stage, normalized| {
            if let Some(pending) = stage.ffn_rows_into(l, &[normalized], false, out)? {
                *out = pending.immediate()?;
            }
            Ok(())
        })
    }

    pub fn ffn_rows_into(
        &mut self,
        l: usize,
        inputs: &[&[f32]],
        defer: bool,
        out: &mut Vec<f32>,
    ) -> Result<Option<Pending>> {
        let rows = inputs.len();
        ensure!(
            rows > 0
                && inputs.iter().all(|r| r.len() == self.plan.spec.dim)
                && rows <= self.batch_limits[l].1,
            "invalid FFN batch"
        );
        let x = inputs[0];
        if let Some(engine) = self.ane.as_ref().filter(|_| self.ane_layers[l]) {
            let mut engine = engine.lock().unwrap();
            out.resize(rows * self.plan.spec.dim, 0.);
            for (input, output) in inputs.iter().zip(out.chunks_exact_mut(self.plan.spec.dim)) {
                engine.ffn(l, input, output)?;
            }
            if rows == 1 {
                return Ok(None);
            }
            return Ok(Some(Pending::Ready(std::mem::take(out))));
        }

        let width = if self.plan.tensor {
            let cut = self
                .plan
                .tensor_layout
                .as_ref()
                .map_or(self.plan.spec.ffn / 2, |t| t.ffn_cuts[l]);
            if self.plan.weights.len() > 2 {
                let spans = &self
                    .plan
                    .tensor_layout
                    .as_ref()
                    .context("missing FFN spans")?
                    .ffn_spans;
                spans[self.rank + 1] - spans[self.rank]
            } else if self.rank == 0 {
                cut
            } else {
                self.plan.spec.ffn - cut
            }
        } else if l == 0 && !self.plan.split.is_empty() {
            self.plan.split[self.rank + 1] - self.plan.split[self.rank]
        } else {
            self.plan.spec.ffn
        };
        let layers = self.layer_weights.clone();
        let names = &layers[l];
        if self.weights.contains_key(&names.swiglu) {
            let up = self.matrix(&names.swiglu)?;
            let down = self.matrix(&names.down)?;
            ensure!(
                up.k == self.plan.spec.dim
                    && up.n == width
                    && down.n == self.plan.spec.dim
                    && down.k == width,
                "invalid FFN shape"
            );
            if let (Weights::Resident(u), Weights::Resident(d)) = (&up.w, &down.w) {
                if u.len() == 1 && d.len() == 1 {
                    let pair = (u[0], d[0]);
                    let start = Instant::now();
                    if rows > 1 {
                        let result = self
                            .device
                            .lock()
                            .unwrap()
                            .submit_ffn_rows(pair.0, pair.1, inputs)?;
                        self.gpu_ns += start.elapsed().as_nanos();
                        return Ok(Some(result));
                    }
                    if self.cuda {
                        out.resize(x.len(), 0.);
                        let mut device = self.device.lock().unwrap();
                        device.gated_down_into(pair.0, pair.1, x, out)?;
                        self.gpu_ns += start.elapsed().as_nanos();
                        self.trace
                            .gpu("gpu_gated_down_host", start, device.take_dispatch());
                        ensure!(out.iter().all(|v| v.is_finite()), "invalid FFN result");
                        return Ok(None);
                    }
                    if defer {
                        let result = self
                            .device
                            .lock()
                            .unwrap()
                            .submit_gated_down(pair.0, pair.1, x)?;
                        self.gpu_ns += start.elapsed().as_nanos();
                        return Ok(Some(result));
                    }
                    let y = self.device.lock().unwrap().gated_down(pair.0, pair.1, x)?;
                    self.gpu_ns += start.elapsed().as_nanos();
                    self.trace.gpu(
                        "gpu_gated_down_host",
                        start,
                        self.device.lock().unwrap().take_dispatch(),
                    );
                    ensure!(
                        y.len() == x.len() && y.iter().all(|v| v.is_finite()),
                        "invalid FFN result"
                    );
                    return Ok(Some(Pending::Ready(y)));
                }
            }
            let mut gate = std::mem::take(&mut self.swiglu);
            let result = self
                .project_into(&names.swiglu, x, width, &mut gate)
                .and_then(|()| self.project_into(&names.down, &gate, x.len(), out));
            self.swiglu = gate;
            return result.map(|()| None);
        }
        if !self.gpu {
            let gate = self.weights.get(&names.gate).context("missing FFN gate")?;
            let up = self.weights.get(&names.up).context("missing FFN up")?;
            ensure!(
                gate.k == x.len() && up.k == x.len() && gate.n == width && up.n == width,
                "invalid FFN shape"
            );
            let mut work = std::mem::take(&mut self.swiglu);
            work.clear();
            let mixed = infer_backend::profile::timed("host_gate_up", width, || -> Result<()> {
                let swiglu = |g: f32, u: f32| -> Result<f32> {
                    let value = (g / (1. + (-g).exp())) * u;
                    ensure!(value.is_finite(), "nonfinite SwiGLU");
                    Ok(value)
                };
                match (&gate.w, &up.w) {
                    (Weights::Dense(g), Weights::Dense(u)) => {
                        for (g, u) in g.chunks_exact(x.len()).zip(u.chunks_exact(x.len())) {
                            work.push(swiglu(infer_cpu::dot(x, g), infer_cpu::dot(x, u))?);
                        }
                    }
                    (Weights::Packed(gt, g), Weights::Packed(ut, u)) => {
                        let g = packed::Rows::new(*gt, g, x.len())?;
                        let u = packed::Rows::new(*ut, u, x.len())?;
                        for (g, u) in g.dots(x)?.zip(u.dots(x)?) {
                            work.push(swiglu(g?, u?)?);
                        }
                    }
                    (Weights::Dense(g), Weights::Packed(ut, u)) => {
                        let u = packed::Rows::new(*ut, u, x.len())?;
                        for (g, u) in g.chunks_exact(x.len()).zip(u.dots(x)?) {
                            work.push(swiglu(infer_cpu::dot(x, g), u?)?);
                        }
                    }
                    (Weights::Packed(gt, g), Weights::Dense(u)) => {
                        let g = packed::Rows::new(*gt, g, x.len())?;
                        for (g, u) in g.dots(x)?.zip(u.chunks_exact(x.len())) {
                            work.push(swiglu(g?, infer_cpu::dot(x, u))?);
                        }
                    }
                    _ => anyhow::bail!("non-host CPU FFN weights"),
                }
                Ok(())
            });
            let result = mixed.and_then(|()| self.project_into(&names.down, &work, x.len(), out));
            self.swiglu = work;
            return result.map(|()| None);
        }
        let mut gate = std::mem::take(&mut self.swiglu);
        let mut up = std::mem::take(&mut self.ffn_up);
        let result = (|| -> Result<()> {
            self.project_into(&names.gate, x, width, &mut gate)?;
            self.project_into(&names.up, x, width, &mut up)?;
            for (g, v) in gate.iter_mut().zip(&up) {
                *g = (*g / (1. + (-*g).exp())) * v;
            }
            self.project_into(&names.down, &gate, x.len(), out)
        })();
        self.swiglu = gate;
        self.ffn_up = up;
        result.map(|()| None)
    }
    pub fn attention(
        &mut self,
        l: usize,
        x: &mut [f32],
        cache: &mut Cache,
        pos: usize,
    ) -> Result<()> {
        let mut row = std::mem::take(&mut self.serial_attention);
        let result = self
            .attention_part_into(l, x, cache, pos, &mut row)
            .and_then(|()| add(x, &row));
        self.serial_attention = row;
        result
    }
    pub fn attention_part_into(
        &mut self,
        l: usize,
        x: &[f32],
        cache: &mut Cache,
        pos: usize,
        output: &mut Vec<f32>,
    ) -> Result<()> {
        self.with_normalized(Phase::Attention(l), x, |stage, normalized| {
            if let Some(result) =
                stage.attention_projection_into(l, normalized, cache, pos, false, output)?
            {
                *output = result.immediate()?;
            }
            Ok(())
        })
    }
    pub fn attention_batch(
        &mut self,
        l: usize,
        rows: &mut [(&[f32], &mut Cache)],
    ) -> Result<Pending> {
        let spec = &self.plan.spec;
        let kv = self.plan.local_kv(self.rank);
        let (slots, output) = self.layer_weights[l]
            .resident_attention
            .as_ref()
            .context("missing batch attention bindings")?;
        let mut ops = arrayvec::ArrayVec::<_, 4>::new();
        let mut devices = arrayvec::ArrayVec::<_, 4>::new();
        for (input, cache) in rows.iter_mut() {
            ensure!(
                input.len() == spec.dim
                    && cache.cursor < cache.capacity
                    && cache.cursor < spec.context,
                "stale KV position"
            );
            ops.push(infer_backend::Attention {
                slots,
                output: *output,
                input,
                heads: kv * (spec.heads / spec.kv),
                kv,
                dim: spec.dim / spec.heads,
                pos: cache.cursor,
                capacity: cache.capacity,
                base: spec.base,
            });
            devices.push(&mut cache.device);
        }
        let start = Instant::now();
        let pending = self
            .device
            .lock()
            .unwrap()
            .submit_attention_rows(&ops, &mut devices)?;
        self.gpu_ns += start.elapsed().as_nanos();
        drop(devices);
        drop(ops);
        for (_, cache) in rows {
            cache.cursor += 1;
        }
        Ok(pending)
    }
    pub fn attention_projection_into(
        &mut self,
        l: usize,
        x: &[f32],
        cache: &mut Cache,
        pos: usize,
        defer: bool,
        destination: &mut Vec<f32>,
    ) -> Result<Option<Pending>> {
        let s = &self.plan.spec;
        let kv = self.plan.local_kv(self.rank);
        let h = kv * (s.heads / s.kv);
        let d = s.dim / s.heads;
        let (n, base) = (h * d, s.base);
        let width = d * kv;
        ensure!(
            x.len() == s.dim && cache.cursor == pos && pos < cache.capacity && pos < s.context,
            "stale cache"
        );

        let layers = self.layer_weights.clone();
        let names = &layers[l];
        if pos == 0 || cache.device.is_some() {
            if let Some((slots, output)) = &names.resident_attention {
                let start = Instant::now();
                let op = infer_backend::Attention {
                    slots,
                    output: *output,
                    input: x,
                    heads: h,
                    kv,
                    dim: d,
                    pos,
                    capacity: cache.capacity,
                    base,
                };
                let mut device = self.device.lock().unwrap();
                if self.cuda {
                    destination.resize(x.len(), 0.);
                    ensure!(
                        device.attention_into(op, &mut cache.device, destination)?,
                        "CUDA attention cannot fall back to host KV"
                    );
                    self.gpu_ns += start.elapsed().as_nanos();
                    self.trace
                        .gpu("gpu_attention_host", start, device.take_dispatch());
                    cache.cursor += 1;
                    return Ok(None);
                }
                let result = if defer {
                    device.submit_attention(op, &mut cache.device)?
                } else {
                    device.attention(op, &mut cache.device)?.map(Pending::Ready)
                };
                if let Some(y) = result {
                    self.gpu_ns += start.elapsed().as_nanos();
                    self.trace
                        .gpu("gpu_attention_host", start, device.take_dispatch());
                    cache.cursor += 1;
                    return Ok(Some(y));
                }
            }
        }
        ensure!(
            cache.device.is_none() && cache.pages.len() == pos,
            "missing host KV history"
        );
        let mut scratch = std::mem::take(&mut self.qkv_work);
        let result = (|| -> Result<Option<Pending>> {
            let (q, k, v) = if self.weights.contains_key(&names.qkv) {
                self.project_into(&names.qkv, x, n + 2 * width, &mut scratch.qkv)?;
                let (q, rest) = scratch.qkv.split_at_mut(n);
                let (k, v) = rest.split_at_mut(width);
                (q, k, v)
            } else {
                self.project_into(&names.q, x, n, &mut scratch.q)?;
                self.project_into(&names.k, x, width, &mut scratch.k)?;
                self.project_into(&names.v, x, width, &mut scratch.v)?;
                (
                    scratch.q.as_mut_slice(),
                    scratch.k.as_mut_slice(),
                    scratch.v.as_mut_slice(),
                )
            };
            let attention_time = infer_backend::profile::active().map(|s| (s, Instant::now()));
            for (pair, frequency) in self.rope_frequency.iter().enumerate() {
                let j = pair * 2;
                let (s, c) = (pos as f32 * frequency).sin_cos();
                for row in q.chunks_exact_mut(d).chain(k.chunks_exact_mut(d)) {
                    (row[j], row[j + 1]) =
                        (row[j] * c - row[j + 1] * s, row[j] * s + row[j + 1] * c);
                }
            }
            cache.pages.push(self.host_pool.write(k, v)?);
            cache.cursor += 1;
            let merged = &mut self.attention_output;
            merged.resize(n, 0.);
            merged.fill(0.);
            let scores = &mut self.attention_scores;
            scores.resize(pos + 1, 0.);
            let scale = (d as f32).sqrt();
            for (i, head) in q.chunks_exact(d).enumerate() {
                let start = i / (h / kv) * d;
                for (t, z) in scores.iter_mut().enumerate() {
                    *z = infer_cpu::dot(head, &cache.pages[t].key()[start..start + d]) / scale;
                }
                let max = scores.iter().copied().fold(f32::NEG_INFINITY, f32::max);
                for z in scores.iter_mut() {
                    *z = (*z - max).exp();
                }
                let total = scores.iter().sum::<f32>();
                for (t, z) in scores.iter().enumerate() {
                    for (dst, val) in merged[i * d..(i + 1) * d]
                        .iter_mut()
                        .zip(&cache.pages[t].value()[start..start + d])
                    {
                        *dst += (*z / total) * val;
                    }
                }
            }
            if let Some((s, t)) = attention_time {
                s.update(|v| {
                    v.operators
                        .push(("host_attention", n, t.elapsed().as_nanos() as u64))
                });
            }
            let merged = std::mem::take(&mut self.attention_output);
            let result = self.project_into(&names.attn_output, &merged, x.len(), destination);
            self.attention_output = merged;
            result.map(|()| None)
        })();
        self.qkv_work = scratch;
        result
    }
}
pub(super) fn add_residual(
    dst: &mut [f32],
    previous: Option<Box<dyn infer_backend::DecoderRead>>,
    part: &[f32],
) -> Result<()> {
    let Some(slot) = previous else {
        return add(dst, part);
    };
    let view = slot.read();
    let values = view.as_ref().as_ref();
    ensure!(
        values.len() == dst.len() && part.len() == dst.len(),
        "invalid residual width"
    );
    for ((out, a), b) in dst.iter_mut().zip(values).zip(part) {
        *out = a + b;
        ensure!(out.is_finite(), "nonfinite residual");
    }
    Ok(())
}

pub fn add(x: &mut [f32], y: &[f32]) -> Result<()> {
    ensure!(x.len() == y.len(), "wrong residual length");
    for (v, u) in x.iter_mut().zip(y) {
        *v += u;
        ensure!(v.is_finite(), "nonfinite residual");
    }
    Ok(())
}
