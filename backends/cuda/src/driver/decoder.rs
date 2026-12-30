//! Resident decoder. The two existing CUDA work rows hold the residual and
//! attention/head scratch. Extra storage is reserved when the model is loaded.
use super::attention::{DeviceAttention, Projection};
use super::*;
use anyhow::{Context, Result, ensure};
use cudarc::driver::{CudaSlice, DevicePtr, DevicePtrMut};
use infer_backend::{ChainConfig, ChainInput, ChainOutput, DeviceCache};
use std::time::Instant;

struct Layer {
    qkv: Box<[usize]>,
    output: usize,
    gate: usize,
    up: Option<usize>,
    down: usize,
    ffn: usize,
}

struct Head {
    matrix: usize,
    rows: usize,
}

pub(super) struct Decoder {
    layers: Vec<Layer>,
    embedding: Option<(usize, usize)>,
    head: Option<Head>,
    width: usize,
    eps: f32,
    norms: CudaSlice<f32>,
    normalized: CudaSlice<f32>,
    projected: CudaSlice<f32>,
    gate: CudaSlice<f32>,
    up: CudaSlice<f32>,
    winner: CudaSlice<u32>,
    embed: Function,
    rms: Function,
    residual: Function,
    swiglu: Function,
    merge: Function,
}

macro_rules! launch {
    ($kernel:expr, $stream:expr, $grid:expr, $threads:expr, $($arg:expr),+ $(,)?) => {{
        let mut args = [$(parameter($arg)),+];
        // SAFETY: the resident configuration validates all shapes and retains
        // the weights, activation and KV leases through stream completion.
        unsafe {
            ($kernel).launch($stream, LaunchConfig {
                grid_dim: ($grid, 1, 1), block_dim: ($threads, 1, 1), shared_mem_bytes: 0,
            }, &mut args)?;
        }
        profile::count(|s| s.submits += 1);
    }};
}

impl Cuda {
    pub(super) fn configure_chain(
        &mut self,
        config: ChainConfig<'_>,
        budget: usize,
    ) -> Result<usize> {
        let project = Projection {
            stream: &self.stream,
            dense: &self.kernel,
            packed: &self.packed,
            weights: &self.weights,
            stripes: &self.attention_stripes,
        };
        let width = config.width;
        ensure!(
            (1..=16384).contains(&width) && config.eps.is_finite() && config.eps > 0.,
            "invalid CUDA decoder geometry"
        );
        if let Some((embedding, rows)) = config.embedding {
            project.validate(embedding, width, rows, false)?;
        }
        if let Some(head) = &config.head {
            ensure!(head.norm.len() == width, "invalid CUDA head norm");
            project.validate(head.matrix, width, head.rows, false)?;
        }
        if !config.layers.is_empty() {
            let arena = self.kv.as_ref().context("CUDA decoder requires KV arena")?;
            let geometry = &arena.config;
            let queries = geometry.heads * geometry.dim;
            let kv = geometry.kv_heads * geometry.dim;
            ensure!(
                config.layers.len() == geometry.layers && width == queries,
                "invalid CUDA decoder layers"
            );
            for layer in config.layers {
                match layer.qkv {
                    [fused] => project.validate(*fused, width, queries + 2 * kv, false)?,
                    [q, k, v] => {
                        project.validate(*q, width, queries, false)?;
                        project.validate(*k, width, kv, false)?;
                        project.validate(*v, width, kv, false)?;
                    }
                    _ => anyhow::bail!("invalid resident QKV"),
                }
                project.validate(layer.attention_output, queries, width, false)?;
                project.validate(layer.down, layer.ffn, width, false)?;
                project.validate(layer.gate, width, layer.ffn, layer.up.is_none())?;
                if let Some(up) = layer.up {
                    project.validate(up, width, layer.ffn, false)?;
                } else {
                    ensure!(layer.gate < self.weights.len(), "striped fused CUDA FFN");
                }
                ensure!(
                    layer.norms.iter().all(|norm| norm.len() == width),
                    "invalid CUDA layer norms"
                );
            }
        }
        let norms: Vec<f32> = config
            .layers
            .iter()
            .flat_map(|l| l.norms.into_iter().flatten())
            .chain(config.head.iter().flat_map(|head| head.norm))
            .copied()
            .collect();
        ensure!(
            norms.iter().all(|value| value.is_finite()),
            "nonfinite CUDA norm"
        );
        let ffn = config.layers.iter().map(|l| l.ffn).max().unwrap_or(1);
        let up = config
            .layers
            .iter()
            .filter(|l| l.up.is_some())
            .map(|l| l.ffn)
            .max()
            .unwrap_or(1);
        let bytes = 4 * (norms.len() + 2 * width + ffn + up + 2);
        let attention = self
            .kv
            .as_ref()
            .map_or(0, attention::Arena::workspace_bytes);
        ensure!(
            bytes <= budget.saturating_sub(attention),
            "CUDA decoder workspace exceeds stage budget"
        );
        let stream = &self.stream;
        let module = Module::load(stream.context(), include_str!("../decoder.ptx"))?;
        self.decoder = Some(Decoder {
            layers: config
                .layers
                .iter()
                .map(|l| Layer {
                    qkv: l.qkv.into(),
                    output: l.attention_output,
                    gate: l.gate,
                    up: l.up,
                    down: l.down,
                    ffn: l.ffn,
                })
                .collect(),
            embedding: config.embedding,
            head: config.head.map(|head| Head {
                matrix: head.matrix,
                rows: head.rows,
            }),
            width,
            eps: config.eps,
            norms: stream.memcpy_stod(&norms)?,
            normalized: stream.alloc_zeros(width)?,
            projected: stream.alloc_zeros(width)?,
            gate: stream.alloc_zeros(ffn)?,
            up: stream.alloc_zeros(up)?,
            winner: stream.alloc_zeros(2)?,
            embed: module.function(c"embedding_row")?,
            rms: module.function(c"rms")?,
            residual: module.function(c"residual")?,
            swiglu: module.function(c"swiglu")?,
            merge: module.function(c"merge_winner")?,
        });
        Ok(bytes)
    }

    // One call owns all intermediate buffers until one completion point.
    // Host activation I/O is available only at a network boundary.
    pub(super) fn layer_chain(
        &mut self,
        input: ChainInput<'_>,
        output: ChainOutput<'_>,
        pos: usize,
        capacity: usize,
        caches: &mut [&mut Option<DeviceCache>],
    ) -> Result<Option<u32>> {
        let mut row = [0; 1];
        let selected = matches!(output, ChainOutput::Token);
        self.execute_chain(input, output, pos, capacity, caches, &mut row, false)?;
        Ok(selected.then_some(row[0]))
    }

    pub(super) fn select_chain_head(
        &mut self,
        input: &[f32],
        score: bool,
    ) -> Result<Option<(u32, f32)>> {
        if self.decoder.as_ref().is_none_or(|d| d.head.is_none()) {
            return Ok(None);
        }
        let mut pick = [0; 2];
        self.execute_chain(
            ChainInput::Activation(input),
            ChainOutput::Token,
            0,
            0,
            &mut [],
            &mut pick[..if score { 2 } else { 1 }],
            true,
        )?;
        Ok(Some((pick[0], f32::from_bits(pick[1]))))
    }

    #[allow(clippy::too_many_arguments)]
    fn execute_chain(
        &mut self,
        input: ChainInput<'_>,
        output: ChainOutput<'_>,
        pos: usize,
        capacity: usize,
        caches: &mut [&mut Option<DeviceCache>],
        pick: &mut [u32],
        head_only: bool,
    ) -> Result<()> {
        let decoder = self.decoder.as_mut().context("missing CUDA decoder")?;
        ensure!(
            if head_only {
                caches.is_empty()
            } else {
                caches.len() == decoder.layers.len()
            },
            "incomplete CUDA layer caches"
        );
        let stream = &self.stream;
        stream.context().bind_to_thread()?;
        let selection = matches!(output, ChainOutput::Token);
        let head = if selection {
            Some(decoder.head.as_ref().context("missing CUDA output head")?)
        } else {
            None
        };
        let dim = decoder.width as u32;
        let result = (|| -> Result<()> {
            let measured_start = mark(stream)?;
            let project = Projection {
                stream,
                dense: &self.kernel,
                packed: &self.packed,
                weights: &self.weights,
                stripes: &self.attention_stripes,
            };
            match input {
                ChainInput::Token(token) => {
                    let (matrix, rows) = decoder.embedding.context("missing CUDA embedding")?;
                    ensure!(token < rows, "invalid CUDA input token");
                    let mut index = token;
                    let mut found = false;
                    let (x, _x) = self.a.device_ptr_mut(stream);
                    for &slot in project.ids(&matrix)? {
                        let (_, n, kind, _, weights) = &self.weights[slot];
                        if index < *n {
                            let (weights, _weights) = weights.device_ptr(stream);
                            let row = index as u32;
                            launch!(
                                &decoder.embed,
                                stream,
                                dim.div_ceil(128),
                                128,
                                &weights,
                                &x,
                                &row,
                                &dim,
                                kind
                            );
                            found = true;
                            break;
                        }
                        index -= n;
                    }
                    ensure!(found, "incomplete CUDA embedding matrix");
                }
                ChainInput::Activation(values) => {
                    ensure!(
                        values.len() == decoder.width && values.iter().all(|v| v.is_finite()),
                        "invalid CUDA input activation"
                    );
                    stream.memcpy_htod(values, &mut self.a.slice_mut(..decoder.width))?;
                    profile::count(|s| s.write_bytes += std::mem::size_of_val(values) as u64);
                }
            }
            {
                let (x, _x) = self.a.device_ptr_mut(stream);
                let (scratch, _scratch) = self.b.device_ptr_mut(stream);
                let (norms, _norms) = decoder.norms.device_ptr(stream);
                let (normalized, _normalized) = decoder.normalized.device_ptr_mut(stream);
                if !head_only && !caches.is_empty() {
                    let arena = self.kv.as_mut().context("missing CUDA KV arena")?;
                    let (residual, _residual) = decoder.projected.device_ptr_mut(stream);
                    let (gate, _gate) = decoder.gate.device_ptr_mut(stream);
                    let (up, _up) = decoder.up.device_ptr_mut(stream);
                    for (index, (layer, cache)) in
                        decoder.layers.iter().zip(caches.iter_mut()).enumerate()
                    {
                        let state = arena.cache(cache, pos, capacity)?;
                        ensure!(state.layer == index, "CUDA KV layer mismatch");
                        let first = norms + 8 * (index * decoder.width) as u64;
                        let second = first + 4 * u64::from(dim);
                        launch!(
                            &decoder.rms,
                            stream,
                            1,
                            128,
                            &x,
                            &first,
                            &normalized,
                            &dim,
                            &decoder.eps
                        );
                        arena.enqueue(
                            &project,
                            &self.attention,
                            DeviceAttention {
                                slots: &layer.qkv,
                                output: layer.output,
                                input: normalized,
                                target: residual,
                                merged: scratch,
                                width: decoder.width,
                                pos,
                                sample: false,
                            },
                            state,
                        )?;
                        launch!(
                            &decoder.residual,
                            stream,
                            dim.div_ceil(128),
                            128,
                            &x,
                            &residual,
                            &dim
                        );
                        launch!(
                            &decoder.rms,
                            stream,
                            1,
                            128,
                            &x,
                            &second,
                            &normalized,
                            &dim,
                            &decoder.eps
                        );
                        if let Some(up_slot) = layer.up {
                            project.write(
                                layer.gate,
                                normalized,
                                gate,
                                decoder.width,
                                layer.ffn,
                            )?;
                            project.write(up_slot, normalized, up, decoder.width, layer.ffn)?;
                            let width = layer.ffn as u32;
                            launch!(
                                &decoder.swiglu,
                                stream,
                                width.div_ceil(128),
                                128,
                                &gate,
                                &up,
                                &width
                            );
                        } else {
                            project.stripe(layer.gate, normalized, gate)?;
                        }
                        project.write(layer.down, gate, residual, layer.ffn, decoder.width)?;
                        launch!(
                            &decoder.residual,
                            stream,
                            dim.div_ceil(128),
                            128,
                            &x,
                            &residual,
                            &dim
                        );
                    }
                }
                if let Some(head) = head {
                    let weights = norms + 8 * (decoder.layers.len() * decoder.width) as u64;
                    launch!(
                        &decoder.rms,
                        stream,
                        1,
                        128,
                        &x,
                        &weights,
                        &normalized,
                        &dim,
                        &decoder.eps
                    );
                    let (candidate, _candidate) = self.winner.device_ptr_mut(stream);
                    let (winner, _winner) = decoder.winner.device_ptr_mut(stream);
                    let mut offset = 0;
                    for &slot in project.ids(&head.matrix)? {
                        let n = self.weights[slot].1 as u32;
                        project.stripe(slot, normalized, scratch)?;
                        launch!(&self.select, stream, 1, 256, &scratch, &candidate, &n);
                        launch!(
                            &decoder.merge,
                            stream,
                            1,
                            1,
                            &candidate,
                            &winner,
                            &offset,
                            &n
                        );
                        offset += n;
                    }
                }
            }
            let measured_end = mark(stream)?;
            let wait = Instant::now();
            match output {
                ChainOutput::Activation(row) => {
                    ensure!(
                        row.len() == decoder.width,
                        "invalid CUDA network activation width"
                    );
                    stream.memcpy_dtoh(&self.a.slice(..decoder.width), row)?;
                    self.done.record(stream)?;
                    self.done.synchronize()?;
                    ensure!(
                        row.iter().all(|v| v.is_finite()),
                        "nonfinite CUDA network activation"
                    );
                    profile::count(|s| s.readback_bytes += std::mem::size_of_val(row) as u64);
                }
                ChainOutput::Token => {
                    stream.memcpy_dtoh(&decoder.winner.slice(..pick.len()), pick)?;
                    self.done.record(stream)?;
                    self.done.synchronize()?;
                    ensure!(
                        pick[0] < head.unwrap().rows as u32,
                        "invalid CUDA head result"
                    );
                    profile::count(|s| s.readback_bytes += std::mem::size_of_val(pick) as u64);
                }
                ChainOutput::Discard => {
                    self.done.record(stream)?;
                    self.done.synchronize()?;
                }
            }
            elapsed(
                measured_start.as_ref(),
                measured_end.as_ref(),
                "decoder",
                decoder.width,
            )?;
            profile::count(|s| s.poll_ns += wait.elapsed().as_nanos() as u64);
            Ok(())
        })();
        if result.is_err() {
            let _ = stream.synchronize();
        }
        result?;
        if let Some(arena) = &self.kv {
            for cache in caches {
                let state = arena.cache(cache, pos, capacity)?;
                state.written = state.written.max(pos + 1);
            }
        }
        Ok(())
    }
}
