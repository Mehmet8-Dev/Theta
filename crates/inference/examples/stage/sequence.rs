//! Two tensor ranks, contiguous token-row ownership between projections.
use super::{Cache, MatrixLink, Profile, Stage, Work, math::Phase};
use anyhow::{Context, Result};
use infer_backend::{Pending, ProjectionValues};
use infer_transport::collective::{
    Call, sequence_all_gather, sequence_extent, sequence_reduce_scatter,
};
use std::time::Instant;

impl Stage {
    pub(super) async fn sequence_prefill(
        &mut self,
        link: &MatrixLink,
        tick: usize,
        work: &mut [Work],
        caches: &mut [Cache],
        timing: &mut Profile,
    ) -> Result<()> {
        let width = self.plan.spec.dim;
        let shape = [work.len(), width];
        let layers = self.plan.spec.layers;
        let owned = sequence_extent(shape, self.rank);
        let first = owned.start / width;
        let last = owned.end / width;
        // A separate step domain for sequence collectives. Normal decode
        // continues to use its original tensor exchange steps.
        let base = (1u32 << 30)
            .checked_add(u32::try_from(tick * (layers * 4 + 1))?)
            .context("sequence step overflow")?;
        let call = |offset| Call::new(link.transfer_plan(), base + offset, shape);
        let mut residual = vec![0.; owned.len()];
        let mut normalized = vec![0.; work.len() * width];
        let mut partial = normalized.clone();
        let mut scratch = vec![0.; owned.len()];
        let mut row = Vec::with_capacity(width);
        let mut projection = Vec::with_capacity(width);
        for (item, dst) in work[first..last]
            .iter()
            .zip(residual.chunks_exact_mut(width))
        {
            self.embed_into(item.token, dst)?;
        }
        for (layer, cache) in caches.iter_mut().enumerate() {
            for (phase, offset) in [(Phase::Attention(layer), 0), (Phase::Ffn(layer), 2)] {
                let started = Instant::now();
                for (index, input) in (first..last).zip(residual.chunks_exact(width)) {
                    self.normalize_into(phase, input, &mut row)?;
                    normalized[index * width..(index + 1) * width].copy_from_slice(&row);
                }
                timing.compute += started.elapsed().as_nanos();
                let step = layer as u32 * 4 + offset;
                let started = Instant::now();
                sequence_all_gather(link, call(step), &mut normalized).await?;
                timing.network += started.elapsed().as_nanos();
                let started = Instant::now();
                if matches!(phase, Phase::Ffn(_))
                    && self.gpu
                    && !self.ane_layers[layer]
                    && work.len() <= self.batch_limits[layer].1
                {
                    let mut inputs: [&[f32]; 4] = [&[]; 4];
                    for (slot, row) in inputs.iter_mut().zip(normalized.chunks_exact(width)) {
                        *slot = row;
                    }
                    let pending = self
                        .ffn_rows_into(layer, &inputs[..work.len()], true, &mut projection)?
                        .context("missing batched sequence FFN output")?;
                    timing.compute += started.elapsed().as_nanos();
                    timing.sequence_parallel_gpu_projections += work.len() as u64;
                    timing.sequence_parallel_ffn_batches += 1;
                    timing.sequence_parallel_ffn_batched_rows += work.len() as u64;
                    let wait = Instant::now();
                    let batch = match pending {
                        Pending::Mapped(output) => ProjectionValues::Mapped(output.await?),
                        Pending::Tensor(output) => output.await?.0,
                        other => ProjectionValues::Host(other.complete().await?),
                    };
                    timing.gpu_wait += wait.elapsed().as_nanos();
                    let start = Instant::now();
                    // Hold the read lease until the collective finishes sending this batch.
                    let view;
                    let values = match &batch {
                        ProjectionValues::Mapped(slot) => {
                            view = slot.read();
                            let values = view.as_ref().as_ref();
                            timing.sequence_parallel_ffn_mapped_bytes +=
                                std::mem::size_of_val(values) as u64;
                            values
                        }
                        ProjectionValues::Host(values) => values.as_slice(),
                    };
                    sequence_reduce_scatter(
                        link,
                        call(step + 1),
                        values,
                        &mut residual,
                        &mut scratch,
                    )
                    .await?;
                    timing.network += start.elapsed().as_nanos();
                    timing.all_reduce += 1;
                    continue;
                }
                for ((item, input), out) in work
                    .iter()
                    .zip(normalized.chunks_exact(width))
                    .zip(partial.chunks_exact_mut(width))
                {
                    let gpu_before = self.gpu_ns;
                    let pending = match phase {
                        Phase::Attention(_) => self.attention_projection_into(
                            layer,
                            input,
                            cache,
                            item.pos,
                            false,
                            &mut projection,
                        )?,
                        Phase::Ffn(_) => {
                            self.ffn_rows_into(layer, &[input], false, &mut projection)?
                        }
                    };
                    timing.sequence_parallel_gpu_projections += u64::from(self.gpu_ns > gpu_before);
                    if matches!(phase, Phase::Ffn(_)) && self.ane_layers[layer] {
                        timing.sequence_parallel_ane_rows += 1;
                        timing.ane_jobs += 1;
                    }
                    if let Some(pending) = pending {
                        out.copy_from_slice(&pending.immediate()?);
                    } else {
                        out.copy_from_slice(&projection);
                    }
                }
                timing.compute += started.elapsed().as_nanos();
                let started = Instant::now();
                sequence_reduce_scatter(
                    link,
                    call(step + 1),
                    &partial,
                    &mut residual,
                    &mut scratch,
                )
                .await?;
                timing.network += started.elapsed().as_nanos();
                timing.all_reduce += 1;
            }
        }
        if work.iter().any(|item| item.predict) {
            normalized[owned].copy_from_slice(&residual);
            let started = Instant::now();
            sequence_all_gather(link, call((layers * 4) as u32), &mut normalized).await?;
            timing.network += started.elapsed().as_nanos();
            for (item, row) in work.iter_mut().zip(normalized.chunks_exact(width)) {
                if item.predict {
                    item.activation.extend_from_slice(row);
                }
            }
        }
        timing.steps += (work.len() * layers) as u64;
        timing.sequence_parallel_rows += work.len() as u64;
        Ok(())
    }
}
