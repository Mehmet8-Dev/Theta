//! Two tensor ranks, contiguous token-row ownership between projections.
use super::{Cache, MatrixLink, Profile, Stage, Work, math::Phase};
use anyhow::{Context, Result, ensure};
use infer_backend::{DecoderResult, Pending, ProjectionValues, ReductionRow};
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
                    let (batch, rows) = match pending {
                        Pending::Mapped(output) => {
                            (ProjectionValues::Mapped(output.await?), Vec::new())
                        }
                        Pending::Tensor(output) => output.await?,
                        other => (ProjectionValues::Host(other.complete().await?), Vec::new()),
                    };
                    timing.gpu_wait += wait.elapsed().as_nanos();
                    if self.sequence_int8 && rows.len() == work.len() {
                        drop(batch);
                        self.sequence_gpu_reduce(link, call(step + 1), rows, &mut residual, timing)
                            .await?;
                        timing.sequence_parallel_int8_ffn += 1;
                        continue;
                    }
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
                if self.sequence_int8 && matches!(phase, Phase::Attention(_)) {
                    let mut projected = arrayvec::ArrayVec::<_, 4>::new();
                    let mut rows = Vec::with_capacity(work.len());
                    for (item, input) in work.iter().zip(normalized.chunks_exact(width)) {
                        let submitted = Instant::now();
                        let gpu_before = self.gpu_ns;
                        let pending = self.attention_projection_into(
                            layer,
                            input,
                            cache,
                            item.pos,
                            true,
                            &mut projection,
                        )?;
                        timing.sequence_parallel_gpu_projections +=
                            u64::from(self.gpu_ns > gpu_before);
                        timing.compute += submitted.elapsed().as_nanos();
                        let wait = Instant::now();
                        let (values, mut resident) = match pending {
                            Some(Pending::Tensor(output)) => output.await?,
                            Some(Pending::Mapped(output)) => {
                                (ProjectionValues::Mapped(output.await?), Vec::new())
                            }
                            Some(other) => {
                                (ProjectionValues::Host(other.complete().await?), Vec::new())
                            }
                            None => (
                                ProjectionValues::Host(std::mem::take(&mut projection)),
                                Vec::new(),
                            ),
                        };
                        timing.gpu_wait += wait.elapsed().as_nanos();
                        projected.push(values);
                        rows.append(&mut resident);
                    }
                    if rows.len() == work.len() {
                        drop(projected);
                        self.sequence_gpu_reduce(link, call(step + 1), rows, &mut residual, timing)
                            .await?;
                        timing.sequence_parallel_int8_attention += 1;
                    } else {
                        for (values, output) in
                            projected.into_iter().zip(partial.chunks_exact_mut(width))
                        {
                            output.copy_from_slice(&values.into_host());
                        }
                        let start = Instant::now();
                        sequence_reduce_scatter(
                            link,
                            call(step + 1),
                            &partial,
                            &mut residual,
                            &mut scratch,
                        )
                        .await?;
                        timing.network += start.elapsed().as_nanos();
                        timing.all_reduce += 1;
                    }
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

    async fn sequence_gpu_reduce(
        &self,
        link: &MatrixLink,
        call: Call,
        rows: Vec<ReductionRow>,
        residual: &mut [f32],
        timing: &mut Profile,
    ) -> Result<()> {
        let start = Instant::now();
        let peer = 1 - self.rank;
        let outgoing = call.shape.iter().product::<usize>() - residual.len();
        let owned = sequence_extent(call.shape, self.rank);
        let (mut remote, packing) = self
            .device
            .lock()
            .unwrap()
            .sequence_int8_pack(rows, owned, residual)?;
        timing.compute += start.elapsed().as_nanos();
        let start = Instant::now();
        let send = async {
            let (wire, state) = packing.await?;
            let wire = wire.into_bytes();
            let tag = u32::from_le_bytes(wire[..4].try_into()?);
            let bytes = match tag {
                2 => outgoing * 4,
                7 => outgoing + 4,
                _ => anyhow::bail!("invalid GPU sequence packet"),
            };
            link.send_encoded(
                peer,
                call.sequence,
                outgoing,
                tag as u8,
                wire.slice(4..4 + bytes),
            )
            .await?;
            Ok::<_, anyhow::Error>(state)
        };
        let receive = async {
            let mut target = remote.write();
            link.receive_encoded(peer, call.sequence, target.as_mut().as_mut())
                .await
        };
        let (state, tag) = tokio::try_join!(send, receive)?;
        timing.network += start.elapsed().as_nanos();
        let start = Instant::now();
        let pending = self
            .device
            .lock()
            .unwrap()
            .sequence_int8_merge(state, remote, tag)?;
        let DecoderResult::Mapped(output) = pending.await? else {
            anyhow::bail!("missing mapped GPU sequence residual")
        };
        let view = output.read();
        let values = view.as_ref().as_ref();
        ensure!(
            values.len() == residual.len() && values.iter().all(|v| v.is_finite()),
            "invalid GPU sequence residual"
        );
        residual.copy_from_slice(values);
        timing.gpu_wait += start.elapsed().as_nanos();
        timing.all_reduce += 1;
        Ok(())
    }
}
