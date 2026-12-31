//! Logical dense matrices retain their uploaded row stripes. Dispatches write
//! disjoint spans of the same batch scratch buffer.
use super::Vulkan;
use wgpu::{BindGroup, Buffer, BufferUsages, ComputePipeline, util::DeviceExt};

pub(super) struct Matrix {
    slots: Vec<usize>,
    columns: usize,
    rows: usize,
}

pub(super) struct Projection {
    pub binding: BindGroup,
    pub rows: usize,
    pub kind: u32,
}

impl Vulkan {
    pub(super) fn register_stripes(&mut self, slots: &[usize]) -> Option<usize> {
        let (&first, rest) = slots.split_first()?;
        let &(columns, mut rows, kind, gated, _) = self.weights.get(first)?;
        if rest.is_empty() {
            return Some(first);
        }
        if kind != 0 || gated {
            return None;
        }
        for &slot in rest {
            let &(k, n, 0, false, _) = self.weights.get(slot)? else {
                return None;
            };
            if k != columns {
                return None;
            }
            rows = rows.checked_add(n)?;
        }
        let id = usize::MAX - self.striped.len();
        self.striped.push(Matrix {
            slots: slots.to_vec(),
            columns,
            rows,
        });
        Some(id)
    }

    pub(super) fn matrix_shape(&self, id: usize) -> Option<(usize, usize, u32, bool)> {
        if let Some(&(k, n, kind, gated, _)) = self.weights.get(id) {
            Some((k, n, kind, gated))
        } else {
            let matrix = self.striped.get(usize::MAX - id)?;
            Some((matrix.columns, matrix.rows, 0, false))
        }
    }

    pub(super) fn matrix_slots<'a>(&'a self, id: &'a usize) -> &'a [usize] {
        self.striped
            .get(usize::MAX - *id)
            .map_or(std::slice::from_ref(id), |matrix| &matrix.slots)
    }

    pub(super) fn bind_stripe(
        &self,
        pipe: &ComputePipeline,
        slot: usize,
        up: Option<usize>,
        scratch: [&Buffer; 2],
        shape: [u32; 4],
    ) -> BindGroup {
        self.bind_stripe_input(
            pipe,
            slot,
            up,
            scratch[0].as_entire_binding(),
            scratch[1],
            shape,
        )
    }

    pub(super) fn bind_stripe_input(
        &self,
        pipe: &ComputePipeline,
        slot: usize,
        up: Option<usize>,
        input: wgpu::BindingResource<'_>,
        output: &Buffer,
        shape: [u32; 4],
    ) -> BindGroup {
        let uniform = self
            .device
            .create_buffer_init(&wgpu::util::BufferInitDescriptor {
                label: Some("Theta projection stripe"),
                contents: bytemuck::cast_slice(&shape),
                usage: BufferUsages::UNIFORM,
            });
        let entries: Vec<_> = std::iter::once(input)
            .chain([&self.resident[slot], output, &uniform].map(Buffer::as_entire_binding))
            .chain(up.map(|u| self.resident[u].as_entire_binding()))
            .enumerate()
            .map(|(i, resource)| wgpu::BindGroupEntry {
                binding: i as u32,
                resource,
            })
            .collect();
        self.device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: None,
            layout: &pipe.get_bind_group_layout(0),
            entries: &entries,
        })
    }

    pub(super) fn reverse_stripes(&self, id: usize, stride: usize) -> Vec<Projection> {
        let mut offset = 0;
        self.matrix_slots(&id)
            .iter()
            .map(|&slot| {
                let (k, rows, kind, _, _) = self.weights[slot];
                let binding = if rows == stride {
                    self.downstream[slot].as_ref().unwrap().clone()
                } else {
                    self.bind_stripe(
                        &self.packed,
                        slot,
                        None,
                        [&self.y, &self.x],
                        [stride as u32, offset << 1, k as u32, kind],
                    )
                };
                offset += rows as u32;
                Projection {
                    binding,
                    rows,
                    kind,
                }
            })
            .collect()
    }

    pub(super) fn gate_stripes(&self, gate: usize, up: usize, width: usize) -> Vec<Projection> {
        let mut gate = self.matrix_slots(&gate).iter().copied();
        let mut up = self.matrix_slots(&up).iter().copied();
        let next = |slots: &mut std::iter::Copied<std::slice::Iter<'_, usize>>| {
            slots
                .next()
                .map(|slot| (slot, self.weights[slot].1, 0usize))
        };
        let (mut left, mut right) = (next(&mut gate), next(&mut up));
        let mut offset = 0;
        let mut out = Vec::new();
        while let (Some((g, g_rows, g_start)), Some((u, u_rows, u_start))) = (left, right) {
            let rows = (g_rows - g_start).min(u_rows - u_start);
            let k = self.weights[g].0;
            // Gate and up may have different boundaries because they upload
            // under different staging budgets. Encode both local row starts.
            let starts = g_start as u32 | ((u_start as u32) << 16);
            let binding = self.bind_stripe(
                &self.dense_gate,
                g,
                Some(u),
                [&self.x, &self.y],
                [width as u32, (offset << 1) | 1, k as u32, starts],
            );
            out.push(Projection {
                binding,
                rows,
                kind: 0,
            });
            offset += rows as u32;
            left = if g_start + rows == g_rows {
                next(&mut gate)
            } else {
                Some((g, g_rows, g_start + rows))
            };
            right = if u_start + rows == u_rows {
                next(&mut up)
            } else {
                Some((u, u_rows, u_start + rows))
            };
        }
        debug_assert_eq!(offset as usize, width);
        out
    }
}
