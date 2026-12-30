//! Timestamp storage belongs to a submission, never to a reusable activation
//! slot. Resolve before submit and map on the existing completion worker.
use super::Vulkan;
use infer_backend::profile::{Sample, active, count};
use std::{sync::mpsc, time::Instant};
use wgpu::{BufferUsages as U, CommandEncoder, ComputePass, QuerySet};

const LIMIT: u32 = 2048;
pub(super) struct Book {
    sample: Sample,
    queries: QuerySet,
    marks: Vec<(&'static str, usize)>,
    next: u32,
}
pub(super) struct Read {
    book: Book,
    data: wgpu::Buffer,
    period: f32,
    rx: mpsc::Receiver<Result<(), wgpu::BufferAsyncError>>,
}
impl Vulkan {
    pub(super) fn upload(&self, buffer: &wgpu::Buffer, offset: u64, bytes: &[u8]) {
        let t = active().map(|s| (s, Instant::now()));
        self.queue.write_buffer(buffer, offset, bytes);
        if let Some((s, start)) = t {
            s.update(|v| {
                v.write_bytes += bytes.len() as u64;
                v.upload_ns += start.elapsed().as_nanos() as u64;
            });
        }
    }
    fn stamp(&self, op: Option<(&'static str, usize)>, write: impl FnOnce(&QuerySet, u32)) {
        let Some(sample) = active() else { return };
        if !self
            .device
            .features()
            .contains(wgpu::Features::TIMESTAMP_QUERY_INSIDE_PASSES)
        {
            return;
        }
        let mut pending = self.book.borrow_mut();
        if pending.as_ref().is_some_and(|b| !sample.same(&b.sample)) {
            *pending = None;
        }
        let book = pending.get_or_insert_with(|| Book {
            sample,
            queries: self.device.create_query_set(&wgpu::QuerySetDescriptor {
                label: Some("operation timestamps"),
                ty: wgpu::QueryType::Timestamp,
                count: LIMIT,
            }),
            marks: Vec::new(),
            next: 0,
        });
        if book.next >= LIMIT {
            book.sample.update(|s| s.invalid_timestamps = true);
            return;
        }
        if let Some(mark) = op {
            book.marks.push(mark)
        }
        write(&book.queries, book.next);
        book.next += 1;
    }
    pub(super) fn mark(&self, pass: &mut ComputePass<'_>, op: Option<(&'static str, usize)>) {
        self.stamp(op, |q, i| pass.write_timestamp(q, i))
    }
    pub(super) fn copy(
        &self,
        enc: &mut CommandEncoder,
        from: &wgpu::Buffer,
        to: &wgpu::Buffer,
        offset: u64,
        size: u64,
    ) {
        count(|s| s.copy_bytes += size);
        self.stamp(Some(("copy", size as usize)), |q, i| {
            enc.write_timestamp(q, i)
        });
        enc.copy_buffer_to_buffer(from, 0, to, offset, size);
        self.stamp(None, |q, i| enc.write_timestamp(q, i));
    }
    pub(super) fn issue(&self, mut enc: CommandEncoder) -> (wgpu::SubmissionIndex, Option<Read>) {
        let sample = active();
        let pending = self
            .book
            .take()
            .filter(|b| sample.as_ref().is_some_and(|s| s.same(&b.sample)))
            .map(|book| {
                let size = u64::from(book.next) * 8;
                let make = |usage| {
                    self.device.create_buffer(&wgpu::BufferDescriptor {
                        label: None,
                        size,
                        usage,
                        mapped_at_creation: false,
                    })
                };
                let resolve = make(U::QUERY_RESOLVE | U::COPY_SRC);
                let data = make(U::COPY_DST | U::MAP_READ);
                enc.resolve_query_set(&book.queries, 0..book.next, &resolve, 0);
                enc.copy_buffer_to_buffer(&resolve, 0, &data, 0, size);
                (book, data)
            });
        let commands = enc.finish();
        let start = sample.as_ref().map(|_| Instant::now());
        let index = self.queue.submit([commands]);
        if let (Some(s), Some(t)) = (sample, start) {
            s.update(|v| {
                v.submits += 1;
                v.submit_ns += t.elapsed().as_nanos() as u64;
            })
        }
        let read = pending.map(|(book, data)| {
            let (tx, rx) = mpsc::sync_channel(1);
            data.slice(..).map_async(wgpu::MapMode::Read, move |r| {
                let _ = tx.send(r);
            });
            Read {
                book,
                data,
                rx,
                period: self.queue.get_timestamp_period(),
            }
        });
        (index, read)
    }
}
pub(super) fn collect(read: Option<Read>) {
    let Some(Read {
        book,
        data,
        period,
        rx,
    }) = read
    else {
        return;
    };
    let ok = matches!(rx.recv(), Ok(Ok(())));
    book.sample.update(|s| {
        if !ok || book.next as usize != 2 * book.marks.len() {
            s.invalid_timestamps = true;
            return;
        }
        let view = data.slice(..).get_mapped_range();
        for ((name, width), pair) in book.marks.into_iter().zip(view.chunks_exact(16)) {
            let a = u64::from_le_bytes(pair[..8].try_into().unwrap());
            let b = u64::from_le_bytes(pair[8..].try_into().unwrap());
            if let Some(delta) = b.checked_sub(a) {
                s.operators.push((
                    name,
                    width,
                    (delta as f64 * f64::from(period)).round() as u64,
                ));
            } else {
                s.invalid_timestamps = true
            }
        }
    });
}
