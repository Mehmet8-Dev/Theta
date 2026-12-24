//! Hardware-only Vulkan compute, with explicit host readback.
use anyhow::{Context, Result};
use infer_backend::{Backend, Projection};
use wgpu::BufferUsages as Usage;

struct Vulkan {
    name: String,
    device: wgpu::Device,
    queue: wgpu::Queue,
    pipeline: wgpu::ComputePipeline,
    x: wgpu::Buffer,
    w: wgpu::Buffer,
    y: wgpu::Buffer,
    shape: wgpu::Buffer,
    read: wgpu::Buffer,
    group: wgpu::BindGroup,
    weights: Vec<(usize, usize, wgpu::BindGroup)>,
}

pub fn open(index: usize) -> Result<Box<dyn Backend>> {
    anyhow::ensure!(
        wgpu::Instance::enabled_backend_features().contains(wgpu::Backends::VULKAN),
        "Vulkan unavailable in this build"
    );
    let instance = wgpu::Instance::new(&wgpu::InstanceDescriptor {
        backends: wgpu::Backends::VULKAN,
        ..Default::default()
    });
    let adapter = instance
        .enumerate_adapters(wgpu::Backends::VULKAN)
        .into_iter()
        .filter(|a| {
            matches!(
                a.get_info().device_type,
                wgpu::DeviceType::DiscreteGpu | wgpu::DeviceType::IntegratedGpu
            )
        })
        .nth(index)
        .context("no matching Vulkan GPU")?;
    let (device, queue) = pollster::block_on(adapter.request_device(
        &wgpu::DeviceDescriptor {
            required_limits: wgpu::Limits::downlevel_defaults().using_alignment(adapter.limits()),
            ..Default::default()
        },
        None,
    ))?;
    device.push_error_scope(wgpu::ErrorFilter::Validation);
    let module = device.create_shader_module(wgpu::include_wgsl!("project.wgsl"));
    let pipeline = device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
        label: Some("Theta F32 projection"),
        layout: None,
        module: &module,
        entry_point: Some("project"),
        compilation_options: Default::default(),
        cache: None,
    });
    if let Some(e) = pollster::block_on(device.pop_error_scope()) {
        return Err(e.into());
    }
    // Reuse bounded buffers for every shape admitted by Projection.
    device.push_error_scope(wgpu::ErrorFilter::OutOfMemory);
    device.push_error_scope(wgpu::ErrorFilter::Validation);
    let allocate = |size, usage| {
        device.create_buffer(&wgpu::BufferDescriptor {
            label: None,
            size,
            usage,
            mapped_at_creation: false,
        })
    };
    let x = allocate(128 * 512 * 4, Usage::STORAGE | Usage::COPY_DST);
    let w = allocate(512 * 512 * 4, Usage::STORAGE | Usage::COPY_DST);
    let y = allocate(128 * 512 * 4, Usage::STORAGE | Usage::COPY_SRC);
    let shape = allocate(16, Usage::UNIFORM | Usage::COPY_DST);
    let read = allocate(128 * 512 * 4, Usage::MAP_READ | Usage::COPY_DST);
    let entries: Vec<_> = [&x, &w, &y, &shape]
        .iter()
        .enumerate()
        .map(|(i, b)| wgpu::BindGroupEntry {
            binding: i as u32,
            resource: b.as_entire_binding(),
        })
        .collect();
    let group = device.create_bind_group(&wgpu::BindGroupDescriptor {
        label: None,
        layout: &pipeline.get_bind_group_layout(0),
        entries: &entries,
    });

    let validation = pollster::block_on(device.pop_error_scope());
    let memory = pollster::block_on(device.pop_error_scope());
    if let Some(e) = validation.or(memory) {
        return Err(e.into());
    }
    Ok(Box::new(Vulkan {
        x,
        w,
        y,
        shape,
        read,
        group,
        weights: Vec::new(),
        name: format!("vulkan:{index} {}", adapter.get_info().name),
        device,
        queue,
        pipeline,
    }))
}

impl Backend for Vulkan {
    fn pin_rows(&mut self, w: &[f32], k: usize) -> Result<usize> {
        use wgpu::util::DeviceExt;
        let n = infer_backend::stripe(w, k)?;
        let d = &self.device;
        d.push_error_scope(wgpu::ErrorFilter::OutOfMemory);
        d.push_error_scope(wgpu::ErrorFilter::Validation);
        let buffer = d.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("Theta matrix"),
            contents: bytemuck::cast_slice(w),
            usage: Usage::STORAGE,
        });
        let entries: Vec<_> = [&self.x, &buffer, &self.y, &self.shape]
            .iter()
            .enumerate()
            .map(|(i, b)| wgpu::BindGroupEntry {
                binding: i as u32,
                resource: b.as_entire_binding(),
            })
            .collect();
        let group = d.create_bind_group(&wgpu::BindGroupDescriptor {
            label: None,
            layout: &self.pipeline.get_bind_group_layout(0),
            entries: &entries,
        });
        let err = pollster::block_on(d.pop_error_scope());
        let oom = pollster::block_on(d.pop_error_scope());
        if let Some(e) = err.or(oom) {
            return Err(e.into());
        }
        self.weights.push((k, n, group));
        Ok(self.weights.len() - 1)
    }
    fn matvec(&mut self, slot: usize, x: &[f32]) -> Result<Vec<f32>> {
        let (k, n, group) = self.weights.get(slot).context("bad Vulkan handle")?;
        anyhow::ensure!(
            x.len() == *k && x.iter().all(|v| v.is_finite()),
            "invalid input"
        );
        self.dispatch(x, group, [*n as u32, *n as u32, *k as u32, 0])
    }
    fn name(&self) -> &str {
        &self.name
    }
    fn multiply(&mut self, p: Projection<'_>) -> Result<Vec<f32>> {
        let (m, n, k) = p.shape();
        let (x, w) = p.inputs();
        self.compute(x, w, [(m * n) as u32, n as u32, k as u32, 0])
    }
    fn kernel(&mut self, op: infer_backend::Kernel<'_>) -> Result<Option<Vec<f32>>> {
        let (x, w, args) = op.buffers();
        self.compute(x, w, args).map(Some)
    }
}
impl Vulkan {
    fn compute(&self, x: &[f32], w: &[f32], args: [u32; 4]) -> Result<Vec<f32>> {
        self.device.push_error_scope(wgpu::ErrorFilter::OutOfMemory);
        self.device.push_error_scope(wgpu::ErrorFilter::Validation);
        self.queue.write_buffer(&self.w, 0, bytemuck::cast_slice(w));
        let result = self.dispatch(x, &self.group, args);
        let validation = pollster::block_on(self.device.pop_error_scope());
        let memory = pollster::block_on(self.device.pop_error_scope());
        if let Some(e) = validation.or(memory) {
            return Err(e.into());
        }
        result
    }
}
impl Vulkan {
    fn dispatch(&self, x: &[f32], group: &wgpu::BindGroup, args: [u32; 4]) -> Result<Vec<f32>> {
        let size = u64::from(args[0]) * 4;
        let d = &self.device;
        self.queue.write_buffer(&self.x, 0, bytemuck::cast_slice(x));

        self.queue
            .write_buffer(&self.shape, 0, bytemuck::cast_slice(&args));
        let mut encoder = d.create_command_encoder(&Default::default());
        {
            let mut pass = encoder.begin_compute_pass(&Default::default());
            pass.set_pipeline(&self.pipeline);
            pass.set_bind_group(0, group, &[]);
            pass.dispatch_workgroups(infer_backend::threads(args[0], args[3]).div_ceil(64), 1, 1);
        }
        encoder.copy_buffer_to_buffer(&self.y, 0, &self.read, 0, size);
        self.queue.submit([encoder.finish()]);
        let slice = self.read.slice(..size);
        let (tx, rx) = std::sync::mpsc::channel();
        slice.map_async(wgpu::MapMode::Read, move |r| {
            let _ = tx.send(r);
        });
        d.poll(wgpu::Maintain::Wait);
        rx.recv()??;
        let result = bytemuck::cast_slice(&slice.get_mapped_range()).to_vec();
        self.read.unmap();
        Ok(result)
    }
}
