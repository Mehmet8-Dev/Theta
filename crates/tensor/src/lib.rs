//! Validated row-major tensors. Strides count elements, budgets count bytes.
mod arena;
mod pool;
pub use arena::{Arena, TensorHandle, Writer};
pub use pool::{Pool, Usage};

const MAX_RANK: usize = 4;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum DType {
    F32,
}
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Device {
    Cpu,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Error {
    Shape,
    Stride,
    Overflow,
    Length,
    Budget,
    Allocation,
    Cancelled,
    Backend,
    NonFinite,
}
impl std::fmt::Display for Error {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "tensor error: {self:?}")
    }
}
impl std::error::Error for Error {}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Layout {
    shape: [usize; MAX_RANK],
    strides: [usize; MAX_RANK],
    rank: usize,
    elements: usize,
}
impl Layout {
    pub fn contiguous(shape: &[usize]) -> Result<Self, Error> {
        if !(1..=MAX_RANK).contains(&shape.len()) || shape.contains(&0) {
            return Err(Error::Shape);
        }
        let mut layout = Self {
            shape: [1; MAX_RANK],
            strides: [1; MAX_RANK],
            rank: shape.len(),
            elements: 1,
        };
        for (i, &dim) in shape.iter().enumerate().rev() {
            layout.shape[i] = dim;
            layout.strides[i] = layout.elements;
            layout.elements = layout.elements.checked_mul(dim).ok_or(Error::Overflow)?;
        }
        if layout.elements > isize::MAX as usize / size_of::<f32>() {
            return Err(Error::Overflow);
        }
        Ok(layout)
    }

    /// Check external metadata before treating a payload as contiguous.
    pub fn checked(shape: &[usize], strides: &[usize]) -> Result<Self, Error> {
        let layout = Self::contiguous(shape)?;
        if layout.strides() != strides {
            return Err(Error::Stride);
        }
        Ok(layout)
    }
    pub fn shape(&self) -> &[usize] {
        &self.shape[..self.rank]
    }
    pub fn strides(&self) -> &[usize] {
        &self.strides[..self.rank]
    }
    pub fn elements(&self) -> usize {
        self.elements
    }
    pub fn bytes(&self) -> usize {
        self.elements * size_of::<f32>()
    }
    pub fn dtype(&self) -> DType {
        DType::F32
    }
    pub fn matrix(&self) -> Result<(usize, usize), Error> {
        match self.shape() {
            &[m, n] => Ok((m, n)),
            _ => Err(Error::Shape),
        }
    }
}

/// Unique storage ownership. The backing memory returns to its pool on drop.
pub struct Tensor {
    layout: Layout,
    buffer: pool::Buffer,
}
impl Tensor {
    pub fn zeros(pool: &Pool, layout: Layout) -> Result<Self, Error> {
        Ok(Self {
            layout,
            buffer: pool.allocate(layout)?,
        })
    }
    pub fn from_slice(pool: &Pool, layout: Layout, values: &[f32]) -> Result<Self, Error> {
        if values.len() != layout.elements() {
            return Err(Error::Length);
        }
        let mut t = Self::zeros(pool, layout)?;
        t.data_mut().copy_from_slice(values);
        Ok(t)
    }
    pub fn layout(&self) -> &Layout {
        &self.layout
    }
    pub fn device(&self) -> Device {
        Device::Cpu
    }
    pub fn data(&self) -> &[f32] {
        &self.buffer.values
    }
    pub fn data_mut(&mut self) -> &mut [f32] {
        &mut self.buffer.values
    }
}
