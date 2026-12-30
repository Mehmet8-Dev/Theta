//! Theta block codecs. All byte order and block sizes refer to the GGUF wire format.
//! Matrix rows are independent. Decode only a block at a time in CPU matvec.
use infer_tensor::Error;

pub fn layout(t: u32) -> Result<(usize, usize), Error> {
    Ok(match t {
        0 => (1, 4),
        1 | 30 => (1, 2),
        2 => (32, 18),
        3 => (32, 20),
        6 => (32, 22),
        7 => (32, 24),
        8 => (32, 34),
        12 => (256, 144),
        13 => (256, 176),
        14 => (256, 210),
        _ => return Err(Error::Shape),
    })
}
pub fn stride(t: u32, k: usize) -> Result<usize, Error> {
    let (block, size) = layout(t)?;
    if k == 0 || k % block != 0 {
        return Err(Error::Shape);
    }
    (k / block).checked_mul(size).ok_or(Error::Overflow)
}
fn half(b: &[u8]) -> f32 {
    let u = u16::from_le_bytes([b[0], b[1]]) as u32;
    let sign = (u & 32768) << 16;
    let frac = u & 1023;
    match (u >> 10) & 31 {
        0 => f32::from_bits(sign | ((frac as f32 * (1.0 / 16777216.)).to_bits())),
        31 => f32::from_bits(sign | 0x7f800000 | (frac << 13)),
        e => f32::from_bits(sign | ((e + 112) << 23) | (frac << 13)),
    }
}
// Round nonnegative block scales to the nearest representable binary16.
fn scale(v: f32, dst: &mut [u8]) -> f32 {
    let v = v.clamp(0., 65504.);
    let bits = if v < 1. / 16384. {
        (v * 16777216.).round_ties_even() as u16
    } else {
        let b = v.to_bits() - 0x38000000;
        ((b + 4095 + ((b >> 13) & 1)) >> 13) as u16
    };
    dst[..2].copy_from_slice(&bits.to_le_bytes());
    half(dst)
}
fn decode(t: u32, b: &[u8], y: &mut [f32]) {
    match t {
        8 => {
            let d = half(b);
            for (v, q) in y.iter_mut().zip(&b[2..]) {
                *v = d * (*q as i8 as f32);
            }
        }
        2 | 3 | 6 | 7 => {
            let d = half(b);
            let five = t >= 6;
            let m = if t % 2 == 1 {
                half(&b[2..])
            } else if five {
                -16. * d
            } else {
                -8. * d
            };
            let tail = b.len() - 16;
            for (i, v) in y.iter_mut().enumerate() {
                let mut q = (b[tail + i % 16] >> (4 * (i / 16))) & 15;
                if five {
                    q |= ((b[tail - 4 + i / 8] >> (i % 8)) & 1) << 4;
                }
                *v = d * q as f32 + m;
            }
        }
        12 | 13 => {
            let d = half(b);
            let m = half(&b[2..]);
            let s = &b[4..16];
            for (g, row) in y.chunks_exact_mut(32).enumerate() {
                let (a, z) = if g < 4 {
                    (s[g] & 63, s[g + 4] & 63)
                } else {
                    (
                        (s[4 + g] & 15) | ((s[g - 4] >> 6) << 4),
                        (s[4 + g] >> 4) | ((s[g] >> 6) << 4),
                    )
                };
                let base = b.len() - 128 + 32 * (g / 2);
                for (i, v) in row.iter_mut().enumerate() {
                    let mut q = (b[base + i] >> (4 * (g % 2))) & 15;
                    if t == 13 {
                        q |= ((b[16 + i] >> g) & 1) << 4;
                    }
                    *v = (d * a as f32) * q as f32 - m * z as f32;
                }
            }
        }
        14 => {
            let d = half(&b[208..]);
            for (i, v) in y.iter_mut().enumerate() {
                let low = b[(i / 128) * 64 + i % 64] >> (4 * ((i / 64) % 2));
                let high = b[128 + (i / 128) * 32 + i % 32] >> (2 * ((i / 32) % 4));
                let q = ((low & 15) | ((high & 3) << 4)) as i32 - 32;
                *v = d * (b[192 + i / 16] as i8 as f32) * q as f32;
            }
        }
        _ => unreachable!(),
    }
}
pub fn unpack(t: u32, bytes: &[u8], out: &mut [f32]) -> Result<(), Error> {
    if stride(t, out.len())? != bytes.len() {
        return Err(Error::Length);
    }
    match t {
        0 => {
            for (v, b) in out.iter_mut().zip(bytes.chunks_exact(4)) {
                *v = f32::from_le_bytes(b.try_into().unwrap())
            }
        }
        1 => {
            for (v, b) in out.iter_mut().zip(bytes.chunks_exact(2)) {
                *v = half(b)
            }
        }
        30 => {
            for (v, b) in out.iter_mut().zip(bytes.chunks_exact(2)) {
                *v = f32::from_le_bytes([0, 0, b[0], b[1]])
            }
        }
        _ => {
            let (n, size) = layout(t)?;
            for (row, b) in out.chunks_exact_mut(n).zip(bytes.chunks_exact(size)) {
                decode(t, b, row)
            }
        }
    }
    if !out.iter().all(|v| v.is_finite()) {
        return Err(Error::NonFinite);
    }
    Ok(())
}
fn peak(x: &[f32]) -> f32 {
    x.iter().fold(0f32, |p, v| p.max(v.abs()))
}
fn unit(x: f32, d: f32, limit: u8) -> u8 {
    if d == 0. {
        0
    } else {
        (x / d).round().clamp(0., limit as f32) as u8
    }
}
fn signed(x: f32, d: f32, lo: i32, hi: i32) -> i32 {
    if d == 0. {
        0
    } else {
        ((x / d).round() as i32).clamp(lo, hi)
    }
}
pub fn pack(t: u32, x: &[f32]) -> Result<Vec<u8>, Error> {
    if !matches!(t, 8 | 12 | 14) {
        return Err(Error::Shape);
    }
    if !x.iter().all(|v| v.is_finite() && v.abs() <= 65504.) {
        return Err(Error::NonFinite);
    }
    let (block, size) = layout(t)?;
    let mut data = vec![0; stride(t, x.len())?];
    for (src, b) in x.chunks_exact(block).zip(data.chunks_exact_mut(size)) {
        match t {
            8 => {
                let d = scale(peak(src) / 127., b);
                for (q, &v) in b[2..].iter_mut().zip(src) {
                    *q = signed(v, d, -127, 127) as u8;
                }
            }
            12 => {
                let mut spans = [0.; 8];
                let mut zeros = [0.; 8];
                for (j, r) in src.chunks_exact(32).enumerate() {
                    zeros[j] = -r.iter().copied().fold(0., f32::min);
                    spans[j] = (r.iter().copied().fold(0., f32::max) + zeros[j]) / 15.;
                }
                let d = scale(peak(&spans) / 63., b);
                let m = scale(peak(&zeros) / 63., &mut b[2..]);
                for (g, r) in src.chunks_exact(32).enumerate() {
                    let a = unit(spans[g], d, 63);
                    let z = unit(zeros[g], m, 63);
                    if g < 4 {
                        b[4 + g] = a;
                        b[8 + g] = z;
                    } else {
                        b[g] |= (a >> 4) << 6;
                        b[4 + g] |= (z >> 4) << 6;
                        b[8 + g] = (a & 15) | (z << 4);
                    }
                    for (i, &v) in r.iter().enumerate() {
                        let q = unit(v + m * z as f32, d * a as f32, 15);
                        b[16 + 32 * (g / 2) + i] |= q << (4 * (g % 2));
                    }
                }
            }
            14 => {
                let d = scale(peak(src) / (31. * 127.), &mut b[208..]);
                for (g, r) in src.chunks_exact(16).enumerate() {
                    let a = unit(peak(r) / 31., d, 127);
                    b[192 + g] = a;
                    for (j, &v) in r.iter().enumerate() {
                        let i = 16 * g + j;
                        let q = (signed(v, d * a as f32, -32, 31) + 32) as u8;
                        b[(i / 128) * 64 + i % 64] |= (q & 15) << (4 * ((i / 64) % 2));
                        b[128 + (i / 128) * 32 + i % 32] |= (q >> 4) << (2 * ((i / 32) % 4));
                    }
                }
            }
            _ => unreachable!(),
        }
    }
    Ok(data)
}
pub struct Rows<'a> {
    kind: u32,
    block: usize,
    size: usize,
    width: usize,
    stride: usize,
    bytes: &'a [u8],
}

impl<'a> Rows<'a> {
    pub fn new(kind: u32, bytes: &'a [u8], width: usize) -> Result<Self, Error> {
        let stride = stride(kind, width)?;
        if bytes.is_empty() || bytes.len() % stride != 0 {
            return Err(Error::Length);
        }
        let (block, size) = layout(kind)?;
        Ok(Self {
            kind,
            block,
            size,
            width,
            stride,
            bytes,
        })
    }

    pub fn dots<'b>(
        &'b self,
        x: &'b [f32],
    ) -> Result<impl ExactSizeIterator<Item = Result<f32, Error>> + 'b, Error> {
        if x.len() != self.width {
            return Err(Error::Length);
        }
        Ok(self
            .bytes
            .chunks_exact(self.stride)
            .map(move |row| self.dot(row, x)))
    }

    fn dot(&self, row: &[u8], x: &[f32]) -> Result<f32, Error> {
        let mut buf = [0.; 256];
        let mut sum = 0.;
        if self.kind == 8 {
            for (b, r) in row.chunks_exact(34).zip(x.chunks_exact(32)) {
                let mut lanes = [0.; 8];
                for i in 0..32 {
                    lanes[i % 8] += r[i] * (b[2 + i] as i8 as f32);
                }
                sum += half(b) * lanes.iter().sum::<f32>();
            }
        } else if self.block > 1 {
            for (b, r) in row.chunks_exact(self.size).zip(x.chunks_exact(self.block)) {
                decode(self.kind, b, &mut buf[..self.block]);
                sum += super::dot(r, &buf[..self.block]);
            }
        } else {
            for (b, r) in row.chunks(self.size * 256).zip(x.chunks(256)) {
                unpack(self.kind, b, &mut buf[..r.len()])?;
                sum += super::dot(r, &buf[..r.len()]);
            }
        }
        if !sum.is_finite() {
            return Err(Error::NonFinite);
        }
        Ok(sum)
    }
}

pub fn matvec(t: u32, bytes: &[u8], x: &[f32]) -> Result<Vec<f32>, Error> {
    Rows::new(t, bytes, x.len())?.dots(x)?.collect()
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn codecs_preserve_block_order_and_signed_values() {
        let src: Vec<_> = (0..512)
            .map(|i| (i as f32 * 1.7).sin() * ((i / 32 + 1) as f32))
            .collect();
        for (t, limit) in [(8, 0.07), (12, 1.2), (14, 0.28)] {
            let raw = pack(t, &src).unwrap();
            let mut decoded = vec![0.; 512];
            unpack(t, &raw, &mut decoded).unwrap();
            assert!(decoded.iter().zip(&src).all(|(x, y)| (x - y).abs() < limit));
            let y = matvec(t, &raw, &[1.; 256]).unwrap();
            for (i, r) in decoded.chunks_exact(256).enumerate() {
                assert!((y[i] - r.iter().sum::<f32>()).abs() < 0.001);
            }
            assert!(unpack(t, &raw[1..], &mut decoded).is_err());
        }
        assert!(pack(12, &[1.; 32]).is_err());
        assert!(pack(8, &[f32::NAN; 32]).is_err());
        assert_eq!(half(&[1, 0]), 2f32.powi(-24));
        assert_eq!(half(&[0, 188]), -1.);
    }
    #[test]
    fn fixed_external_layout() {
        let mut b = [0; 144];
        b[1] = 60;
        b[3] = 60;
        b[4] = 2;
        b[8] = 1;
        b[16] = 0x73;
        b[5] = 1;
        b[12] = 0x32;
        b[80] = 5;
        let mut y = [0.; 256];
        unpack(12, &b, &mut y).unwrap();
        assert_eq!((y[0], y[1], y[32], y[128]), (5., -1., 7., 7.));
    }
}
