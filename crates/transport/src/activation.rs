//! Activation frames use the same authenticated step, shape and chunk index
//! as FP32. A block can always fall back to the original FP32 wire format.
use anyhow::{Result, bail, ensure};
use half::{bf16, f16};
use std::sync::atomic::{AtomicU64, Ordering};

pub const F32: u8 = 2;
const F16: u8 = 5;
const BF16: u8 = 6;
const I8: u8 = 7;
const I4: u8 = 8;

#[derive(Default, Clone, Copy, PartialEq)]
pub enum Mode {
    #[default]
    Full,
    Half,
    Bfloat,
    Int8,
    Int4,
    Auto,
}

impl Mode {
    pub fn parse(s: &str) -> Result<Self> {
        Ok(match s {
            "fp32" => Self::Full,
            "fp16" => Self::Half,
            "bf16" => Self::Bfloat,
            "int8" => Self::Int8,
            "int4" | "q4" => Self::Int4,
            "auto" => Self::Auto,
            _ => bail!("unknown activation format"),
        })
    }
    pub fn size(self, tag: u8, n: usize) -> Result<usize> {
        let bytes = match tag {
            F32 => n * 4,
            F16 if matches!(self, Self::Half | Self::Auto) => n * 2,
            BF16 if matches!(self, Self::Bfloat | Self::Auto) => n * 2,
            I8 if matches!(self, Self::Int8 | Self::Auto) && n >= 2 => n + 4,
            I4 if self == Self::Int4 && n >= 2 => n.div_ceil(2) + 4,
            _ => bail!("unnegotiated activation format"),
        };
        Ok(bytes)
    }
    #[cfg(test)]
    pub fn encode(self, x: &[f32]) -> Option<(u8, Vec<u8>)> {
        let mut buf = Vec::new();
        self.encode_into(x.iter().copied(), &mut buf)
            .map(|tag| (tag, buf))
    }
    pub(super) fn encode_into(
        self,
        x: impl ExactSizeIterator<Item = f32> + Clone,
        buf: &mut Vec<u8>,
    ) -> Option<u8> {
        if self == Self::Full {
            return None;
        }
        // Automatic policy chooses the smallest passing representation.
        // Limit squared L2 distortion to (0.5%)² of block energy.
        let energy = x.clone().map(|v| f64::from(v).powi(2)).sum::<f64>();
        buf.clear();
        buf.reserve(x.len() * 2 + 4);
        for tag in [I4, I8, F16, BF16] {
            let Ok(size) = self.size(tag, x.len()) else {
                continue;
            };
            if self == Self::Auto && size >= 2 * x.len() && tag == I8 {
                continue;
            }
            buf.clear();
            let mut error = 0.;
            let scale = if matches!(tag, I4 | I8) {
                let peak = x.clone().fold(0f32, |m, v| m.max(v.abs()));
                let divisor = if tag == I4 { 7. } else { 127. };
                let scale = if peak == 0. { 1. } else { peak / divisor };
                if !scale.is_normal() || !(scale * divisor).is_finite() {
                    continue;
                }
                buf.extend(scale.to_le_bytes());
                scale
            } else {
                1.
            };
            for (index, v) in x.clone().enumerate() {
                let restored = match tag {
                    I4 => {
                        let q = (v / scale).round_ties_even().clamp(-7., 7.) as i8;
                        let half = (q as u8) & 15;
                        if index % 2 == 0 {
                            buf.push(half);
                        } else {
                            *buf.last_mut().unwrap() |= half << 4;
                        }
                        q as f32 * scale
                    }
                    I8 => {
                        let q = (v / scale).round_ties_even().clamp(-127., 127.) as i8;
                        buf.push(q as u8);
                        q as f32 * scale
                    }
                    F16 => {
                        let q = f16::from_f32(v);
                        buf.extend(q.to_le_bytes());
                        q.to_f32()
                    }
                    _ => {
                        let q = bf16::from_f32(v);
                        buf.extend(q.to_le_bytes());
                        q.to_f32()
                    }
                };
                error += (f64::from(restored) - f64::from(v)).powi(2);
            }
            if error.is_finite() && (self != Self::Auto || error <= energy * 0.005f64.powi(2)) {
                return Some(tag);
            }
        }
        None
    }
}

fn wire_size(tag: u8, n: usize) -> Result<usize> {
    (if tag == I4 { Mode::Int4 } else { Mode::Auto }).size(tag, n)
}

fn nibble(byte: u8, index: usize) -> Result<f32> {
    let q = ((byte >> (4 * (index % 2))) & 15) as i8;
    ensure!(q != 8, "invalid signed INT4 activation");
    Ok(((q << 4) >> 4) as f32)
}

fn int4_scale(wire: &[u8], n: usize) -> Result<f32> {
    let scale = f32::from_le_bytes(wire[..4].try_into()?);
    ensure!(
        scale.is_normal() && scale > 0. && (7. * scale).is_finite(),
        "invalid INT4 scale"
    );
    ensure!(
        n % 2 == 0 || wire[4 + n / 2] & 0xf0 == 0,
        "invalid INT4 padding"
    );
    Ok(scale)
}

// Check the encoded representation without expanding it into a host FP32 row.
// The caller already checked the negotiated tag and payload length.
pub(super) fn validate_wire(tag: u8, bytes: &[u8]) -> Result<()> {
    let valid = match tag {
        F32 => bytes
            .chunks_exact(4)
            .all(|b| f32::from_le_bytes(b.try_into().unwrap()).is_finite()),
        F16 | BF16 => {
            let mask = if tag == F16 { 0x7c00 } else { 0x7f80 };
            bytes
                .chunks_exact(2)
                .all(|b| u16::from_le_bytes(b.try_into().unwrap()) & mask != mask)
        }
        I4 => {
            let scale = f32::from_le_bytes(bytes[..4].try_into()?);
            scale.is_normal()
                && scale > 0.
                && (7. * scale).is_finite()
                && bytes[4..].iter().all(|&v| v & 15 != 8 && v >> 4 != 8)
        }
        I8 => {
            let scale = f32::from_le_bytes(bytes[..4].try_into()?);
            scale.is_normal()
                && scale > 0.
                && (127. * scale).is_finite()
                && !bytes[4..].contains(&128)
        }
        _ => false,
    };
    ensure!(valid, "invalid encoded activation");
    Ok(())
}

/// Expand the received prefix backwards into its final aligned f32 storage.
/// INT8's four-byte scale shifts samples 0 and 1 into the same output word.
pub(super) fn expand(tag: u8, dst: &mut [f32]) -> Result<()> {
    let bytes = wire_size(tag, dst.len())?;
    ensure!(
        bytes <= std::mem::size_of_val(dst),
        "invalid compact extent"
    );
    match tag {
        I4 => {
            let wire = bytemuck::cast_slice::<_, u8>(dst);
            let scale = int4_scale(wire, dst.len())?;
            let first = wire[4];
            for i in (0..dst.len()).rev() {
                let byte = if i < 2 {
                    first
                } else {
                    bytemuck::cast_slice::<_, u8>(dst)[4 + i / 2]
                };
                dst[i] = nibble(byte, i)? * scale;
            }
        }
        I8 => {
            let wire: &[u8] = bytemuck::cast_slice(dst);
            let scale = f32::from_le_bytes(wire[..4].try_into()?);
            ensure!(scale.is_normal() && scale > 0., "invalid INT8 scale");
            let first = wire[4];
            for i in (0..dst.len()).rev() {
                let q = if i == 0 {
                    first
                } else {
                    bytemuck::cast_slice::<_, u8>(dst)[4 + i]
                };
                ensure!(q != 128, "invalid signed activation");
                dst[i] = (q as i8) as f32 * scale;
            }
        }
        F16 | BF16 => {
            for i in (0..dst.len()).rev() {
                let wire: &[u8] = bytemuck::cast_slice(dst);
                let bits = u16::from_le_bytes(wire[i * 2..i * 2 + 2].try_into()?);
                dst[i] = if tag == F16 {
                    f16::from_bits(bits).to_f32()
                } else {
                    bf16::from_bits(bits).to_f32()
                };
            }
        }
        _ => bail!("expected a compact activation"),
    }
    ensure!(dst.iter().all(|v| v.is_finite()), "nonfinite activation");
    Ok(())
}

pub fn decode(tag: u8, data: &[u8], dst: &mut [f32]) -> Result<()> {
    ensure!(
        data.len() == wire_size(tag, dst.len())?,
        "bad activation length"
    );
    match tag {
        I4 => {
            let scale = int4_scale(data, dst.len())?;
            for (i, out) in dst.iter_mut().enumerate() {
                *out = nibble(data[4 + i / 2], i)? * scale;
            }
        }
        I8 => {
            let scale = f32::from_le_bytes(data[..4].try_into()?);
            ensure!(scale.is_normal() && scale > 0., "invalid INT8 scale");
            for (out, &b) in dst.iter_mut().zip(&data[4..]) {
                ensure!(b != 128, "invalid signed activation");
                *out = (b as i8) as f32 * scale;
            }
        }
        F16 | BF16 => {
            for (out, bytes) in dst.iter_mut().zip(data.chunks_exact(2)) {
                let bits = u16::from_le_bytes(bytes.try_into()?);
                *out = if tag == F16 {
                    f16::from_bits(bits).to_f32()
                } else {
                    bf16::from_bits(bits).to_f32()
                };
            }
        }
        _ => bail!("expected a compact activation"),
    }
    ensure!(dst.iter().all(|v| v.is_finite()), "nonfinite activation");
    Ok(())
}

#[derive(Default)]
pub struct Stats([AtomicU64; 7]);
impl Stats {
    pub fn record(&self, tag: u8, n: usize, bytes: usize) {
        let index = match tag {
            F16 => 1,
            BF16 => 2,
            I8 => 3,
            I4 => 6,
            _ => 0,
        };
        self.0[index].fetch_add(1, Ordering::Relaxed);
        self.0[4].fetch_add(bytes as u64, Ordering::Relaxed);
        self.0[5].fetch_add((4 * n) as u64, Ordering::Relaxed);
    }
    pub fn snapshot(&self) -> [u64; 7] {
        std::array::from_fn(|i| self.0[i].load(Ordering::Relaxed))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn compact_prefix_expands_in_place_even_at_scale_overlap() {
        for n in [2, 3, 4, 127, 512, 2049] {
            let input: Vec<_> = (0..n).map(|i| (i as f32 - 1.5) / 4.).collect();
            for mode in [Mode::Int4, Mode::Int8, Mode::Half, Mode::Bfloat] {
                let (tag, bytes) = mode.encode(&input).unwrap();
                let mut expected = vec![0.; n];
                decode(tag, &bytes, &mut expected).unwrap();
                let mut actual = vec![0.; n];
                bytemuck::cast_slice_mut(&mut actual)[..bytes.len()].copy_from_slice(&bytes);
                expand(tag, &mut actual).unwrap();
                assert_eq!(expected, actual);
            }
        }
        let mut bad = [1f32, 0.];
        bytemuck::cast_slice_mut::<_, u8>(&mut bad)[4] = 128;
        assert!(expand(I8, &mut bad).is_err());
    }

    #[test]
    fn int4_is_packed_and_rejects_noncanonical_blocks() {
        let input = [-7., -3., 0., 3., 7.];
        let (tag, encoded) = Mode::Int4.encode(&input).unwrap();
        assert_eq!(tag, I4);
        assert_eq!(encoded.len(), 4 + input.len().div_ceil(2));
        assert_eq!(&encoded[4..], &[0xd9, 0x30, 0x07]);
        let mut decoded = [0.; 5];
        decode(I4, &encoded, &mut decoded).unwrap();
        assert_eq!(decoded, input);
        let mut bad = encoded.clone();
        bad[4] = 0x08;
        assert!(decode(I4, &bad, &mut decoded).is_err());
        let mut bad = encoded;
        bad[6] |= 0x10;
        assert!(decode(I4, &bad, &mut decoded).is_err());
        assert!(Mode::Int8.size(I4, 5).is_err());
    }

    #[test]
    fn auto_respects_distortion_and_falls_back_on_range_errors() {
        for (x, expected) in [
            (vec![1.; 64], I8),
            (vec![1., 0.001], F16),
            (vec![1e20; 2], BF16),
        ] {
            let (tag, bytes) = Mode::Auto.encode(&x).unwrap();
            assert_eq!(tag, expected);
            let mut out = vec![0.; x.len()];
            decode(tag, &bytes, &mut out).unwrap();
            assert!(
                out.iter()
                    .zip(x)
                    .all(|(a, b)| (a - b).abs() <= b.abs() * 0.005)
            );
        }
        assert!(Mode::Auto.encode(&[f32::MAX; 2]).is_none());
        assert!(Mode::Full.size(I8, 64).is_err());
        assert!(Mode::Half.size(BF16, 64).is_err());
        assert!(decode(I8, &[0; 6], &mut [0.; 2]).is_err());
        assert!(decode(F16, &[0; 3], &mut [0.; 2]).is_err());
        assert!(decode(BF16, &[255; 4], &mut [0.; 2]).is_err());
    }
}
