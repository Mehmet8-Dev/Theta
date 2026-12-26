//! Activation frames use the same authenticated step, shape and chunk index
//! as FP32. A block can always fall back to the original FP32 wire format.
use anyhow::{Result, bail, ensure};
use half::{bf16, f16};
use std::sync::atomic::{AtomicU64, Ordering};

pub const F32: u8 = 2;
const F16: u8 = 5;
const BF16: u8 = 6;
const I8: u8 = 7;

#[derive(Default, Clone, Copy, PartialEq)]
pub enum Mode {
    #[default]
    Full,
    Half,
    Bfloat,
    Int8,
    Auto,
}

impl Mode {
    pub fn parse(s: &str) -> Result<Self> {
        Ok(match s {
            "fp32" => Self::Full,
            "fp16" => Self::Half,
            "bf16" => Self::Bfloat,
            "int8" => Self::Int8,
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
            _ => bail!("unnegotiated activation format"),
        };
        Ok(bytes)
    }
    pub fn encode(self, x: &[f32]) -> Option<(u8, Vec<u8>)> {
        if self == Self::Full {
            return None;
        }
        // Automatic policy chooses the smallest passing representation.
        // Limit squared L2 distortion to (0.5%)² of block energy.
        let energy = x.iter().map(|&v| f64::from(v).powi(2)).sum::<f64>();
        let mut buf = Vec::with_capacity(x.len() * 2);
        for tag in [I8, F16, BF16] {
            let Ok(size) = self.size(tag, x.len()) else {
                continue;
            };
            if self == Self::Auto && size >= 2 * x.len() && tag == I8 {
                continue;
            }
            buf.clear();
            let mut error = 0.;
            let scale = if tag == I8 {
                let peak = x.iter().fold(0f32, |m, v| m.max(v.abs()));
                let scale = if peak == 0. { 1. } else { peak / 127. };
                if !scale.is_normal() {
                    continue;
                }
                buf.extend(scale.to_le_bytes());
                scale
            } else {
                1.
            };
            for &v in x {
                let restored = match tag {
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
                return Some((tag, buf));
            }
        }
        None
    }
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

pub fn decode(tag: u8, data: &[u8], dst: &mut [f32]) -> Result<()> {
    ensure!(
        data.len() == Mode::Auto.size(tag, dst.len())?,
        "bad activation length"
    );
    match tag {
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
pub struct Stats([AtomicU64; 6]);
impl Stats {
    pub fn record(&self, tag: u8, n: usize, bytes: usize) {
        let index = match tag {
            F16 => 1,
            BF16 => 2,
            I8 => 3,
            _ => 0,
        };
        self.0[index].fetch_add(1, Ordering::Relaxed);
        self.0[4].fetch_add(bytes as u64, Ordering::Relaxed);
        self.0[5].fetch_add((4 * n) as u64, Ordering::Relaxed);
    }
    pub fn snapshot(&self) -> [u64; 6] {
        std::array::from_fn(|i| self.0[i].load(Ordering::Relaxed))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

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
