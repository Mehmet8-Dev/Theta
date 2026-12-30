//! Optional differential test on a physical GPU. No model download required.
use anyhow::Result;
use infer_cpu::packed;

fn compare(actual: &[f32], reference: &[f32]) {
    assert_eq!(actual.len(), reference.len());
    let mut peak = 0_f32;
    for (i, (&v, &r)) in actual.iter().zip(reference).enumerate() {
        let delta = (v - r).abs();
        peak = peak.max(delta);
        assert!(delta < 2e-4 + 2e-4 * r.abs(), "row {i}: {v} vs {r}");
    }
    println!("{} rows, max_abs={peak:e}", actual.len());
}

#[test]
#[ignore = "set THETA_BACKEND to a physical CUDA, Vulkan or Metal device"]
fn packed_gpu_matches_cpu() -> Result<()> {
    let name = std::env::var("THETA_BACKEND")?;
    let (mut dev, _, _) = infer_device::Device::logged(&name)?.into_parts();
    assert!(!dev.name().starts_with("cpu"));
    let k = 256;
    let weights: Vec<_> = (0..k * k * 2)
        .map(|v| ((v * 37 + v / 29) % 203) as f32 / 1000. - 0.1)
        .collect();
    let x: Vec<_> = (0..k).map(|v| (v as f32 * 0.17).sin()).collect();
    for kind in [6, 8, 12, 14] {
        println!("{} kind {kind}", dev.name());
        let w = if kind == 6 {
            let mut raw = vec![0; packed::stride(6, weights.len())?];
            for (i, b) in raw.chunks_exact_mut(22).enumerate() {
                b[1] = 0x20;
                for (j, e) in b[2..].iter_mut().enumerate() {
                    *e = (i + 17 * j) as u8;
                }
            }
            raw
        } else {
            packed::pack(kind, &weights)?
        };
        let down = &w[..w.len() / 2];
        let slot = dev.pin_quant(down, k, kind, false)?;
        let direct = dev.matvec(slot, &x)?;
        compare(&direct, &packed::matvec(kind, down, &x)?);
        let gate = dev.pin_quant(&w, k, kind, true)?;
        let up = packed::matvec(kind, &w, &x)?;
        let hidden: Vec<_> = up
            .iter()
            .zip(&up[k..])
            .map(|(g, u)| g / (1. + (-g).exp()) * u)
            .collect();
        compare(&dev.matvec(gate, &x)?, &hidden);
        compare(
            &dev.gated_down(gate, slot, &x)?,
            &packed::matvec(kind, down, &hidden)?,
        );
        assert!(dev.gated_down(slot, gate, &x).is_err());
        assert!(dev.pin_quant(&w[1..], k, kind, false).is_err());
    }
    Ok(())
}
