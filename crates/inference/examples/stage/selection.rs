//! One FP32 score and one global row per shard. The coordinator checks
//! the optional controller decision before any token can be acknowledged.
use super::*;
pub type Candidate = (u32, f32);

fn winner(a: Candidate, b: Candidate, vocab: u32) -> Result<u32> {
    ensure!(
        a.0 < vocab / 2 && (vocab / 2..vocab).contains(&b.0) && a.1.is_finite() && b.1.is_finite(),
        "invalid vocabulary candidate"
    );
    Ok(if b.1 > a.1 { b.0 } else { a.0 })
}

pub async fn choose(
    link: &MatrixLink,
    source: &mut impl BufRead,
    mode: &str,
    key: [u32; 3],
    vocab: u32,
    local: Candidate,
) -> Result<Option<u32>> {
    let p = link.transfer_plan();
    let mut header = p.plan_hash.to_vec();
    for value in key {
        header.extend(value.to_be_bytes());
    }
    if p.rank != 0 {
        header.extend(local.0.to_be_bytes());
        header.extend(local.1.to_bits().to_be_bytes());
        link.send_control(0, 13, &header).await?;
        return Ok(None);
    }
    let bytes = link.control(1, 13).await?;
    let pair = bytes
        .strip_prefix(header.as_slice())
        .context("stale vocabulary candidate")?;
    ensure!(pair.len() == 8, "bad candidate length");
    let other = (
        u32::from_be_bytes(pair[..4].try_into()?),
        f32::from_be_bytes(pair[4..].try_into()?),
    );
    let expected = winner(local, other, vocab)?;
    if mode == "pc" {
        let scope = json!([hex::encode(p.plan_hash), p.epoch.get(), key]);
        println!("{}", json!({"candidates":[local,other],"scope":scope}));
        let mut buf = Vec::new();
        source.by_ref().take(512).read_until(b'\n', &mut buf)?;
        ensure!(buf.last() == Some(&b'\n'), "incomplete token decision");
        let decision: serde_json::Value = serde_json::from_slice(&buf)?;
        ensure!(
            decision["scope"] == scope && decision["winner"] == expected,
            "stale or divergent token decision"
        );
    }
    Ok(Some(expected))
}
#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn greedy_ties_and_invalid_shards() {
        assert_eq!(winner((1, -1.), (3, -1.), 5).unwrap(), 1);
        assert_eq!(winner((1, -1.), (4, 0.), 5).unwrap(), 4);
        assert!(winner((2, 1.), (3, 1.), 5).is_err());
        assert!(winner((1, 1.), (2, f32::NAN), 5).is_err());
    }
}
