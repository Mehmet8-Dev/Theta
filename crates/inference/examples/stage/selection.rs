//! One FP32 score and one global row per shard. The coordinator checks
//! the optional controller decision before any token can be acknowledged.
use super::*;
pub type Candidate = (u32, f32);

fn winner(a: Candidate, b: Candidate, vocab: u32, cut: u32) -> Result<u32> {
    ensure!(
        a.0 < cut && (cut..vocab).contains(&b.0) && a.1.is_finite() && b.1.is_finite(),
        "invalid vocabulary candidate"
    );
    Ok(if b.1 > a.1 { b.0 } else { a.0 })
}

// The output-only peer has no KV state. Each side computes the same
// winner independently. Its reply echoes the exact proposal as an ACK.
pub async fn agree_head(
    link: &MatrixLink,
    key: [u32; 3],
    vocab: u32,
    cut: u32,
    local: Candidate,
) -> Result<u32> {
    let plan = link.transfer_plan();
    let mut proposal = plan.plan_hash.to_vec();
    for value in key {
        proposal.extend(value.to_be_bytes());
    }
    if plan.rank == 0 {
        proposal.extend(local.0.to_be_bytes());
        proposal.extend(local.1.to_be_bytes());
        let proposal = infer_backend::Bytes::from(proposal);
        link.send_control_owned(1, 16, proposal.clone()).await?;
        let reply = link.control_bytes(1, 17).await?;
        let data = reply
            .strip_prefix(proposal.as_ref())
            .context("stale head ACK")?;
        ensure!(data.len() == 12, "invalid head ACK");
        let expected = winner(local, decode_candidate(&data[..8])?, vocab, cut)?;
        ensure!(expected.to_be_bytes() == data[8..], "divergent head ACK");
        Ok(expected)
    } else {
        let mut reply = link.control(0, 16).await?;
        let data = reply
            .strip_prefix(proposal.as_slice())
            .context("stale head proposal")?;
        let id = winner(decode_candidate(data)?, local, vocab, cut)?;
        reply.extend(local.0.to_be_bytes());
        reply.extend(local.1.to_be_bytes());
        reply.extend(id.to_be_bytes());
        link.send_control_owned(0, 17, reply.into()).await?;
        Ok(id)
    }
}

fn decode_candidate(pair: &[u8]) -> Result<Candidate> {
    ensure!(pair.len() == 8, "bad candidate length");
    Ok((
        u32::from_be_bytes(pair[..4].try_into()?),
        f32::from_be_bytes(pair[4..].try_into()?),
    ))
}

pub async fn choose(
    link: &MatrixLink,
    source: &mut impl BufRead,
    mode: &str,
    key: [u32; 3],
    vocab: u32,
    local: Candidate,
) -> Result<Option<u32>> {
    let cut = vocab / 2;
    let p = link.transfer_plan();
    let mut header = p.plan_hash.to_vec();
    for value in key {
        header.extend(value.to_be_bytes());
    }
    if p.rank != 0 {
        header.extend(local.0.to_be_bytes());
        header.extend(local.1.to_bits().to_be_bytes());
        link.send_control_owned(0, 13, header.into()).await?;
        return Ok(None);
    }
    let bytes = link.control_bytes(1, 13).await?;
    let pair = bytes
        .strip_prefix(header.as_slice())
        .context("stale vocabulary candidate")?;
    let other = decode_candidate(pair)?;
    let expected = winner(local, other, vocab, cut)?;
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
        assert_eq!(winner((1, -1.), (3, -1.), 5, 2).unwrap(), 1);
        assert_eq!(winner((1, -1.), (4, 0.), 5, 2).unwrap(), 4);
        assert!(winner((2, 1.), (3, 1.), 5, 2).is_err());
        assert!(winner((1, 1.), (2, f32::NAN), 5, 2).is_err());
    }
}
