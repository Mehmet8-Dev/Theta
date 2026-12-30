//! v1 network byte order. One unidirectional stream carries exactly one U8 tensor.
use super::tcp::{Connection, RecvStream};
use anyhow::{Result, ensure};
use infer_core::{MAX_PAYLOAD_BYTES, TransferPlan};

pub(super) fn header(p: &TransferPlan, rank: u32, seq: u64, response: bool) -> [u8; 68] {
    build_header(p, rank, seq, response)
}

pub(super) fn build_header<const N: usize>(
    p: &TransferPlan,
    rank: u32,
    seq: u64,
    response: bool,
) -> [u8; N] {
    const {
        assert!(N >= 68);
    }
    let mut h = [0; N];
    h[..8].copy_from_slice(b"INFR\x01\x01\x01\x01");
    h[5] += u8::from(response);
    h[8..24].copy_from_slice(p.run_id.as_bytes());
    h[24..32].copy_from_slice(&p.epoch.get().to_be_bytes());
    // step is zero for the synthetic network benchmark.
    h[40..48].copy_from_slice(&seq.to_be_bytes());
    let pos = if response { 48 } else { 52 };
    h[pos..pos + 4].copy_from_slice(&rank.to_be_bytes());
    h[56..64].copy_from_slice(&p.payload_bytes.to_be_bytes());
    h[64..68].copy_from_slice(&(p.payload_bytes as u32).to_be_bytes());
    h
}

fn validate(h: &[u8; 64], dims: &[u8], expected: &[u8; 68]) -> Result<usize> {
    ensure!(
        h[..7] == expected[..7] && h[8..] == expected[8..64],
        "unexpected frame or rank"
    );
    ensure!(
        (1..=8).contains(&h[7]) && dims.len() == h[7] as usize * 4,
        "bad ndim"
    );
    let len = u64::from_be_bytes(h[56..64].try_into()?);
    ensure!((1..=MAX_PAYLOAD_BYTES).contains(&len), "bad length");
    let mut count = 1u64;
    for dim in dims.chunks_exact(4) {
        count = count
            .checked_mul(u32::from_be_bytes(dim.try_into()?) as u64)
            .ok_or_else(|| anyhow::anyhow!("shape overflow"))?;
    }
    ensure!(count == len, "invalid shape");
    Ok(len as usize)
}

pub async fn send(
    conn: &Connection,
    p: &TransferPlan,
    rank: u32,
    seq: u64,
    response: bool,
    buf: &[u8],
) -> Result<()> {
    let mut stream = conn.open_uni().await?;
    stream
        .block(&header(p, rank, seq, response), buf, true)
        .await?;
    stream.finish().await?;
    Ok(())
}

pub async fn receive(
    mut stream: RecvStream,
    p: &TransferPlan,
    rank: u32,
    seq: u64,
    response: bool,
    buf: &mut Vec<u8>,
) -> Result<()> {
    let mut h = [0; 64];
    stream.read_exact(&mut h).await?;
    ensure!((1..=8).contains(&h[7]), "bad ndim");
    let mut dims = [0; 32];
    let dims = &mut dims[..4 * h[7] as usize];
    stream.read_exact(dims).await?;
    let len = validate(&h, dims, &header(p, rank, seq, response))?;
    buf.resize(len, 0);
    stream.read_exact(buf).await?;
    ensure!(stream.read_chunk(1, true).await?.is_none(), "trailing data");
    Ok(())
}

// A different deterministic byte pattern per run, peer and sequence.
pub fn pattern(p: &TransferPlan, rank: u32, seq: u64) -> [u8; 256] {
    let seed = p.plan_hash[0] ^ p.run_id.as_bytes()[0] ^ (rank as u8) ^ (seq as u8);
    std::array::from_fn(|i| (i as u8).wrapping_mul(197) ^ seed)
}
pub fn verify(data: &[u8], pattern: &[u8; 256]) -> Result<()> {
    ensure!(
        data.chunks(256).all(|part| part == &pattern[..part.len()]),
        "payload mismatch"
    );
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn bounded_shape_and_identity() {
        let mut expected = [0; 68];
        expected[7] = 1;
        expected[56..64].copy_from_slice(&8192u64.to_be_bytes());
        let mut h: [u8; 64] = expected[..64].try_into().unwrap();
        assert_eq!(
            validate(&h, &8192u32.to_be_bytes(), &expected).unwrap(),
            8192
        );
        for offset in [0, 4, 5, 6, 8, 24, 32, 40, 48, 52, 56] {
            h[offset] ^= 1;
            assert!(validate(&h, &8192u32.to_be_bytes(), &expected).is_err());
            h[offset] ^= 1;
        }
        h[7] = 3;
        assert!(validate(&h, &[255; 12], &expected).is_err());
        assert!(validate(&h, &[0; 12], &expected).is_err());
        h[7] = 9;
        assert!(validate(&h, &[0; 36], &expected).is_err());
        assert!(verify(&[1, 0], &[1; 256]).is_err());
    }
}

#[cfg(test)]
#[tokio::test]
async fn malformed_streams_never_pass() {
    for (size, seq, rank) in [(8191, 1, 1), (8193, 1, 1), (8192, 0, 1), (8192, 1, 2)] {
        let (nodes, _) = super::tests::cluster(2, 8192, 1);
        let (hub, leaf) = (&nodes[0], &nodes[1]);
        let (sender, recipient) = tokio::join!(
            async {
                hub.endpoint
                    .accept(&hub.plan, &hub.route, 1)
                    .await
                    .unwrap()
                    .remove(&1)
                    .unwrap()
            },
            leaf.endpoint
                .connect(leaf.route.hub, &leaf.plan, &leaf.route, 0)
        );
        let recipient = recipient.unwrap();

        let mut stream = sender.open_uni().await.unwrap();
        stream
            .write_all(&header(&hub.plan, rank, seq, false))
            .await
            .unwrap();
        stream.write_all(&vec![0; size]).await.unwrap();
        stream.finish().await.unwrap();
        let mut buf = vec![];
        let recv = recipient.accept_uni().await.unwrap();
        assert!(
            receive(recv, &leaf.plan, 1, 1, false, &mut buf)
                .await
                .is_err()
        );
        if seq == 0 || rank != 1 {
            assert!(buf.is_empty())
        }
    }
}
