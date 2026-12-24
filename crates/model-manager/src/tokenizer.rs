//! SentencePiece-style highest-score adjacent merges for the pinned vocabulary.
use super::*;

impl Model {
    /// Special tokens in user text are literal. Insert BOS exactly once.
    pub fn encode(&self, text: &str) -> Result<Vec<usize>> {
        ensure!(text.len() <= 4096, "prompt too large");
        let mut ids = vec![1];
        if text.is_empty() {
            return Ok(ids);
        }
        let vocab: BTreeMap<_, _> = self
            .tokens
            .iter()
            .enumerate()
            .skip(259)
            .map(|(id, t)| (t.as_str(), id))
            .collect();
        let normalized = format!("▁{}", text.replace(' ', "▁"));
        let mut pieces: Vec<_> = normalized
            .char_indices()
            .map(|(i, c)| i..i + c.len_utf8())
            .collect();
        // Only adjacent pairs touching the new piece can change after a merge.
        let mut pairs = std::collections::BinaryHeap::new();
        let mut prev: Vec<_> = (0..pieces.len()).map(|i| i.checked_sub(1)).collect();
        let mut next: Vec<_> = (1..=pieces.len()).collect();
        let candidate = |i: usize, j: usize, parts: &[std::ops::Range<usize>]| {
            let end = parts.get(j)?.end;
            let id = *vocab.get(&normalized[parts[i].start..end])?;
            // This profile uses integral, nonpositive scores.
            Some((self.scores[id] as i32, std::cmp::Reverse(i), j, end))
        };
        for i in 0..pieces.len() {
            if let Some(pair) = candidate(i, i + 1, &pieces) {
                pairs.push(pair);
            }
        }
        while let Some((_, std::cmp::Reverse(i), j, end)) = pairs.pop() {
            if pieces[i].is_empty() || next[i] != j || pieces[j].end != end {
                continue;
            }
            pieces[i].end = end;
            pieces[j] = 0..0;
            next[i] = next[j];
            if next[i] < pieces.len() {
                prev[next[i]] = Some(i);
            }
            if let Some(left) = prev[i].and_then(|a| candidate(a, i, &pieces)) {
                pairs.push(left);
            }
            if let Some(right) = candidate(i, next[i], &pieces) {
                pairs.push(right);
            }
        }
        for range in pieces.into_iter().filter(|r| !r.is_empty()) {
            let piece = &normalized[range];
            if let Some(id) = vocab.get(piece) {
                ids.push(*id);
            } else {
                ids.extend(piece.bytes().map(|b| 3 + b as usize));
            }
        }
        Ok(ids)
    }

    pub fn decode(&self, ids: &[usize]) -> Result<String> {
        let mut bytes = Vec::new();
        for &id in ids {
            match id {
                1 => continue,
                2 => break,
                3..=258 => bytes.push((id - 3) as u8),
                _ => bytes.extend_from_slice(
                    self.token(id)
                        .context("unknown token")?
                        .replace('▁', " ")
                        .as_bytes(),
                ),
            }
        }
        if ids.first() == Some(&1) && bytes.first() == Some(&b' ') {
            bytes.remove(0);
        }
        Ok(String::from_utf8_lossy(&bytes).into_owned())
    }
}
