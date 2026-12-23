//! Minimize the slowest rank's predicted completion time for a fixed group.
#[derive(Clone, Copy, Debug)]
pub struct Profile {
    pub compute_ns_per_k: u64,
    pub network_ns: u64,
    pub slice_bytes: u64,
}

#[derive(Debug, PartialEq)]
pub struct Partition {
    pub offsets: Vec<u32>,
    pub finish_ns: Vec<u64>,
    pub equal_ns: Option<u64>,
}

#[derive(Debug, PartialEq)]
pub enum Rejection {
    Alignment,
    InvalidCost(usize),
    InsufficientMemory(usize),
    GroupCapacity,
    Overflow,
}

impl std::fmt::Display for Rejection {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::Alignment => {
                f.write_str("alignment must divide K and leave at least one block per rank")
            }
            Self::InvalidCost(i) => write!(f, "rank {i} needs a positive compute cost"),
            Self::InsufficientMemory(i) => write!(f, "rank {i} cannot fit one aligned block"),
            Self::GroupCapacity => f.write_str("combined aligned memory capacity is below K"),
            Self::Overflow => f.write_str("predicted time exceeds u64 nanoseconds"),
        }
    }
}
impl std::error::Error for Rejection {}

// For any deadline each rank can take a prefix of blocks. Feasibility is
// monotonic and requires both a nonempty prefix per rank and enough total space.
pub fn weighted(
    k: u32,
    block: u32,
    bytes_per_k: u64,
    profiles: &[Profile],
) -> Result<Partition, Rejection> {
    let n = profiles.len() as u32;
    if n == 0 || block == 0 || bytes_per_k == 0 || k % block != 0 || k / block < n {
        return Err(Rejection::Alignment);
    }
    let blocks = k / block;
    let mut caps = Vec::with_capacity(profiles.len());
    let mut equal = Some(0);
    for (i, p) in profiles.iter().enumerate() {
        if p.compute_ns_per_k == 0 {
            return Err(Rejection::InvalidCost(i));
        }
        let cap = (p.slice_bytes / bytes_per_k / u64::from(block)).min(u64::from(blocks)) as u32;
        if cap == 0 {
            return Err(Rejection::InsufficientMemory(i));
        }
        caps.push(cap);
        let width = blocks / n + u32::from((i as u32) < blocks % n);
        equal = equal.and_then(|t: u128| (width <= cap).then(|| t.max(p.finish(width * block))));
    }
    let enough = |limits: &[u32]| {
        !limits.contains(&0) && limits.iter().copied().fold(0u32, u32::saturating_add) >= blocks
    };
    if !enough(&caps) {
        return Err(Rejection::GroupCapacity);
    }
    let capacity = |t: u128| {
        profiles
            .iter()
            .zip(&caps)
            .map(|(p, &cap)| {
                let available = t.saturating_sub(p.network_ns as u128);
                (available / (p.compute_ns_per_k as u128 * block as u128)).min(cap as u128) as u32
            })
            .collect::<Vec<_>>()
    };
    let mut lo = 0;
    let mut hi = profiles
        .iter()
        .zip(&caps)
        .map(|(p, &cap)| p.finish(cap * block))
        .max()
        .unwrap();
    while lo < hi {
        let mid = lo + (hi - lo) / 2;
        if enough(&capacity(mid)) {
            hi = mid;
        } else {
            lo = mid + 1;
        }
    }
    // Among optimal allocations stay as close to equal widths as possible.
    // Find the smallest uniform ceiling that still covers K.
    let limits = capacity(lo);
    let (mut low, mut high) = (1, blocks);
    while low < high {
        let mid = low + (high - low) / 2;
        let covered = limits
            .iter()
            .fold(0u32, |a, &b| a.saturating_add(b.min(mid)));
        if covered >= blocks {
            high = mid;
        } else {
            low = mid + 1;
        }
    }
    let mut extra = blocks - limits.iter().map(|&b| b.min(low - 1)).sum::<u32>();
    let mut offsets = vec![0];
    let mut finish_ns = Vec::new();
    let mut end = 0;
    for (p, cap) in profiles.iter().zip(limits) {
        let bonus = u32::from(cap >= low && extra > 0);
        extra -= bonus;
        let width = (cap.min(low - 1) + bonus) * block;
        end += width;
        offsets.push(end);
        finish_ns.push(u64::try_from(p.finish(width)).map_err(|_| Rejection::Overflow)?);
    }
    Ok(Partition {
        offsets,
        finish_ns,
        equal_ns: equal
            .map(u64::try_from)
            .transpose()
            .map_err(|_| Rejection::Overflow)?,
    })
}

impl Profile {
    fn finish(&self, width: u32) -> u128 {
        self.network_ns as u128 + self.compute_ns_per_k as u128 * width as u128
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    fn cpu(cost: u64) -> Profile {
        Profile {
            compute_ns_per_k: cost,
            network_ns: 0,
            slice_bytes: 800,
        }
    }

    #[test]
    fn same_cost_reproduces_b4_and_network_delay_changes_assignment() {
        for expected in [vec![0, 4, 8], vec![0, 3, 6, 8], vec![0, 2, 4, 6, 7, 8]] {
            let p = weighted(8, 1, 100, &vec![cpu(10); expected.len() - 1]).unwrap();
            assert_eq!(p.offsets, expected);
            assert_eq!(p.finish_ns.iter().max().copied(), p.equal_ns);
        }
        let p = weighted(
            8,
            1,
            100,
            &[
                cpu(10),
                Profile {
                    network_ns: 40,
                    ..cpu(10)
                },
            ],
        )
        .unwrap();
        assert_eq!(p.offsets, [0, 6, 8]);
        assert_eq!(p.finish_ns, [60, 60]);
        assert_eq!(p.equal_ns, Some(80));
    }

    #[test]
    fn alignment_and_memory_are_hard_constraints() {
        let small = Profile {
            slice_bytes: 399,
            ..cpu(1)
        };
        assert_eq!(
            weighted(8, 2, 100, &[small, cpu(4)]).unwrap(),
            Partition {
                offsets: vec![0, 2, 8],
                finish_ns: vec![2, 24],
                equal_ns: None
            }
        );
        assert_eq!(
            weighted(8, 2, 100, &[small; 2]),
            Err(Rejection::GroupCapacity)
        );
        assert_eq!(
            weighted(8, 4, 100, &[cpu(1), small]),
            Err(Rejection::InsufficientMemory(1))
        );
        for block in [0, 3, 8] {
            assert_eq!(
                weighted(8, block, 100, &[cpu(1); 2]),
                Err(Rejection::Alignment)
            );
        }
        assert_eq!(
            weighted(8, 1, 100, &[cpu(0); 2]),
            Err(Rejection::InvalidCost(0))
        );
        assert_eq!(
            weighted(8, 1, 100, &[cpu(u64::MAX); 2]),
            Err(Rejection::Overflow)
        );
    }

    #[test]
    fn matches_exhaustive_three_rank_oracle() {
        for a in 1..=6 {
            for b in 1..=6 {
                for delay in [0, 5, 20] {
                    let profiles = [
                        cpu(a),
                        cpu(b),
                        Profile {
                            network_ns: delay,
                            ..cpu(2)
                        },
                    ];
                    let p = weighted(8, 1, 100, &profiles).unwrap();
                    let best = (1..7)
                        .flat_map(|i| {
                            (i + 1..8)
                                .map(move |j| (a * i).max(b * (j - i)).max(delay + 2 * (8 - j)))
                        })
                        .min()
                        .unwrap();
                    assert_eq!(p.finish_ns.iter().max(), Some(&best));
                    assert_eq!(p.offsets[0], 0);
                    assert_eq!(p.offsets[3], 8);
                    assert!(p.offsets.windows(2).all(|w| w[0] < w[1]));
                }
            }
        }
    }
}
