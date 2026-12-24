//! Operator-supplied costs for the fixed Theta F32 demo. Never infer speed from core count.
use anyhow::{Context, Result, ensure};
use infer_coordinator::{K, M, Mode, N};
use infer_scheduler::partition::{Profile, weighted};
use serde::{Deserialize, Serialize};
use serde_json::{Value, json};
use std::{collections::BTreeMap, path::Path};
use tokio::io::AsyncReadExt;

#[derive(Deserialize, Serialize)]
#[serde(rename_all = "lowercase")]
enum Source {
    Synthetic,
    Measured,
}

#[derive(Deserialize, Serialize)]
#[serde(deny_unknown_fields)]
struct Cost {
    compute_ns_per_k: u64,
    reduce_network_ns: u64,
    allreduce_network_ns: u64,
    slice_bytes: u64,
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Profiles {
    source: Source,
    hub: String,
    block: u32,
    nodes: BTreeMap<String, Cost>,
}

impl Profiles {
    pub async fn load(path: &Path) -> Result<Self> {
        let mut data = Vec::new();
        tokio::fs::File::open(path)
            .await
            .context("weighted plan requires partition.json")?
            .take(65537)
            .read_to_end(&mut data)
            .await?;
        ensure!(data.len() <= 65536, "partition.json exceeds 64 KiB");
        serde_json::from_slice(&data).context("invalid partition.json")
    }

    pub fn assign(&self, mode: Mode, ids: &[String]) -> Result<(Vec<u32>, Value)> {
        ensure!(
            mode != Mode::Gather && ids.first() == Some(&self.hub),
            "profile hub or operation mismatch"
        );
        let costs = ids
            .iter()
            .map(|id| {
                self.nodes
                    .get(id)
                    .with_context(|| format!("missing profile for {id}"))
            })
            .collect::<Result<Vec<_>>>()?;
        let profiles = costs
            .iter()
            .map(|c| Profile {
                compute_ns_per_k: c.compute_ns_per_k,
                network_ns: if mode == Mode::Reduce {
                    c.reduce_network_ns
                } else {
                    c.allreduce_network_ns
                },
                slice_bytes: c.slice_bytes,
            })
            .collect::<Vec<_>>();
        // Per K: X slice, W slice and packed W transpose. The worker also
        // reserves its full tensor pool and transport buffers independently.
        let bytes_per_k = ((M + 2 * N) * size_of::<f32>()) as u64;
        let result = weighted(K as u32, self.block, bytes_per_k, &profiles)?;
        let summary = json!({"source":self.source,"block":self.block,"bytes_per_k":bytes_per_k,
            "rank_costs":costs,"finish_ns":result.finish_ns,
            "weighted_ns":result.finish_ns.iter().max(),"equal_ns":result.equal_ns});
        Ok((result.offsets, summary))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn profiles_follow_node_ids_and_operation_not_file_order() {
        let cost = json!({"compute_ns_per_k":10,"reduce_network_ns":0,
            "allreduce_network_ns":0,"slice_bytes":576});
        let mut peer = cost.clone();
        peer["allreduce_network_ns"] = json!(40);
        let p: Profiles = serde_json::from_value(json!({
            "source":"synthetic","hub":"z","block":1,"nodes":{"a":peer,"z":cost}
        }))
        .unwrap();
        let ids = ["z".to_owned(), "a".to_owned()];
        let (offsets, comparison) = p.assign(Mode::Reduce, &ids).unwrap();
        assert_eq!(offsets, [0, 4, 8]);
        assert_eq!(comparison["weighted_ns"], comparison["equal_ns"]);
        let (offsets, comparison) = p.assign(Mode::AllReduce, &ids).unwrap();
        assert_eq!(offsets, [0, 6, 8]);
        assert_eq!(comparison["weighted_ns"], 60);
        assert_eq!(comparison["equal_ns"], 80);
        assert!(
            p.assign(Mode::AllReduce, &["a".into(), "z".into()])
                .is_err()
        );
        assert!(p.assign(Mode::Gather, &ids).is_err());
    }
}
