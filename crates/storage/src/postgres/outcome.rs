use super::Store;
use sqlx::Error;

pub struct Outcome {
    pub id: String,
    pub hash: Vec<u8>,
    pub members: Vec<String>,
    pub state: &'static str,
    pub bytes: i64,
    pub elapsed: Vec<u64>,
}
impl Store {
    /// A terminal event and its samples commit together. Replays cannot overwrite an outcome.
    pub async fn finish_run(&self, epoch: i64, outcome: &Outcome) -> Result<(), Error> {
        let mut tx = self.0.begin().await?;
        sqlx::query("SELECT epoch FROM cluster_state WHERE epoch=$1 FOR SHARE")
            .bind(epoch)
            .fetch_one(&mut *tx)
            .await?;
        let created = sqlx::query(
            "INSERT INTO runs(run_id,request_id,plan_hash,epoch,status,ended_at)
            VALUES ($1::uuid,$1::uuid,$2,$3,$4,now()) ON CONFLICT(run_id) DO NOTHING",
        )
        .bind(&outcome.id)
        .bind(&outcome.hash)
        .bind(epoch)
        .bind(outcome.state)
        .execute(&mut *tx)
        .await?;
        if created.rows_affected() > 0 {
            for (rank, node) in outcome.members.iter().enumerate() {
                sqlx::query("INSERT INTO run_members VALUES ($1::uuid,$2::uuid,$3)")
                    .bind(&outcome.id)
                    .bind(node)
                    .bind(rank as i32)
                    .execute(&mut *tx)
                    .await?;
            }
            let times: Vec<i64> = outcome.elapsed.iter().map(|t| *t as i64).collect();
            sqlx::query("INSERT INTO benchmark_samples(run_id,node_id,seq,elapsed_us,payload_bytes,verified)
                SELECT $1::uuid,$2::uuid,seq,us,$3,true FROM unnest($4::bigint[]) WITH ORDINALITY AS t(us,seq)")
                .bind(&outcome.id).bind(&outcome.members[0]).bind(outcome.bytes).bind(times).execute(&mut *tx).await?;
        }
        tx.commit().await
    }
}
