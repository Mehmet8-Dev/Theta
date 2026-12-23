use super::Store;
use sqlx::Error;

pub struct Outcome {
    pub id: String,
    pub hash: Vec<u8>,
    pub members: Vec<String>,
    pub state: &'static str,
    pub bytes: i64,
    pub graph_summary: Option<String>,
    pub elapsed: Vec<u64>,
}
impl Store {
    /// Freeze membership before dispatch. A terminal event and samples commit together.
    /// Replays cannot overwrite an outcome or cross an epoch boundary.
    pub async fn save_run(&self, epoch: i64, outcome: &Outcome) -> Result<(), Error> {
        let mut tx = self.0.begin().await?;
        sqlx::query("SELECT epoch FROM cluster_state WHERE epoch=$1 FOR SHARE")
            .bind(epoch)
            .fetch_one(&mut *tx)
            .await?;
        let created = sqlx::query(
            "INSERT INTO runs(run_id,request_id,plan_hash,epoch,status,ended_at,graph_summary)
            VALUES ($1::uuid,$1::uuid,$2,$3,$4,CASE WHEN $4='Preparing' THEN NULL ELSE now() END, $5::jsonb)
            ON CONFLICT(run_id) DO UPDATE SET status=excluded.status,ended_at=excluded.ended_at,graph_summary=excluded.graph_summary
            WHERE runs.epoch=excluded.epoch AND runs.plan_hash=excluded.plan_hash
              AND runs.status='Preparing' AND excluded.ended_at IS NOT NULL",
        )
        .bind(&outcome.id)
        .bind(&outcome.hash)
        .bind(epoch)
        .bind(outcome.state)
        .bind(&outcome.graph_summary)
        .execute(&mut *tx)
        .await?;
        if created.rows_affected() > 0 {
            for (rank, node) in outcome.members.iter().enumerate() {
                sqlx::query("INSERT INTO run_members VALUES ($1::uuid,$2::uuid,$3) ON CONFLICT(run_id,node_id) DO NOTHING")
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

impl Store {
    pub async fn history(
        &self,
    ) -> Result<Vec<(String, String, String, i64, i64, i64, Option<String>)>, Error> {
        sqlx::query_as("SELECT replace(r.run_id::text,'-',''), r.status, to_char(r.ended_at at time zone 'UTC','YYYY-MM-DD HH24:MI:SS'),
            coalesce(max(b.payload_bytes),0)::bigint,count(b.seq),coalesce(avg(b.elapsed_us),0)::bigint, max(r.graph_summary->>'kind')
            FROM (SELECT run_id,status,ended_at,graph_summary FROM runs WHERE ended_at IS NOT NULL ORDER BY ended_at DESC LIMIT 40) r
            LEFT JOIN benchmark_samples b USING(run_id) GROUP BY r.run_id,r.status,r.ended_at ORDER BY ended_at DESC")
            .fetch_all(&self.0).await
    }
}
