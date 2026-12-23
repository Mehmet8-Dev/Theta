//! Database drivers are selected by each binary, independently of the wire protocol.
#[cfg(feature = "postgres")]
pub mod postgres {
    mod enrollment;
    mod outcome;
    pub use outcome::Outcome;
    use sqlx::{Error, PgPool, postgres::PgPoolOptions};
    use std::time::Duration;
    #[derive(Clone)]
    pub struct Store(PgPool);

    impl Store {
        pub async fn open(url: &str) -> Result<Self, Error> {
            let pool = PgPoolOptions::new()
                .max_connections(4)
                .acquire_timeout(Duration::from_secs(2))
                .connect(url)
                .await?;
            sqlx::migrate!("./migrations/postgres").run(&pool).await?;
            Ok(Self(pool))
        }

        // Serialize leadership changes in PostgreSQL. The caller must hold the etcd
        // lease and recheck it before committing a new epoch.
        pub async fn begin_leadership(
            &self,
        ) -> Result<(sqlx::Transaction<'static, sqlx::Postgres>, i64), Error> {
            let mut tx = self.0.begin().await?;
            let epoch: i64 = sqlx::query_scalar(
                "UPDATE cluster_state SET epoch=epoch+1 WHERE singleton RETURNING epoch",
            )
            .fetch_one(&mut *tx)
            .await?;
            sqlx::query("UPDATE runs SET status='Interrupted',ended_at=now() WHERE epoch < $1 AND status IN ('Pending','Preparing','Running','Cancelling')")
                .bind(epoch).execute(&mut *tx).await?;
            sqlx::query("INSERT INTO audit_events (epoch,event_type) VALUES ($1,'leader_started')")
                .bind(epoch)
                .execute(&mut *tx)
                .await?;
            Ok((tx, epoch))
        }
        pub async fn current(&self, epoch: i64) -> Result<bool, Error> {
            sqlx::query_scalar("SELECT epoch=$1 FROM cluster_state WHERE singleton")
                .bind(epoch)
                .fetch_one(&self.0)
                .await
        }
    }
}

#[cfg(feature = "sqlite")]
pub mod sqlite {
    use sqlx::{
        Error, SqlitePool,
        sqlite::{SqliteConnectOptions, SqlitePoolOptions},
    };
    use std::path::Path;
    pub async fn open(path: &Path) -> Result<SqlitePool, Error> {
        let opts = SqliteConnectOptions::new()
            .filename(path)
            .create_if_missing(true);
        let pool = SqlitePoolOptions::new()
            .max_connections(1)
            .connect_with(opts)
            .await?;
        sqlx::migrate!("./migrations/sqlite").run(&pool).await?;
        Ok(pool)
    }
    #[cfg(test)]
    mod tests {
        use super::*;
        #[tokio::test]
        async fn restart_preserves_worker_preferences() {
            let tmp = tempfile::tempdir().unwrap();
            let path = tmp.path().join("worker.db");
            let db = open(&path).await.unwrap();
            sqlx::query("INSERT INTO device VALUES (1,randomblob(16),'test-key',7,8192,1)")
                .execute(&db)
                .await
                .unwrap();
            assert!(
                sqlx::query("UPDATE device SET last_epoch=-1")
                    .execute(&db)
                    .await
                    .is_err()
            );
            db.close().await;
            let db = open(&path).await.unwrap();
            let record: (i64, i64, i64) =
                sqlx::query_as("SELECT last_epoch,user_limit_bytes,charging_only FROM device")
                    .fetch_one(&db)
                    .await
                    .unwrap();
            assert_eq!(record, (7, 8192, 1));
        }
    }
}
