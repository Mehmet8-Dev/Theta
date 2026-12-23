use super::Store;
use sqlx::Error;

impl Store {
    pub async fn pin_authority(&self, fingerprint: &str) -> Result<bool, Error> {
        let result=sqlx::query("UPDATE cluster_state SET ca_fingerprint=decode($1,'hex') WHERE singleton AND (ca_fingerprint IS NULL OR ca_fingerprint=decode($1,'hex'))")
            .bind(fingerprint).execute(&self.0).await?;
        Ok(result.rows_affected() == 1)
    }

    pub async fn active_node(&self, fingerprint: &str) -> Result<Option<String>, Error> {
        sqlx::query_scalar("SELECT replace(n.node_id::text,'-','') FROM certificates c JOIN nodes n USING(node_id)
            WHERE fingerprint=decode($1,'hex') AND n.revoked_at IS NULL AND c.revoked_at IS NULL AND c.expires_at > now()")
            .bind(fingerprint).fetch_optional(&self.0).await
    }

    pub async fn issue(&self, node: &str, old: Option<&str>, new: &str) -> Result<(), Error> {
        let mut tx = self.0.begin().await?;
        if let Some(old) = old {
            sqlx::query("SELECT node_id::text FROM nodes WHERE node_id=$1::uuid AND revoked_at IS NULL FOR UPDATE")
                .bind(node).fetch_one(&mut *tx).await?;
            sqlx::query("UPDATE certificates SET revoked_at=now() WHERE fingerprint=decode($1,'hex') AND node_id=$2::uuid AND revoked_at IS NULL AND expires_at>now() RETURNING 1")
                .bind(old).bind(node).fetch_one(&mut *tx).await?;
        } else {
            sqlx::query("INSERT INTO nodes(node_id) VALUES ($1::uuid)")
                .bind(node)
                .execute(&mut *tx)
                .await?;
        }
        sqlx::query("INSERT INTO certificates(fingerprint,node_id,expires_at) VALUES(decode($1,'hex'),$2::uuid,now()+interval '30 days')")
            .bind(new).bind(node).execute(&mut *tx).await?;
        sqlx::query(
            "INSERT INTO audit_events(epoch,event_type) SELECT epoch,$1 FROM cluster_state",
        )
        .bind(if old.is_some() {
            "certificate_rotated"
        } else {
            "node_paired"
        })
        .execute(&mut *tx)
        .await?;
        tx.commit().await
    }

    pub async fn revoke(&self, node: &str) -> Result<(), Error> {
        let mut tx = self.0.begin().await?;
        sqlx::query("UPDATE nodes SET revoked_at=now() WHERE node_id=$1::uuid AND revoked_at IS NULL RETURNING 1")
            .bind(node).fetch_one(&mut *tx).await?;
        sqlx::query("UPDATE certificates SET revoked_at=now() WHERE node_id=$1::uuid AND revoked_at IS NULL")
            .bind(node).execute(&mut *tx).await?;
        sqlx::query("INSERT INTO audit_events(epoch,event_type) SELECT epoch,'node_revoked' FROM cluster_state")
            .execute(&mut *tx).await?;
        tx.commit().await
    }
}
