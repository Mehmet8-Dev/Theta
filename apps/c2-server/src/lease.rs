//! Single-host etcd v3 JSON gateway. Never send lease operations through proxies.
use super::Result;
use base64::{Engine, engine::general_purpose::STANDARD};
use serde_json::{Value, json};
use std::time::Duration;

#[derive(Clone)]
pub struct Gateway {
    http: reqwest::Client,
    base: String,
    key: String,
}
#[derive(Clone)]
pub struct Lease(String);
impl Gateway {
    pub fn local(port: u16) -> Result<Self> {
        Ok(Self {
            http: reqwest::Client::builder()
                .no_proxy()
                .redirect(reqwest::redirect::Policy::none())
                .timeout(Duration::from_secs(2))
                .build()?,
            base: format!("http://127.0.0.1:{port}/v3"),
            key: STANDARD.encode("/infer/v1/leader"),
        })
    }
    async fn post(&self, path: &str, body: Value) -> Result<Value> {
        let mut response = self
            .http
            .post(format!("{}/{}", self.base, path))
            .json(&body)
            .send()
            .await?
            .error_for_status()?;
        // KeepAlive is a stream. Read exactly one complete JSON reply.
        let mut buf = Vec::new();
        while let Some(chunk) = response.chunk().await? {
            if buf.len() + chunk.len() > 65536 {
                return Err("oversized etcd response".into());
            }
            buf.extend_from_slice(&chunk);
            match serde_json::from_slice::<Value>(&buf) {
                Ok(value) if value.get("error").is_none() => return Ok(value),
                Err(e) if e.is_eof() => continue,
                _ => return Err("invalid etcd response".into()),
            }
        }
        Err("incomplete etcd response".into())
    }
    pub async fn acquire(&self) -> Result<Lease> {
        let grant = self.post("lease/grant", json!({"TTL":10})).await?;
        let id = grant["ID"].as_str().ok_or("missing lease id")?;
        let lease = Lease(id.to_owned());
        let txn=self.post("kv/txn",json!({
            "compare":[{"key":self.key,"target":"CREATE","result":"EQUAL","create_revision":"0"}],
            "success":[{"request_put":{"key":self.key,"value":STANDARD.encode(id),"lease":id}}]
        })).await?;
        if txn["succeeded"] != true {
            self.release(&lease).await;
            return Err("leader already elected".into());
        }
        Ok(lease)
    }
    pub async fn renew(&self, lease: &Lease) -> Result<()> {
        let response = self.post("lease/keepalive", json!({"ID":lease.0})).await?;
        let result = &response["result"];
        if result["ID"] != lease.0
            || result["TTL"]
                .as_str()
                .and_then(|s| s.parse::<u64>().ok())
                .unwrap_or(0)
                < 6
        {
            return Err("expired lease".into());
        }
        let range = self.post("kv/range", json!({"key":self.key})).await?;
        if range["kvs"][0]["lease"] != lease.0 {
            return Err("leadership lost".into());
        }
        Ok(())
    }
    pub async fn release(&self, lease: &Lease) {
        let _ = self.post("lease/revoke", json!({"ID":lease.0})).await;
    }
}

impl Gateway {
    /// Replace one node key, fenced by the current leader lease. Previous leases
    /// can expire independently and cannot renew the replacement session.
    pub async fn join(&self, leader: &Lease, node: &str, session: &str) -> Result<(Self, Lease)> {
        let mut worker = self.clone();
        worker.key = STANDARD.encode(format!("/infer/v1/nodes/{node}"));
        let grant = self.post("lease/grant", json!({"TTL":10})).await?;
        let id = grant["ID"].as_str().ok_or("missing worker lease")?;
        let result=self.post("kv/txn",json!({
            "compare":[{"key":self.key,"target":"VALUE","result":"EQUAL","value":STANDARD.encode(&leader.0)}],
            "success":[{"request_put":{"key":worker.key,"value":STANDARD.encode(session),"lease":id}}]
        })).await?;
        if result["succeeded"] != true {
            return Err("leader no longer owns session".into());
        }
        Ok((worker, Lease(id.to_owned())))
    }
}
