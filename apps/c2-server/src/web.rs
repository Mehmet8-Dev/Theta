//! Loopback-only browser console. The same Unix socket serves both operator clients.
use super::Result;
use axum::{
    Json, Router,
    extract::State,
    http::{HeaderMap, StatusCode, header},
    response::{IntoResponse, Sse, sse::Event},
    routing::{get, post},
};
use base64::{Engine, engine::general_purpose::STANDARD};
use infer_identity::random;
use infer_storage::postgres::Store;
use serde_json::{Value, json};
use std::{
    convert::Infallible,
    path::PathBuf,
    process::Stdio,
    sync::Arc,
    time::{Duration, Instant},
};
use tokio::{
    io::{AsyncBufReadExt, AsyncReadExt, AsyncWriteExt, BufReader},
    sync::{Mutex, watch},
    time::{sleep, timeout},
};

type Reply = std::result::Result<Json<Value>, StatusCode>;
const DENIED: StatusCode = StatusCode::FORBIDDEN;
const BAD: StatusCode = StatusCode::BAD_REQUEST;
const DOWN: StatusCode = StatusCode::SERVICE_UNAVAILABLE;

struct Session {
    cookie: String,
    csrf: String,
    until: Instant,
}
#[derive(Clone)]
struct Panel {
    token: String,
    socket: PathBuf,
    session: Arc<Mutex<Option<Session>>>,
    snapshot: watch::Receiver<Value>,
    invite: Arc<Mutex<Value>>,
    approval: Arc<Mutex<Option<tokio::sync::oneshot::Sender<String>>>>,
    metrics: Arc<Mutex<infer_telemetry::Metrics>>,
    db: Store,
}
impl Panel {
    async fn auth(&self, h: &HeaderMap, write: bool) -> std::result::Result<String, StatusCode> {
        let session = self.session.lock().await;
        let s = session.as_ref().ok_or(StatusCode::UNAUTHORIZED)?;
        if Instant::now() >= s.until
            || !h
                .get(header::COOKIE)
                .and_then(|x| x.to_str().ok())
                .is_some_and(|x| x.split(';').any(|p| p.trim() == s.cookie))
        {
            return Err(StatusCode::UNAUTHORIZED);
        }
        if write && h.get("x-csrf-token").and_then(|v| v.to_str().ok()) != Some(&s.csrf) {
            return Err(DENIED);
        }
        Ok(s.csrf.clone())
    }
    async fn command(&self, cmd: &str) -> Result<Value> {
        let mut io = tokio::net::UnixStream::connect(&self.socket).await?;
        io.write_all(cmd.as_bytes()).await?;
        io.shutdown().await?;
        let mut buf = vec![];
        io.take(1 << 20).read_to_end(&mut buf).await?;
        Ok(serde_json::from_slice(&buf)?)
    }
    async fn pairing(&self, addr: String) -> Result<()> {
        let mut child = tokio::process::Command::new(std::env::current_exe()?)
            .args(["pair", &addr])
            .env_remove("C2_WEB_TOKEN")
            .env_remove("C2_API_TOKEN")
            .env_remove("C2_API_ENGINE")
            .kill_on_drop(true)
            .stdin(Stdio::piped())
            .stdout(Stdio::piped())
            .spawn()?;
        let mut lines = BufReader::new(child.stdout.take().unwrap()).lines();
        let line = lines.next_line().await?.ok_or("pairing unavailable")?;
        let path = line
            .strip_prefix("Invitation ")
            .and_then(|s| s.strip_suffix(" (120s)"))
            .ok_or("invalid invitation")?;
        let qr = std::fs::read(PathBuf::from(path).with_extension("svg"))?;
        let doc: Value = serde_json::from_slice(&std::fs::read(path)?)?;
        *self.invite.lock().await = json!({"qr":STANDARD.encode(qr),"invitation":doc});
        let digest = lines.next_line().await?.ok_or("no request")?;
        let digest = digest.strip_prefix("CSR SHA256 ").ok_or("bad digest")?;
        let (tx, rx) = tokio::sync::oneshot::channel();
        *self.approval.lock().await = Some(tx);
        *self.invite.lock().await = json!({"fingerprint":digest});
        let answer = rx.await?;
        child
            .stdin
            .take()
            .unwrap()
            .write_all(format!("{answer}\n").as_bytes())
            .await?;
        if !child.wait().await?.success() {
            return Err("rejected".into());
        }
        Ok(())
    }
}

async fn login(State(p): State<Panel>, Json(v): Json<Value>) -> impl IntoResponse {
    if v["token"].as_str() != Some(&p.token) {
        return Err(StatusCode::UNAUTHORIZED);
    }
    let cookie = format!("infer_session={}", random::<32>().map_err(|_| DOWN)?);
    let csrf = random::<32>().map_err(|_| DOWN)?;
    *p.session.lock().await = Some(Session {
        cookie: cookie.clone(),
        csrf: csrf.clone(),
        until: Instant::now() + Duration::from_secs(28800),
    });
    Ok((
        [(
            header::SET_COOKIE,
            format!("{cookie}; HttpOnly; SameSite=Strict; Path=/; Max-Age=28800"),
        )],
        Json(json!({"csrf":csrf})),
    ))
}
async fn session(State(p): State<Panel>, h: HeaderMap) -> Reply {
    Ok(Json(json!({"csrf":p.auth(&h,false).await?})))
}
async fn action(State(p): State<Panel>, h: HeaderMap, Json(v): Json<Value>) -> Reply {
    p.auth(&h, true).await?;
    let id = v["id"].as_str().unwrap_or_default();
    let op = v["action"].as_str().ok_or(BAD)?;
    match op {
        "logout" => {
            *p.session.lock().await = None;
        }
        "pair" => {
            let addr = v["address"]
                .as_str()
                .ok_or(BAD)?
                .parse::<std::net::SocketAddr>()
                .map_err(|_| BAD)?;
            let mut state = p.invite.lock().await;
            if !state.is_null() && state.get("result").is_none() {
                return Err(StatusCode::CONFLICT);
            }
            *state = json!({"pending":true});
            let panel = p.clone();
            tokio::spawn(async move {
                let ok = matches!(
                    timeout(Duration::from_secs(125), panel.pairing(addr.to_string())).await,
                    Ok(Ok(()))
                );
                *panel.approval.lock().await = None;
                *panel.invite.lock().await = json!({"result":ok});
            });
        }
        "approve" | "reject" => {
            let text = if op == "reject" {
                "reject"
            } else {
                v["code"]
                    .as_str()
                    .filter(|s| s.len() == 12 && s.bytes().all(|c| c.is_ascii_hexdigit()))
                    .ok_or(BAD)?
            };
            p.approval
                .lock()
                .await
                .take()
                .ok_or(BAD)?
                .send(text.into())
                .map_err(|_| BAD)?;
        }
        "revoke" | "plan" | "matmul" | "reduce" | "allreduce" | "start" | "cancel" => {
            if id.len() != 32 || !id.bytes().all(|b| b.is_ascii_hexdigit()) {
                return Err(BAD);
            }
            if op == "revoke" {
                p.db.revoke(id).await.map_err(|_| BAD)?;
            } else {
                let cmd = if matches!(op, "plan" | "matmul" | "reduce" | "allreduce") {
                    let addr = v["address"]
                        .as_str()
                        .ok_or(BAD)?
                        .parse::<std::net::SocketAddr>()
                        .map_err(|_| BAD)?;
                    if matches!(op, "reduce" | "allreduce") {
                        let peers = v["peers"]
                            .as_array()
                            .filter(|p| (1..=4).contains(&p.len()))
                            .ok_or(BAD)?;
                        let ids = peers
                            .iter()
                            .map(|v| {
                                v.as_str().filter(|p| {
                                    p.len() == 32 && p.bytes().all(|b| b.is_ascii_hexdigit())
                                })
                            })
                            .collect::<Option<Vec<_>>>()
                            .ok_or(BAD)?;
                        let prefix = match v.get("weighted") {
                            None | Some(Value::Bool(false)) => "",
                            Some(Value::Bool(true)) => "weighted-",
                            _ => return Err(BAD),
                        };
                        format!("{prefix}{op} {id} {addr} {}", ids.join(" "))
                    } else if op == "matmul" {
                        let peer = v["peer"]
                            .as_str()
                            .filter(|p| p.len() == 32 && p.bytes().all(|b| b.is_ascii_hexdigit()))
                            .ok_or(BAD)?;
                        format!("matmul {id} {addr} {peer}")
                    } else {
                        format!(
                            "plan {} {id} {addr} {}",
                            v["bytes"].as_u64().ok_or(BAD)?,
                            v["rounds"].as_u64().ok_or(BAD)?
                        )
                    }
                } else {
                    format!("{op} {id}")
                };
                let value = timeout(Duration::from_secs(3), p.command(&cmd))
                    .await
                    .map_err(|_| DOWN)?
                    .map_err(|_| DOWN)?;
                if value.get("error").is_some() {
                    return Err(StatusCode::CONFLICT);
                }
                return Ok(Json(value));
            }
        }
        _ => return Err(BAD),
    }
    Ok(Json(json!({"ok":true})))
}
async fn events(
    State(p): State<Panel>,
    h: HeaderMap,
) -> std::result::Result<impl IntoResponse, StatusCode> {
    p.auth(&h, false).await?;
    let mut rx = p.snapshot.clone();
    Ok(Sse::new(async_stream::stream! {
        loop{
            if p.auth(&h,false).await.is_err(){break}
            let data=rx.borrow_and_update().clone();
            yield Ok::<_,Infallible>(Event::default().data(data.to_string()));
            if rx.changed().await.is_err(){break}
        }
    }))
}
async fn metrics(State(p): State<Panel>) -> String {
    p.metrics.lock().await.render()
}
pub async fn run(url: String, port: u16) -> Result<()> {
    let Ok(token) = std::env::var("C2_WEB_TOKEN") else {
        return std::future::pending().await;
    };
    if token.len() < 32 {
        return Err("C2_WEB_TOKEN must be at least 32 characters".into());
    }
    let dir = PathBuf::from(std::env::var_os("C2_DATA_DIR").unwrap_or_else(|| "var".into()));
    let (tx, rx) = watch::channel(json!({"online":false}));
    let db = loop {
        if let Ok(Ok(db)) = timeout(Duration::from_secs(10), Store::open(&url)).await {
            break db;
        }
        sleep(Duration::from_secs(2)).await;
    };
    let p = Panel {
        token,
        socket: dir.join("control.sock"),
        session: Default::default(),
        snapshot: rx,
        invite: Default::default(),
        approval: Default::default(),
        metrics: Default::default(),
        db,
    };
    let app = Router::new()
        .route("/api/login", post(login))
        .route("/api/session", get(session))
        .route("/api/action", post(action))
        .route("/api/events", get(events))
        .route("/metrics", get(metrics))
        .with_state(p.clone())
        .fallback_service(tower_http::services::ServeDir::new(
            std::env::var("C2_DASHBOARD").unwrap_or_else(|_| "apps/dashboard/dist".into()),
        ))
        .layer(axum::middleware::from_fn(move |req: axum::extract::Request, next: axum::middleware::Next| async move {
            let host = req.headers().get(header::HOST).and_then(|h| h.to_str().ok()).unwrap_or("");
            if host != format!("127.0.0.1:{port}") && host != format!("localhost:{port}") {
                return DENIED.into_response();
            }
            if let Some(origin) = req.headers().get(header::ORIGIN)
                && origin.to_str().unwrap_or_default() != format!("http://{host}") {
                return DENIED.into_response();
            }
            let mut resp = next.run(req).await;
            let headers = resp.headers_mut();
            headers.insert(header::CACHE_CONTROL, "no-store".parse().unwrap());
            headers.insert(header::CONTENT_SECURITY_POLICY, "default-src 'self'; img-src 'self' data:; style-src 'self' 'unsafe-inline'; frame-ancestors 'none'".parse().unwrap());
            resp
        }));
    let listener = tokio::net::TcpListener::bind((std::net::Ipv4Addr::LOCALHOST, port)).await?;
    let poll = async {
        loop {
            let mut state = match timeout(Duration::from_secs(2), p.command("nodes")).await {
                Ok(Ok(mut value)) if value.get("nodes").is_some() => {
                    value["online"] = json!(true);
                    value
                }
                _ => json!({"online":false}),
            };
            p.metrics.lock().await.observe(&state);
            state["pairing"] = p.invite.lock().await.clone();
            if let Ok(Ok(rows)) = timeout(Duration::from_secs(2), p.db.history()).await {
                state["history"] = json!(rows);
            }
            tx.send_replace(state);
            sleep(Duration::from_secs(1)).await;
        }
    };
    tokio::select! {_=poll=>Err("poller stopped".into()),r=axum::serve(listener,app).into_future()=>Ok(r?)}
}
