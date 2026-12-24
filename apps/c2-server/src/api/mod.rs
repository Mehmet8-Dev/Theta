//! Loopback text inference. No operator cookies, web middleware or prompt logging.
mod engine;
use crate::{CHECK_WINDOW, Ready};
use axum::{
    Json, Router,
    extract::{DefaultBodyLimit, OriginalUri, Request, State, rejection::JsonRejection},
    http::StatusCode,
    middleware::{self, Next},
    response::{IntoResponse, Response, Sse, sse::Event},
    routing::{get, post},
};
use engine::{Engine, Run};
use infer_model_manager::Model;
use serde::Deserialize;
use serde_json::{Value, json};
use std::{
    convert::Infallible,
    env,
    sync::Arc,
    time::{Duration, SystemTime, UNIX_EPOCH},
};
use subtle::ConstantTimeEq;
use tokio::sync::{Semaphore, watch};
const MODEL: &str = "stories260k";
struct Api {
    key: String,
    engine: Engine,
    model: Model,
    ready: watch::Receiver<Ready>,
    slot: Arc<Semaphore>,
}
impl Api {
    fn epoch(&self) -> Option<i64> {
        self.ready
            .borrow()
            .filter(|(_, t)| t.elapsed() < CHECK_WINDOW)
            .map(|v| v.0)
    }
}
fn error(status: StatusCode, code: &str) -> Response {
    (
        status,
        Json(json!({"type":"error","error":{"type":code,"message":code}})),
    )
        .into_response()
}
async fn authorize(State(api): State<Arc<Api>>, req: Request, next: Next) -> Response {
    let headers = req.headers();
    let key = headers
        .get("authorization")
        .and_then(|v| v.to_str().ok())
        .and_then(|s| s.strip_prefix("Bearer "))
        .or_else(|| headers.get("x-api-key").and_then(|v| v.to_str().ok()))
        .unwrap_or("");
    if headers.contains_key("origin") || !bool::from(api.key.as_bytes().ct_eq(key.as_bytes())) {
        return error(StatusCode::UNAUTHORIZED, "authentication_error");
    }
    if api.epoch().is_none() {
        return error(StatusCode::SERVICE_UNAVAILABLE, "leader_unavailable");
    }
    let mut res = next.run(req).await;
    res.headers_mut()
        .insert("cache-control", "no-store".parse().unwrap());
    res
}
async fn models() -> Json<Value> {
    Json(
        json!({"object":"list","data":[{"id":MODEL,"object":"model","created":0,"owned_by":"theta","display_name":"Stories260K"}],"has_more":false}),
    )
}
#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct Chat {
    model: String,
    messages: Vec<Message>,
    system: Option<Content>,
    max_tokens: Option<u32>,
    #[serde(default)]
    temperature: f32,
    #[serde(default)]
    stream: bool,
}
#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct Message {
    role: String,
    content: Content,
}
#[derive(Deserialize)]
#[serde(untagged)]
enum Content {
    Text(String),
    Blocks(Vec<Block>),
}
#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct Block {
    r#type: String,
    text: String,
}
impl Content {
    fn text(self) -> Option<String> {
        match self {
            Self::Text(s) => Some(s),
            Self::Blocks(b) => b
                .into_iter()
                .map(|v| (v.r#type == "text").then_some(v.text))
                .collect(),
        }
    }
}
impl Chat {
    fn prompt(self, anthropic: bool) -> Option<String> {
        if self.messages.is_empty() || (!anthropic && self.system.is_some()) {
            return None;
        }
        let mut lines = Vec::new();
        if let Some(system) = self.system {
            lines.push(format!("system: {}", system.text()?));
        }
        let simple = lines.is_empty() && self.messages.len() == 1;
        for m in self.messages {
            if !matches!(m.role.as_str(), "user" | "assistant" | "system")
                || (anthropic && m.role == "system")
            {
                return None;
            }
            let text = m.content.text()?;
            if text.is_empty() {
                return None;
            }
            if simple && m.role == "user" {
                return Some(text);
            }
            lines.push(format!("{}: {text}", m.role));
        }
        lines.push("assistant:".into());
        Some(lines.join("\n"))
    }
}

async fn chat(
    State(api): State<Arc<Api>>,
    OriginalUri(uri): OriginalUri,
    body: Result<Json<Chat>, JsonRejection>,
) -> Response {
    let invalid = || error(StatusCode::BAD_REQUEST, "invalid_request_error");
    let failed = || error(StatusCode::SERVICE_UNAVAILABLE, "generation_failed");
    let Ok(Json(input)) = body else {
        return invalid();
    };
    if input.model != MODEL {
        return error(StatusCode::NOT_FOUND, "model_not_found");
    }
    let anth = uri.path().starts_with("/v1/messages");
    let (stream, temp, max) = (
        input.stream,
        input.temperature,
        input.max_tokens.unwrap_or(32),
    );
    if !(0.0..=if anth { 1. } else { 2. }).contains(&temp) || !(1..=128).contains(&max) {
        return invalid();
    }
    let Some(prompt) = input.prompt(anth) else {
        return invalid();
    };
    let Ok(ids) = api.model.encode(&prompt) else {
        return invalid();
    };
    let n = ids.len();
    if uri.path().ends_with("/count_tokens") {
        return Json(json!({"input_tokens":n})).into_response();
    }
    if n >= 128 {
        return error(StatusCode::BAD_REQUEST, "context_length_exceeded");
    }
    let Some(epoch) = api.epoch() else {
        return failed();
    };
    let Ok(permit) = api.slot.clone().try_acquire_owned() else {
        return error(StatusCode::TOO_MANY_REQUESTS, "busy");
    };
    let Ok(mut run) = api.engine.start(ids, max.min(128 - n as u32), temp).await else {
        return failed();
    };
    let id = run.request.request_id.clone();
    let created = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .unwrap_or_default()
        .as_secs();
    let mut text = String::new();
    if !stream {
        loop {
            let Ok((delta, done)) = step(&api, &mut run, epoch).await else {
                return failed();
            };
            text.push_str(&delta);
            if done {
                break;
            }
        }
        let count = run.ids.len();
        let result = if anth {
            json!({"id":id,"type":"message","role":"assistant","model":MODEL,"content":[{"type":"text","text":text}],"stop_reason":reason(true,run.eos),"stop_sequence":null,"usage":{"input_tokens":n,"output_tokens":count}})
        } else {
            json!({"id":id,"object":"chat.completion","created":created,"model":MODEL,"choices":[{"index":0,"message":{"role":"assistant","content":text},"finish_reason":reason(false,run.eos)}],"usage":{"prompt_tokens":n,"completion_tokens":count,"total_tokens":n+count}})
        };
        return Json(result).into_response();
    }
    // Own the permit for the lifetime of the response.
    let events = async_stream::stream! {
        let _permit=permit;
        let chunk=|delta:Value,finish:Option<&str>|json!({"id":id,"object":"chat.completion.chunk","created":created,"model":MODEL,"choices":[{"index":0,"delta":delta,"finish_reason":finish}]});
        if anth {
            yield event(json!({"type":"message_start","message":{"id":id,"type":"message","role":"assistant","model":MODEL,"content":[],"stop_reason":null,"stop_sequence":null,"usage":{"input_tokens":n,"output_tokens":0}}}));
            yield event(json!({"type":"content_block_start","index":0,"content_block":{"type":"text","text":""}}));
        } else { yield event(chunk(json!({"role":"assistant"}),None)); }
        loop {
            let Ok((piece,done))=step(&api,&mut run,epoch).await else{
                yield event(json!({"type":"error","error":{"type":"api_error","message":"generation_failed"}}));
                break;
            };
            if !piece.is_empty(){
                yield event(if anth {json!({"type":"content_block_delta","index":0,"delta":{"type":"text_delta","text":piece}})}else{chunk(json!({"content":piece}),None)});
            }
            if done {
                let stop=reason(anth,run.eos);
                if anth{
                    yield event(json!({"type":"content_block_stop","index":0}));
                    yield event(json!({"type":"message_delta","delta":{"stop_reason":stop,"stop_sequence":null},"usage":{"output_tokens":run.ids.len()}}));
                    yield event(json!({"type":"message_stop"}));
                }else{
                    yield event(chunk(json!({}),Some(stop)));
                    yield Ok(Event::default().data("[DONE]"));
                }
                break;
            }
        }
    };
    Sse::new(events).into_response()
}
async fn step(api: &Api, run: &mut Run, epoch: i64) -> anyhow::Result<(String, bool)> {
    let mut ready = api.ready.clone();
    let lost = async {
        while api.epoch() == Some(epoch) {
            if matches!(
                tokio::time::timeout(Duration::from_millis(200), ready.changed()).await,
                Ok(Err(_))
            ) {
                break;
            }
        }
    };
    tokio::select! {biased; _=lost=>anyhow::bail!("lost leadership"),result=run.next(&api.model)=>result}
}
fn reason(anth: bool, eos: bool) -> &'static str {
    match (anth, eos) {
        (true, true) => "end_turn",
        (true, false) => "max_tokens",
        (false, true) => "stop",
        (false, false) => "length",
    }
}
fn event(data: Value) -> Result<Event, Infallible> {
    let mut e = Event::default();
    if let Some(t) = data["type"].as_str() {
        e = e.event(t);
    }
    Ok(e.data(data.to_string()))
}
pub async fn run(ready: watch::Receiver<Ready>) -> crate::Result<()> {
    let Ok(key) = env::var("C2_API_TOKEN") else {
        return std::future::pending().await;
    };
    if key.len() < 32
        || !key.bytes().all(|b| b.is_ascii_graphic())
        || env::var("C2_WEB_TOKEN").as_ref() == Ok(&key)
    {
        return Err(
            "Set a distinct C2_API_TOKEN with at least 32 printable ASCII characters".into(),
        );
    }
    let engine: Engine = serde_json::from_str(&env::var("C2_API_ENGINE")?)?;
    let model = Model::load(&engine.model)?;
    let mut probe = engine.start(vec![1], 1, 0.).await?;
    while !probe.next(&model).await?.1 {}
    let api = Arc::new(Api {
        key,
        engine,
        model,
        ready,
        slot: Arc::new(Semaphore::new(1)),
    });
    let app = Router::new()
        .route("/v1/models", get(models))
        .route("/v1/chat/completions", post(chat))
        .route("/v1/messages", post(chat))
        .route("/v1/messages/count_tokens", post(chat))
        .layer(DefaultBodyLimit::max(32768))
        .layer(middleware::from_fn_with_state(api.clone(), authorize))
        .with_state(api);
    let listener = tokio::net::TcpListener::bind((
        std::net::Ipv4Addr::LOCALHOST,
        crate::port("C2_API_PORT", 18082)?,
    ))
    .await?;
    axum::serve(listener, app).await?;
    Ok(())
}
