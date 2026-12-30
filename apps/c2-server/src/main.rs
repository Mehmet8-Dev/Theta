//! Local C2 bootstrap and leader-scoped worker control plane.
mod api;
mod lease;
mod membership;
mod model_stage;
mod pairing;
mod plan;
mod profiles;
mod web;
use axum::{Router, extract::State, http::StatusCode, routing::get};
use infer_storage::postgres::Store;
use lease::{Gateway, Lease};
use std::{
    env,
    time::{Duration, Instant},
};
use tokio::{
    sync::watch,
    time::{sleep, timeout},
};

type Result<T> = std::result::Result<T, Box<dyn std::error::Error + Send + Sync>>;
type Ready = Option<(i64, Instant)>;
const CHECK_WINDOW: Duration = Duration::from_secs(4);
const RETRY: Duration = Duration::from_secs(2);

async fn ready(State(rx): State<watch::Receiver<Ready>>) -> (StatusCode, String) {
    match *rx.borrow() {
        Some((epoch, at)) if at.elapsed() < CHECK_WINDOW => {
            (StatusCode::OK, format!("epoch={epoch}"))
        }
        _ => (StatusCode::SERVICE_UNAVAILABLE, "not ready".to_owned()),
    }
}

async fn lead(db: &Store, gw: &Gateway, lease: &Lease, tx: &watch::Sender<Ready>) -> Result<()> {
    let epoch = timeout(CHECK_WINDOW, async {
        let (change, epoch) = db.begin_leadership().await?;
        gw.renew(lease).await?;
        change.commit().await?;
        Result::Ok(epoch)
    })
    .await??;
    tokio::select! {
        result=membership::run(db,gw,lease,epoch,tx.subscribe())=>result,
        result=maintain(db,gw,lease,tx,epoch)=>result,
    }
}
async fn maintain(
    db: &Store,
    gw: &Gateway,
    lease: &Lease,
    tx: &watch::Sender<Ready>,
    epoch: i64,
) -> Result<()> {
    loop {
        let start = Instant::now();
        timeout(CHECK_WINDOW, async {
            gw.renew(lease).await?;
            if !db.current(epoch).await? {
                return Err("epoch superseded".into());
            }
            Result::Ok(())
        })
        .await??;
        if tx.borrow().is_none() {
            eprintln!("C2 ready, epoch={epoch}");
        }
        tx.send_replace(Some((epoch, start)));
        sleep(RETRY).await;
    }
}

async fn supervise(db_url: String, gw: Gateway, tx: watch::Sender<Ready>) {
    loop {
        let Ok(Ok(db)) = timeout(Duration::from_secs(10), Store::open(&db_url)).await else {
            eprintln!("PostgreSQL unavailable or migrations failed");
            sleep(RETRY).await;
            continue;
        };
        match gw.acquire().await {
            Ok(lease) => {
                if let Err(error) = lead(&db, &gw, &lease, &tx).await {
                    eprintln!("C2 leadership ended: {error}");
                }
                tx.send_replace(None);
                eprintln!("C2 lost readiness, rechecking ownership");
                gw.release(&lease).await;
            }
            Err(_) => eprintln!("etcd unavailable or another C2 holds the lease"),
        }
        sleep(RETRY).await;
    }
}

fn port(key: &str, default: u16) -> Result<u16> {
    Ok(env::var(key)
        .unwrap_or_else(|_| default.to_string())
        .parse()?)
}

#[tokio::main]
async fn main() -> Result<()> {
    let url = env::var("DATABASE_URL").map_err(|_| "DATABASE_URL is required")?;
    let args: Vec<_> = env::args().skip(1).collect();
    if !args.is_empty() {
        return pairing::run(&url, &args).await.map_err(Into::into);
    }
    let gw = Gateway::local(port("ETCD_PORT", 12379)?)?;
    let listener =
        tokio::net::TcpListener::bind((std::net::Ipv4Addr::LOCALHOST, port("C2_PORT", 18080)?))
            .await?;
    let (tx, rx) = watch::channel(None);
    let app = Router::new()
        .route("/livez", get(|| async { "alive" }))
        .route("/readyz", get(ready))
        .with_state(rx.clone());
    tokio::select! {
        result=api::run(rx)=>result,
        result=web::run(url.clone(),port("C2_WEB_PORT",18081)?)=>result,
        _=supervise(url,gw,tx)=>Err("supervisor stopped".into()),
        result=axum::serve(listener,app).into_future()=>Ok(result?),
        _=tokio::signal::ctrl_c()=>Ok(()),
    }
}
