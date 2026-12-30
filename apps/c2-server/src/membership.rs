use super::{
    CHECK_WINDOW, Ready,
    lease::{Gateway, Lease},
    model_stage::ModelStages,
    plan::Plan,
    profiles::Profiles,
};
use infer_cluster::{INTERVAL_MS, LEASE_MS, Registry, Sensors};
use infer_core::{Epoch, NodeId, Registration, RunId, SessionId};
use infer_identity::{Credentials, fingerprint, peer_fingerprint, random};
use infer_protocol::cluster::v1::{
    cluster_service_server::{ClusterService, ClusterServiceServer},
    *,
};
use infer_storage::postgres::Store;
use serde_json::{Value, json};
use std::{
    collections::BTreeMap,
    env,
    path::PathBuf,
    pin::Pin,
    sync::Arc,
    time::{Duration, Instant},
};
use tokio::{
    sync::{Mutex, mpsc, watch},
    time::timeout,
};
use tokio_stream::wrappers::ReceiverStream;
use tonic::{
    Request, Response, Status, Streaming,
    transport::{Certificate, Identity, Server, ServerTlsConfig},
};

struct Group {
    registry: Registry,
    leases: BTreeMap<NodeId, (Gateway, Lease)>,
    plan: Option<Plan>,
    recorded: Option<String>,
    model: ModelStages,
}
impl Group {
    fn reconcile(&mut self) {
        let now = Instant::now();
        if let Some(plan) = &mut self.plan {
            plan.reconcile(&self.registry, now);
        }
        self.model.reconcile(&self.registry, now);
    }
    async fn admin(
        &mut self,
        input: &str,
        db: &Store,
        profiles: Option<&Profiles>,
    ) -> anyhow::Result<Value> {
        self.reconcile();
        let mut bytes = self
            .plan
            .as_ref()
            .filter(|p| !p.done())
            .map_or(8192, Plan::bytes);
        match input.split_whitespace().collect::<Vec<_>>().as_slice() {
            ["nodes"] => {}
            args @ [
                "model-prepare" | "model-start" | "model-cancel" | "model-status",
                ..,
            ] => {
                return self.model.admin(
                    args,
                    &self.registry,
                    self.plan.as_ref().is_some_and(|p| !p.done()),
                );
            }
            command @ (["plan", _, ..]
            | ["matmul", _, _, _]
            | ["reduce" | "allreduce", _, _, _, ..]) => {
                anyhow::ensure!(
                    self.plan.as_ref().is_none_or(Plan::done) && !self.model.active(),
                    "reservation active"
                );
                if let Some(outcome) = self.plan.as_ref().and_then(Plan::terminal) {
                    anyhow::ensure!(
                        self.recorded.as_ref() == Some(&outcome.id),
                        "previous result pending"
                    );
                }
                let plan = match command {
                    [op, hub, addr, peers @ ..] if *op != "plan" => {
                        use infer_coordinator::Mode;
                        let mode = match *op {
                            "reduce" => Mode::Reduce,
                            "allreduce" => Mode::AllReduce,
                            _ => Mode::Gather,
                        };
                        Plan::collective(&self.registry, hub, addr, peers, mode, profiles)?
                    }
                    ["plan", size, args @ ..] => Plan::new(&self.registry, size.parse()?, args)?,
                    _ => unreachable!(),
                };
                bytes = plan.bytes();
                // Publish only after membership and the recovery marker are durable.
                if let Some(outcome) = plan.outcome() {
                    db.save_run(self.registry.epoch.get() as i64, &outcome)
                        .await?;
                }
                self.plan = Some(plan);
            }
            ["start", id] => self
                .plan
                .as_mut()
                .ok_or_else(|| anyhow::anyhow!("no plan"))?
                .start(id)?,
            ["cancel", id] => self
                .plan
                .as_mut()
                .ok_or_else(|| anyhow::anyhow!("no plan"))?
                .cancel(id)?,
            _ => anyhow::bail!("expected nodes, plan, matmul, reduce, allreduce, start or cancel"),
        }
        let now = Instant::now();
        let selection = infer_scheduler::select(&self.registry, bytes, now)?;
        let nodes=self.registry.nodes.iter().map(|(id,m)|json!({
            "id":hex::encode(id.as_bytes()),"state":format!("{:?}",m.state(now)),
            "threads":m.threads,"backends":m.backends,"available_bytes":m.budget.available_bytes,
            "limit_bytes":m.budget.user_limit_bytes,"usable_bytes":m.budget.usable_bytes(),
            "battery_percent":m.sensors.battery_percent,"charging":m.sensors.charging,
            "temperature_millicelsius":m.sensors.temperature_millicelsius,
            "excluded":selection.excluded.get(id)
        })).collect::<Vec<_>>();
        Ok(
            json!({"epoch":self.registry.epoch.get(),"nodes":nodes,"evaluated_bytes":bytes,"plan":self.plan.as_ref().map(Plan::status)}),
        )
    }
}

#[derive(Clone)]
struct Service {
    db: Store,
    gateway: Gateway,
    leader: Lease,
    epoch: u64,
    ready: watch::Receiver<Ready>,
    group: Arc<Mutex<Group>>,
    registration: Arc<Mutex<()>>,
    stage_root: PathBuf,
}
fn peer<T>(request: &Request<T>) -> Result<String, Status> {
    let certs = request.peer_certs().ok_or_else(denied)?;
    Ok(peer_fingerprint(certs.first().ok_or_else(denied)?.as_ref()))
}
fn denied() -> Status {
    Status::unauthenticated("invalid worker credentials")
}
fn stale() -> Status {
    Status::failed_precondition("stale session or sequence")
}
fn offline() -> Status {
    Status::unavailable("leadership or storage unavailable")
}
impl Service {
    fn check(&self) -> Result<(), Status> {
        if self
            .ready
            .borrow()
            .is_some_and(|(epoch, at)| epoch as u64 == self.epoch && at.elapsed() < CHECK_WINDOW)
        {
            Ok(())
        } else {
            Err(offline())
        }
    }
    async fn authorize(&self, fp: &str) -> Result<NodeId, Status> {
        self.check()?;
        let id = self
            .db
            .active_node(fp)
            .await
            .map_err(|_| offline())?
            .ok_or_else(denied)?;
        NodeId::try_from(hex::decode(id).map_err(|_| denied())?.as_slice()).map_err(|_| denied())
    }
    async fn pulse(&self, node: NodeId, fp: &str, p: Pulse) -> Result<Ack, Status> {
        if self.authorize(fp).await? != node {
            return Err(denied());
        }
        let session = SessionId::try_from(p.session_id.as_slice()).map_err(|_| stale())?;
        if p.report.as_ref().is_some_and(|r| r.seq != p.seq) {
            return Err(stale());
        }
        let budget = p.budget.as_ref().ok_or_else(stale)?.into();
        let health = p.health.unwrap_or_default();
        let sensors = Sensors {
            battery_percent: health.battery_percent,
            charging: health.charging,
            temperature_millicelsius: health.temperature_millicelsius,
        };
        let (gw, lease) = {
            let g = self.group.lock().await;
            let m = g.registry.nodes.get(&node).ok_or_else(stale)?;
            if m.session != session {
                return Err(Status::already_exists("session superseded"));
            }
            if fp != m.fingerprint || p.epoch != self.epoch || !m.accepts(p.seq, Instant::now()) {
                return Err(stale());
            }
            g.leases.get(&node).ok_or_else(stale)?.clone()
        };
        gw.renew(&lease).await.map_err(|_| stale())?;
        let mut g = self.group.lock().await;
        self.check()?;
        g.registry
            .pulse(node, session, p.seq, budget, sensors, Instant::now())
            .map_err(|_| stale())?;
        g.reconcile();
        let command = g
            .plan
            .as_mut()
            .and_then(|plan| plan.advance(node, session, self.epoch, p.report.as_ref()));
        Ok(Ack {
            ack_seq: p.seq,
            epoch: self.epoch,
            command,
            report_seq: p.report.map(|r| r.seq),
            model_stage: g.model.advance(node, session, p.model_stage.as_ref()),
        })
    }
}
#[tonic::async_trait]
impl ClusterService for Service {
    type HeartbeatStream = ReceiverStream<Result<Ack, Status>>;
    type ModelStageArtifactStream =
        Pin<Box<dyn tokio_stream::Stream<Item = Result<ModelStageChunk, Status>> + Send>>;
    async fn model_stage_artifact(
        &self,
        request: Request<ModelStageArtifactRequest>,
    ) -> Result<Response<Self::ModelStageArtifactStream>, Status> {
        use tokio::io::AsyncReadExt;

        let node = self.authorize(&peer(&request)?).await?;
        let req = request.into_inner();
        let session = SessionId::try_from(req.session_id.as_slice()).map_err(|_| stale())?;
        let run = RunId::try_from(req.run_id.as_slice())
            .map_err(|_| Status::invalid_argument("invalid model run"))?;
        let kind = ModelStageFile::try_from(req.file)
            .map_err(|_| Status::invalid_argument("invalid model artifact"))?;
        let (rank, budget, permit) = {
            let g = self.group.lock().await;
            let stage = g
                .model
                .artifact(&g.registry, node, session, run)
                .ok_or_else(denied)?;
            let permit = stage
                .stream
                .clone()
                .try_acquire_owned()
                .map_err(|_| Status::resource_exhausted("model artifact stream active"))?;
            (stage.command.rank, stage.command.budget_bytes, permit)
        };
        let (name, limit) = match kind {
            ModelStageFile::Plan => ("plan.json".to_owned(), 4 << 20),
            ModelStageFile::Identity => (format!("{rank}.pem"), 32 << 10),
            ModelStageFile::Weights => (format!("{rank}.bin"), budget),
            ModelStageFile::Unspecified => {
                return Err(Status::invalid_argument("invalid model artifact"));
            }
        };
        let path = self
            .stage_root
            .join(hex::encode(run.as_bytes()))
            .join(rank.to_string())
            .join(name);
        let metadata = tokio::fs::symlink_metadata(&path)
            .await
            .map_err(|_| Status::not_found("model artifact not staged"))?;
        if !metadata.is_file() || !(1..=limit).contains(&metadata.len()) {
            return Err(Status::failed_precondition(
                "invalid model artifact size or type",
            ));
        }
        let mut file = tokio::fs::File::open(path)
            .await
            .map_err(|_| Status::not_found("model artifact not staged"))?;
        let service = self.clone();
        let stream = async_stream::try_stream! {
            let _permit = permit;
            let mut remaining = metadata.len();
            while remaining != 0 {
                service.check()?;
                let admitted = {
                    let g = service.group.lock().await;
                    g.model.artifact(&g.registry, node, session, run).is_some()
                };
                if !admitted {
                    Err(denied())?;
                }
                let mut data = vec![0; remaining.min(256 * 1024) as usize];
                file.read_exact(&mut data).await
                    .map_err(|_| Status::data_loss("model artifact read failed"))?;
                remaining -= data.len() as u64;
                yield ModelStageChunk { data };
            }
        };
        Ok(Response::new(Box::pin(stream)))
    }
    async fn register(
        &self,
        request: Request<RegisterRequest>,
    ) -> Result<Response<RegisterResponse>, Status> {
        let fp = peer(&request)?;
        let req = request.into_inner();
        let registration = Registration::try_from(&req)
            .map_err(|_| Status::invalid_argument("invalid registration"))?;
        let _guard = self.registration.lock().await;
        let node = self.authorize(&fp).await?;
        if registration.node_id != node {
            return Err(denied());
        }
        let backends = req.capabilities.unwrap_or_default().backends;
        if backends.len() > 16 || backends.iter().any(|s| s.len() > 32) {
            return Err(Status::invalid_argument("invalid backends"));
        }
        let token = random::<16>().map_err(|_| offline())?;
        let session_id = hex::decode(&token).map_err(|_| offline())?;
        let session = SessionId::try_from(session_id.as_slice()).map_err(|_| offline())?;
        let lease = self
            .gateway
            .join(&self.leader, &hex::encode(node.as_bytes()), &token)
            .await
            .map_err(|_| offline())?;
        let mut g = self.group.lock().await;
        self.check()?;
        g.registry
            .register(registration, session, fp, backends, Instant::now());
        g.leases.insert(node, lease);
        g.reconcile();
        Ok(Response::new(RegisterResponse {
            session_id,
            epoch: self.epoch,
            heartbeat_ms: INTERVAL_MS,
            lease_ms: LEASE_MS,
        }))
    }
    async fn heartbeat(
        &self,
        request: Request<Streaming<Pulse>>,
    ) -> Result<Response<Self::HeartbeatStream>, Status> {
        let fp = peer(&request)?;
        let node = self.authorize(&fp).await?;
        let mut input = request.into_inner();
        let (tx, rx) = mpsc::channel(1);
        let service = self.clone();
        tokio::spawn(async move {
            while let Ok(Ok(Some(p))) =
                timeout(Duration::from_millis(LEASE_MS.into()), input.message()).await
            {
                let reply = service.pulse(node, &fp, p).await;
                let failed = reply.is_err();
                if tx.send(reply).await.is_err() || failed {
                    break;
                }
            }
        });
        Ok(Response::new(ReceiverStream::new(rx)))
    }
    async fn get_topology(
        &self,
        request: Request<TopologyRequest>,
    ) -> Result<Response<Topology>, Status> {
        self.authorize(&peer(&request)?).await?;
        let g = self.group.lock().await;
        let now = Instant::now();
        let nodes = g
            .registry
            .nodes
            .iter()
            .map(|(id, m)| {
                use infer_cluster::State as S;
                let state = match m.state(now) {
                    S::Ready => State::Ready,
                    S::Registered => State::Registered,
                    S::Offline => State::Offline,
                    S::Revoked => State::Revoked,
                    S::Suspect => State::Suspect,
                };
                Node {
                    node_id: id.as_bytes().to_vec(),
                    state: state as i32,
                    exclusion_reason: infer_scheduler::exclusion(m, 8192, now).unwrap_or_default(),
                    budget: Some(Budget {
                        available_bytes: m.budget.available_bytes,
                        user_limit_bytes: m.budget.user_limit_bytes,
                        reserve_bytes: m.budget.reserve_bytes,
                    }),
                }
            })
            .collect();
        Ok(Response::new(Topology {
            nodes,
            revision: g.registry.revision,
        }))
    }
}

impl Service {
    async fn persist(&self) -> super::Result<()> {
        let outcome = {
            let g = self.group.lock().await;
            let Some(o) = g.plan.as_ref().and_then(Plan::terminal) else {
                return Ok(());
            };
            if g.recorded.as_ref() == Some(&o.id) {
                return Ok(());
            }
            o
        };
        self.db.save_run(self.epoch as i64, &outcome).await?;
        let mut group = self.group.lock().await;
        if group
            .plan
            .as_ref()
            .and_then(Plan::terminal)
            .is_some_and(|current| current.id == outcome.id)
        {
            group.recorded = Some(outcome.id);
        }
        Ok(())
    }
    async fn recheck(&self) -> super::Result<()> {
        // Invalidate even a silent stream when credentials change.
        loop {
            tokio::time::sleep(Duration::from_secs(1)).await;
            let nodes = self
                .group
                .lock()
                .await
                .registry
                .nodes
                .iter()
                .filter(|(_, m)| {
                    !matches!(
                        m.state(Instant::now()),
                        infer_cluster::State::Revoked | infer_cluster::State::Offline
                    )
                })
                .map(|(id, m)| (*id, m.fingerprint.clone()))
                .collect::<Vec<_>>();
            for (id, fp) in nodes {
                if self.db.active_node(&fp).await?.is_none() {
                    self.group.lock().await.registry.revoke(id, &fp);
                }
            }
            self.group.lock().await.reconcile();
            self.persist().await?;
        }
    }
    async fn admin(
        &self,
        listener: tokio::net::UnixListener,
        profile_path: PathBuf,
    ) -> super::Result<()> {
        use tokio::io::{AsyncReadExt, AsyncWriteExt};
        loop {
            let (mut stream, _) = listener.accept().await?;
            let request = async {
                let mut input = String::new();
                (&mut stream).take(257).read_to_string(&mut input).await?;
                let result = if input.len() > 256 || self.check().is_err() {
                    json!({"error":"unavailable"})
                } else {
                    if self.persist().await.is_err() {
                        return Err(std::io::Error::other("result unavailable"));
                    }
                    let (cmd, profiles) = if input.starts_with("weighted-reduce ")
                        || input.starts_with("weighted-allreduce ")
                    {
                        match Profiles::load(&profile_path).await {
                            Ok(p) => (&input["weighted-".len()..], Some(p)),
                            Err(e) => {
                                return stream
                                    .write_all(
                                        json!({"error":format!("{e:#}")}).to_string().as_bytes(),
                                    )
                                    .await;
                            }
                        }
                    } else {
                        (input.as_str(), None)
                    };
                    let data = self
                        .group
                        .lock()
                        .await
                        .admin(cmd, &self.db, profiles.as_ref())
                        .await
                        .unwrap_or_else(|e| json!({"error":e.to_string()}));
                    if self.persist().await.is_err() {
                        return Err(std::io::Error::other("result unavailable"));
                    }
                    data
                };
                stream.write_all(result.to_string().as_bytes()).await
            };
            let _ = timeout(Duration::from_secs(2), request).await;
        }
    }
}

pub async fn run(
    db: &Store,
    gw: &Gateway,
    leader: &Lease,
    epoch: i64,
    rx: watch::Receiver<Ready>,
) -> super::Result<()> {
    use std::os::unix::fs::{FileTypeExt, PermissionsExt};
    let Ok(addr) = env::var("C2_GRPC_ADDR") else {
        return std::future::pending().await;
    };
    let dir = PathBuf::from(env::var_os("C2_DATA_DIR").unwrap_or_else(|| "var".into()));
    std::fs::create_dir_all(&dir)?;
    let ca = Credentials::authority(&dir.join("ca.pem"))?;
    if !db.pin_authority(&fingerprint(&ca.cert)?).await? {
        return Err("unrecognized cluster authority".into());
    }
    let (cert, key) = ca.server_leaf()?;
    let tls = ServerTlsConfig::new()
        .identity(Identity::from_pem(cert, key))
        .client_ca_root(Certificate::from_pem(ca.cert.to_pem()?));
    let service = Service {
        db: db.clone(),
        gateway: gw.clone(),
        leader: leader.clone(),
        epoch: epoch as u64,
        ready: rx,
        registration: Default::default(),
        stage_root: dir.join("model-runs"),
        group: Arc::new(Mutex::new(Group {
            registry: Registry::new(Epoch::new(epoch as u64)?),
            leases: BTreeMap::new(),
            plan: None,
            recorded: None,
            model: ModelStages::default(),
        })),
    };
    let socket = dir.join("control.sock");
    if socket
        .symlink_metadata()
        .is_ok_and(|m| m.file_type().is_socket())
    {
        if tokio::net::UnixStream::connect(&socket).await.is_ok() {
            return Err("active control socket".into());
        }
        std::fs::remove_file(&socket)?;
    }
    let admin = tokio::net::UnixListener::bind(&socket)?;
    std::fs::set_permissions(&socket, std::fs::Permissions::from_mode(0o600))?;
    let listener = tokio::net::TcpListener::bind(addr.parse::<std::net::SocketAddr>()?).await?;
    let grpc = Server::builder()
        .tls_config(tls)?
        .add_service(ClusterServiceServer::new(service.clone()).max_decoding_message_size(65536))
        .serve_with_incoming(tokio_stream::wrappers::TcpListenerStream::new(listener));
    tokio::select! {
        r=grpc=>Ok(r?),
        r=service.admin(admin,dir.join("partition.json"))=>r,
        r=service.recheck()=>r,
    }
}
