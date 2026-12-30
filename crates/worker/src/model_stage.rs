//! Run a single admitted model rank for the lifetime of a C2 session.
use anyhow::{Context, Result, ensure};
use infer_core::RunId;
use infer_protocol::cluster::v1::{
    ModelStageAction, ModelStageArtifactRequest, ModelStageCommand, ModelStageFile,
    ModelStageReport, ModelStageState as State, cluster_service_client::ClusterServiceClient,
};
use sha2::{Digest, Sha256};
use std::{
    path::{Path, PathBuf},
    process::Stdio,
    sync::{
        Arc,
        atomic::{AtomicI32, Ordering},
    },
    time::Duration,
};
use tokio::{io::AsyncWriteExt, sync::oneshot, task::JoinSet, time::timeout};
use tonic::transport::Channel;

#[derive(serde::Deserialize)]
struct TransportPlan {
    #[serde(default)]
    rdma_ports: Vec<String>,
    #[serde(default)]
    rdma_edges: Vec<[(usize, String); 2]>,
    #[serde(default)]
    rdma_direct: bool,
}

impl TransportPlan {
    fn requests_rdma(&self) -> bool {
        self.rdma_direct || !self.rdma_ports.is_empty() || !self.rdma_edges.is_empty()
    }
}

struct Stage {
    id: RunId,
    state: Arc<AtomicI32>,
    start: Option<oneshot::Sender<()>>,
}

#[derive(Default)]
pub(super) struct ModelStage {
    stage: Option<Stage>,
    task: JoinSet<()>,
}

impl ModelStage {
    pub fn report(&self) -> Option<ModelStageReport> {
        self.stage.as_ref().map(|stage| ModelStageReport {
            run_id: stage.id.as_bytes().to_vec(),
            state: stage.state.load(Ordering::Acquire),
        })
    }

    pub fn active(&self) -> bool {
        self.report().is_some_and(|report| {
            matches!(
                State::try_from(report.state),
                Ok(State::Staging | State::Prepared | State::Running)
            )
        })
    }

    pub async fn command(
        &mut self,
        command: ModelStageCommand,
        executable: Option<&Path>,
        client: &ClusterServiceClient<Channel>,
        session: &[u8],
        usable_bytes: u64,
    ) -> Result<()> {
        let id = RunId::try_from(command.run_id.as_slice())?;
        match ModelStageAction::try_from(command.action)? {
            ModelStageAction::Prepare => {
                if self.stage.as_ref().is_some_and(|stage| stage.id == id) {
                    return Ok(());
                }
                ensure!(!self.active(), "another model stage is active");
                // Join the old process task before opening another rank directory.
                self.task.shutdown().await;
                let (start, wait) = oneshot::channel();
                let state = Arc::new(AtomicI32::new(State::Failed as i32));
                self.stage = Some(Stage {
                    id,
                    state: state.clone(),
                    start: Some(start),
                });
                if let Some(executable) = executable.filter(|_| {
                    (1..=3).contains(&command.rank)
                        && command.manifest_sha256.len() == 32
                        && (1..=usable_bytes).contains(&command.budget_bytes)
                        && infer_protocol::model_stage_backend(&command.backend)
                }) {
                    state.store(State::Staging as i32, Ordering::Release);
                    let executable = executable.to_owned();
                    let client = client.clone();
                    let session = session.to_vec();
                    self.task.spawn(async move {
                        let result = run(executable, client, session, command, wait, &state).await;
                        state.store(
                            match result {
                                Ok(()) => State::Completed,
                                Err(error) => {
                                    eprintln!("C2 model stage failed: {error:#}");
                                    State::Failed
                                }
                            } as i32,
                            Ordering::Release,
                        );
                    });
                }
            }
            ModelStageAction::Start => {
                if let Some(stage) = self.stage.as_mut().filter(|stage| stage.id == id)
                    && let Some(start) = stage.start.take()
                {
                    if command.budget_bytes > usable_bytes {
                        self.task.shutdown().await;
                        stage.state.store(State::Failed as i32, Ordering::Release);
                    } else {
                        let _ = start.send(());
                    }
                }
            }
            ModelStageAction::Cancel => {
                if self.active() && self.stage.as_ref().is_some_and(|stage| stage.id != id) {
                    return Ok(());
                }
                self.task.shutdown().await;
                self.stage = Some(Stage {
                    id,
                    state: Arc::new(AtomicI32::new(State::Cancelled as i32)),
                    start: None,
                });
            }
            ModelStageAction::Unspecified => anyhow::bail!("invalid model stage command"),
        }
        Ok(())
    }
}

async fn run(
    executable: PathBuf,
    mut client: ClusterServiceClient<Channel>,
    session: Vec<u8>,
    command: ModelStageCommand,
    start: oneshot::Receiver<()>,
    state: &AtomicI32,
) -> Result<()> {
    let dir = tempfile::Builder::new()
        .prefix("theta-c2-rank-")
        .tempdir()?;
    let rank = command.rank;
    let plan = dir.path().join("plan.json");
    let digest = download(
        &mut client,
        &session,
        &command.run_id,
        ModelStageFile::Plan,
        &plan,
        4 << 20,
    )
    .await?;
    ensure!(
        digest.as_slice() == command.manifest_sha256,
        "model stage manifest differs from C2 assignment"
    );
    let transport: TransportPlan = serde_json::from_slice(&tokio::fs::read(&plan).await?)?;
    if transport.requests_rdma() {
        let status = timeout(
            Duration::from_secs(20),
            tokio::process::Command::new(&executable)
                .arg("admit-rdma")
                .arg(dir.path())
                .arg(rank.to_string())
                .arg(hex::encode(digest))
                .stdin(Stdio::null())
                .stdout(Stdio::null())
                .kill_on_drop(true)
                .status(),
        )
        .await
        .context("rank Thunderbolt admission timed out")??;
        ensure!(
            status.success(),
            "rank {rank} rejected its Thunderbolt plan"
        );
    }
    for (kind, suffix, limit) in [
        (ModelStageFile::Identity, "pem", 32 << 10),
        (ModelStageFile::Weights, "bin", command.budget_bytes),
    ] {
        download(
            &mut client,
            &session,
            &command.run_id,
            kind,
            &dir.path().join(format!("{rank}.{suffix}")),
            limit,
        )
        .await?;
    }
    state.store(State::Prepared as i32, Ordering::Release);
    timeout(Duration::from_secs(600), start)
        .await
        .context("model stage start expired")?
        .context("model stage cancelled before start")?;
    let mut child = tokio::process::Command::new(executable)
        .arg("serve")
        .arg(dir.path())
        .arg(rank.to_string())
        .arg(hex::encode(digest))
        .arg(command.backend)
        .arg(command.budget_bytes.to_string())
        .stdin(Stdio::null())
        .stdout(Stdio::null())
        .kill_on_drop(true)
        .spawn()?;
    state.store(State::Running as i32, Ordering::Release);
    ensure!(child.wait().await?.success(), "rank process failed");
    Ok(())
}

async fn download(
    client: &mut ClusterServiceClient<Channel>,
    session: &[u8],
    run: &[u8],
    kind: ModelStageFile,
    path: &Path,
    limit: u64,
) -> Result<[u8; 32]> {
    let request = ModelStageArtifactRequest {
        session_id: session.to_vec(),
        run_id: run.to_vec(),
        file: kind as i32,
    };
    let deadline = Duration::from_secs(45);
    let mut stream = timeout(deadline, client.model_stage_artifact(request))
        .await??
        .into_inner();
    let mut file = tokio::fs::OpenOptions::new()
        .create_new(true)
        .write(true)
        .open(path)
        .await?;
    let mut size = 0u64;
    let mut hash = Sha256::new();
    while let Some(chunk) = timeout(deadline, stream.message()).await?? {
        ensure!(
            !chunk.data.is_empty() && chunk.data.len() as u64 <= limit - size,
            "model stage artifact exceeds its budget"
        );
        size += chunk.data.len() as u64;
        if kind == ModelStageFile::Plan {
            hash.update(&chunk.data);
        }
        file.write_all(&chunk.data).await?;
    }
    ensure!(size > 0, "empty model stage artifact");
    file.flush().await?;
    Ok(hash.finalize().into())
}
