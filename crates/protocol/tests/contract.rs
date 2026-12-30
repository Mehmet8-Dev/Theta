use infer_core::{Epoch, Error, MAX_PAYLOAD_BYTES, Registration};
use infer_protocol::{cluster::v1::*, validate_prepare, worker::v1::Prepare};
use prost::Message;
use prost_types::FileDescriptorSet;

fn register() -> RegisterRequest {
    RegisterRequest {
        protocol_major: 1,
        node_id: vec![1; 16],
        boot_id: vec![2; 16],
        capabilities: Some(Capabilities {
            cpu_threads: 4,
            backends: vec!["cpu".into()],
            budget: Some(Budget {
                available_bytes: 64 << 20,
                user_limit_bytes: 32 << 20,
                reserve_bytes: 4 << 20,
            }),
        }),
    }
}

#[test]
fn registration_roundtrip_and_limits() {
    let raw = register().encode_to_vec();
    let wire = RegisterRequest::decode(raw.as_slice()).unwrap();
    assert_eq!(wire, register());
    let reg = Registration::try_from(&wire).unwrap();
    assert_eq!(reg.budget.usable_bytes(), 28 << 20);
    assert_eq!(reg.node_id.as_bytes(), &[1; 16]);
    assert_eq!(reg.cpu_threads, 4);
    assert_eq!(Health::default().battery_percent, None);
}

#[test]
fn unsupported_version_checked_before_fields() {
    for major in [0, 2, u32::MAX] {
        let req = RegisterRequest {
            protocol_major: major,
            ..Default::default()
        };
        assert_eq!(Registration::try_from(&req), Err(Error::Version));
    }
    for id in [vec![0; 16], vec![1; 15], vec![1; 17]] {
        assert_eq!(
            Registration::try_from(&RegisterRequest {
                node_id: id,
                ..register()
            }),
            Err(Error::InvalidId)
        );
    }
}
#[test]
fn validate_transfer_before_admission() {
    let worker = Registration::try_from(&register()).unwrap();
    let epoch = Epoch::new(4).unwrap();
    let plan = Prepare {
        run_id: vec![9; 16],
        epoch: 4,
        plan_hash: vec![7; 32],
        rank: 0,
        peers: vec![vec![1; 16], vec![2; 16]],
        payload_bytes: 8192,
        timeout_ms: 5000,
        ..Default::default()
    };
    let check = |req: &Prepare| validate_prepare(req, worker.node_id, epoch, worker.budget);
    assert_eq!(check(&plan).unwrap().payload_bytes, 8192);
    for epoch in [0, 3, 5] {
        assert_eq!(
            check(&Prepare {
                epoch,
                ..plan.clone()
            }),
            Err(Error::Stale)
        );
    }
    for payload_bytes in [0, MAX_PAYLOAD_BYTES + 1, u64::MAX] {
        assert_eq!(
            check(&Prepare {
                payload_bytes,
                ..plan.clone()
            }),
            Err(Error::BadFrame)
        );
    }
    assert!(
        check(&Prepare {
            payload_bytes: MAX_PAYLOAD_BYTES,
            ..plan.clone()
        })
        .is_ok()
    );
    assert_eq!(
        check(&Prepare {
            rank: 1,
            ..plan.clone()
        }),
        Err(Error::Unauthorized)
    );
    assert_eq!(
        check(&Prepare {
            peers: vec![vec![1; 16]; 2],
            ..plan.clone()
        }),
        Err(Error::InvalidPlan)
    );
    let exhausted = infer_core::Budget {
        reserve_bytes: u64::MAX,
        ..worker.budget
    };
    assert_eq!(
        validate_prepare(&plan, worker.node_id, epoch, exhausted),
        Err(Error::Budget)
    );
}

#[test]
fn v1_wire_schema_is_frozen() {
    let expected = FileDescriptorSet::decode(&include_bytes!("v1.baseline.bin")[..]).unwrap();
    let actual =
        FileDescriptorSet::decode(tonic::include_file_descriptor_set!("v1").as_slice()).unwrap();
    assert_eq!(
        expected, actual,
        "Schema changed. Review field numbers, reserved names and RPC compatibility."
    );
    let mut reused = actual.clone();
    let field = &mut reused.file[0].message_type[0].field[0];
    field.name = Some("unrelated_field".into());
    assert_ne!(expected, reused);
}

// Exercise the generated client and server over ephemeral loopback, with no external services.
mod loopback {
    use super::*;
    use cluster_service_client::ClusterServiceClient;
    use cluster_service_server::{ClusterService, ClusterServiceServer};
    use tokio_stream::wrappers::{ReceiverStream, TcpListenerStream};
    use tonic::{Request, Response, Status, Streaming};
    struct FakeCluster;
    #[tonic::async_trait]
    impl ClusterService for FakeCluster {
        type HeartbeatStream = ReceiverStream<Result<Ack, Status>>;
        type ModelStageArtifactStream = ReceiverStream<Result<ModelStageChunk, Status>>;
        async fn model_stage_artifact(
            &self,
            _: Request<ModelStageArtifactRequest>,
        ) -> Result<Response<Self::ModelStageArtifactStream>, Status> {
            Err(Status::unimplemented("no model stages"))
        }
        async fn register(
            &self,
            request: Request<RegisterRequest>,
        ) -> Result<Response<RegisterResponse>, Status> {
            Registration::try_from(request.get_ref())
                .map_err(|e| Status::invalid_argument(e.to_string()))?;
            Ok(Response::new(RegisterResponse {
                session_id: vec![7; 16],
                epoch: 4,
                heartbeat_ms: 2000,
                lease_ms: 10000,
            }))
        }
        async fn heartbeat(
            &self,
            request: Request<Streaming<Pulse>>,
        ) -> Result<Response<Self::HeartbeatStream>, Status> {
            let mut input = request.into_inner();
            let (tx, rx) = tokio::sync::mpsc::channel(2);
            tokio::spawn(async move {
                while let Ok(Some(pulse)) = input.message().await {
                    let ack = Ack {
                        ack_seq: pulse.seq,
                        epoch: pulse.epoch,
                        ..Default::default()
                    };
                    if tx.send(Ok(ack)).await.is_err() {
                        break;
                    }
                }
            });
            Ok(Response::new(ReceiverStream::new(rx)))
        }
        async fn get_topology(
            &self,
            _: Request<TopologyRequest>,
        ) -> Result<Response<Topology>, Status> {
            Ok(Response::new(Topology::default()))
        }
    }
    #[tokio::test]
    async fn register_and_stream_heartbeat() {
        let socket = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let addr = socket.local_addr().unwrap();
        let server = tokio::spawn(
            tonic::transport::Server::builder()
                .add_service(ClusterServiceServer::new(FakeCluster))
                .serve_with_incoming(TcpListenerStream::new(socket)),
        );
        tokio::time::timeout(std::time::Duration::from_secs(5), async {
            let mut client = ClusterServiceClient::connect(format!("http://{addr}"))
                .await
                .unwrap();
            assert_eq!(
                client
                    .register(RegisterRequest::default())
                    .await
                    .unwrap_err()
                    .code(),
                tonic::Code::InvalidArgument
            );
            let session = client.register(register()).await.unwrap().into_inner();
            let pulses = (1..=2).map(move |seq| Pulse {
                session_id: session.session_id.clone(),
                seq,
                epoch: session.epoch,
                ..Default::default()
            });
            let mut stream = client
                .heartbeat(tokio_stream::iter(pulses))
                .await
                .unwrap()
                .into_inner();
            for seq in 1..=2 {
                assert_eq!(stream.message().await.unwrap().unwrap().ack_seq, seq);
            }
            assert!(stream.message().await.unwrap().is_none());
        })
        .await
        .unwrap();
        server.abort();
    }
}
