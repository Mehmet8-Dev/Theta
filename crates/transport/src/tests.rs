use super::*;
use infer_core::{Epoch, NodeId, RunId};
use rcgen::{BasicConstraints, CertificateParams, ExtendedKeyUsagePurpose, IsCa, KeyPair};

pub(super) fn cluster(n: usize, size: u64, rounds: u32) -> (Vec<Channel>, Pool) {
    cluster_bound(n, size, rounds, None)
}

fn cluster_bound(
    n: usize,
    size: u64,
    rounds: u32,
    client: Option<std::net::Ipv4Addr>,
) -> (Vec<Channel>, Pool) {
    let (channels, _, pool) = cluster_credentials(n, size, rounds, client, 4);
    (channels, pool)
}

pub(super) fn cluster_credentials(
    n: usize,
    size: u64,
    rounds: u32,
    client: Option<std::net::Ipv4Addr>,
    epoch: u64,
) -> (Vec<Channel>, Vec<String>, Pool) {
    let mut ca = CertificateParams::default();
    ca.is_ca = IsCa::Ca(BasicConstraints::Unconstrained);
    let root = KeyPair::generate().unwrap();
    let ca = ca.self_signed(&root).unwrap();
    let mut pins = vec![];
    let mut bundles = vec![];
    for i in 0..n {
        let private = KeyPair::generate().unwrap();
        let mut leaf = CertificateParams::new(vec!["worker.infer".into()]).unwrap();
        leaf.distinguished_name
            .push(rcgen::DnType::CommonName, format!("node-{i}"));
        leaf.extended_key_usages = vec![
            ExtendedKeyUsagePurpose::ClientAuth,
            ExtendedKeyUsagePurpose::ServerAuth,
        ];
        let cert = leaf.signed_by(&private, &ca, &root).unwrap();
        pins.push(Sha256::digest(cert.der()).to_vec());
        bundles.push(format!(
            "{}{}{}",
            private.serialize_pem(),
            cert.pem(),
            ca.pem()
        ));
    }
    let mut channels = vec![];
    let pool = Pool::new(2 * (n - 1) as u64 * size);
    let mut hub = "127.0.0.1:0".parse().unwrap();
    for (i, pem) in bundles.iter().enumerate() {
        let p = TransferPlan {
            run_id: RunId::try_from(&[8; 16][..]).unwrap(),
            epoch: Epoch::new(epoch).unwrap(),
            rank: i as u32,
            plan_hash: [2; 32],
            peers: (1..=n)
                .map(|k| NodeId::try_from(&[k as u8; 16][..]).unwrap())
                .collect(),
            payload_bytes: size,
            timeout_ms: 30000,
        };
        let channel = Channel::prepare_bound(
            p,
            Route {
                hub,
                pins: pins.clone(),
                rounds,
            },
            pem.as_bytes(),
            &pool,
            client,
        )
        .unwrap();
        if i == 0 {
            hub = channel.endpoint.local_addr().unwrap();
        }
        channels.push(channel);
    }
    (channels, bundles, pool)
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn loopback_star_reuses_connections() {
    for (n, bytes) in [(3, 8192), (2, 16 << 20)] {
        let (channels, pool) = cluster(n, bytes, 2);
        let results = try_join_all(channels.into_iter().map(|c| c.run(Duration::from_secs(30))))
            .await
            .unwrap();
        assert_eq!(results[0].len(), 2);
        assert_eq!(pool.available(), 2 * (n - 1) * bytes as usize);
    }
}

#[tokio::test]
async fn cancellation_and_timeout_release_all_budget() {
    let (mut channels, pool) = cluster(2, 8192, 1);
    assert_eq!(pool.available(), 0);
    assert!(pool.reserve(1).is_err());
    let pending = tokio::spawn(channels.pop().unwrap().run(Duration::from_secs(5)));
    tokio::task::yield_now().await;
    pending.abort();
    let _ = pending.await;
    assert_eq!(pool.available(), 8192);
    let task = channels.pop().unwrap().run(Duration::from_millis(50));
    assert!(task.await.is_err());
    assert_eq!(pool.available(), 16384);
}

#[tokio::test]
async fn wrong_pin_is_rejected_despite_shared_ca() {
    let (mut channels, _) = cluster(2, 8192, 1);
    channels[1].route.pins[0] = vec![0; 32];
    let result = try_join_all(channels.into_iter().map(|c| c.run(Duration::from_secs(3)))).await;
    assert!(result.is_err());
}

#[tokio::test]
async fn matrix_frame_binds_step_shape_and_finite_values() {
    let (mut channels, _) = cluster(2, 128, 1);
    let (hub, peer) = tokio::try_join!(
        channels.remove(0).matrix_link(),
        channels.remove(0).matrix_link()
    )
    .unwrap();
    assert!(hub.send(1, [4, 9], &[0.; 36]).await.is_err());
    assert!(hub.send(1, [1, 1], &[f32::NAN]).await.is_err());
    for (step, shape) in [(2, [4, 8]), (1, [8, 4])] {
        hub.send(1, [4, 8], &[0.; 32]).await.unwrap();
        assert!(peer.receive_from(0, step, shape).await.is_err());
    }
}

#[cfg(target_os = "linux")]
#[tokio::test]
async fn explicit_client_address_reaches_hub() {
    let client = std::net::Ipv4Addr::new(127, 0, 0, 2);
    let (mut channels, _) = cluster_bound(2, 8192, 1, Some(client));
    let (hub, leaf) = tokio::try_join!(
        channels.remove(0).matrix_link(),
        channels.remove(0).matrix_link()
    )
    .unwrap();
    hub.check_peer(1, client.into()).unwrap();
    leaf.check_peer(0, std::net::Ipv4Addr::LOCALHOST.into())
        .unwrap();
    assert!(
        hub.check_peer(1, std::net::Ipv4Addr::LOCALHOST.into())
            .is_err()
    );
}

#[tokio::test]
async fn different_manifests_cannot_pair() {
    let (mut nodes, _) = cluster(2, 256, 1);
    nodes[1].plan.plan_hash[0] ^= 1;
    let outcome = tokio::try_join!(nodes.remove(0).matrix_link(), nodes.remove(0).matrix_link());
    assert!(outcome.is_err());
}

#[tokio::test]
async fn stalled_data_lane_does_not_block_control_and_partial_abort_is_terminal() -> Result<()> {
    let (mut nodes, _) = cluster(2, 1024, 1);
    let peer = nodes.pop().unwrap();
    let hub = nodes.pop().unwrap();
    let (mut connections, leaf) = tokio::try_join!(
        hub.endpoint.accept(&hub.plan, &hub.route, 1),
        peer.endpoint
            .connect(peer.route.hub, &peer.plan, &peer.route, 0)
    )?;
    let root = connections.remove(&1).unwrap();
    let mut data = root.send(0).await?;
    data.write_all(&[9; 64]).await?;
    let mut incoming = leaf.recv(0).await?;
    let mut first = [0; 1];
    incoming.read_exact(&mut first).await?;
    assert_eq!(first, [9]);
    let mut ctrl = root.send(1).await?;
    ctrl.block(b"ctrl", b"cancel", true).await?;
    let mut rx = leaf.recv(1).await?;
    assert_eq!(rx.read_to_end(10).await?, b"ctrlcancel");
    drop(rx);
    drop(incoming);
    assert!(leaf.recv(1).await.is_err());
    drop(data);
    drop(ctrl);
    assert!(root.send(0).await.is_err());
    Ok(())
}

#[tokio::test]
async fn bound_listener_per_subnet_handles_concurrent_pairs() -> Result<()> {
    let (mut nodes, _) = cluster(3, 256, 1);
    let mut root = nodes.remove(0);
    let first = nodes.remove(0);
    let mut second = nodes.remove(0);
    let ip = std::net::Ipv4Addr::new(127, 0, 0, 2);
    root.route.hub = root.endpoint.local_addr()?;
    assert!(root.add_tether(ip).is_err());
    root.endpoint
        .add_listener(SocketAddr::new(ip.into(), root.route.hub.port()))?;
    second.route.hub.set_ip(ip.into());
    let (root, a, b) = tokio::try_join!(
        root.matrix_link(),
        first.matrix_link(),
        second.matrix_link()
    )?;
    assert_eq!(root.peer_path(2)?.local, Some(ip.into()));
    let (r, x, y) = tokio::try_join!(
        root.agree_token(1, Some(4), 7),
        a.agree_token(1, None, 7),
        b.agree_token(1, None, 7)
    )?;
    assert_eq!([r, x, y], [4; 3]);
    let scopes = [[1, 3], [2, 6]];
    let (r, x, y) = tokio::try_join!(
        root.agree_window(2, &scopes, Some(vec![1, 2]), 7),
        a.agree_window(2, &scopes, None, 7),
        b.agree_window(2, &scopes, None, 7)
    )?;
    assert_eq!(r, x);
    assert_eq!(r, y);
    Ok(())
}
