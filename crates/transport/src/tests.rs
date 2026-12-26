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
            epoch: Epoch::new(4).unwrap(),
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
    (channels, pool)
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
