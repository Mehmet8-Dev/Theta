//! JNI v1: Android owns the key and lifecycle, Rust owns both network channels.
use anyhow::{Context, Result, ensure};
use base64::{Engine, engine::general_purpose::STANDARD};
use infer_core::{NodeId, TransferPlan};
use infer_protocol::cluster::v1::{Budget, Health};
use infer_transport::{Channel, Pool, Route};
use infer_worker::{Platform, Worker};
use jni::{
    JNIEnv, JavaVM,
    objects::{GlobalRef, JByteArray, JObject, JString, JValue},
    sys::jboolean,
};
use std::{
    sync::{Arc, Mutex, OnceLock},
    time::Duration,
};
use tokio_rustls::{
    TlsConnector,
    rustls::{
        self, SignatureAlgorithm, SignatureScheme,
        pki_types::CertificateDer,
        sign::{CertifiedKey, Signer, SigningKey},
    },
};

struct Bridge {
    vm: JavaVM,
    obj: GlobalRef,
}
impl Bridge {
    fn sign(&self, bytes: &[u8]) -> Result<Vec<u8>> {
        let mut env = self.vm.attach_current_thread()?;
        let data = env.byte_array_from_slice(bytes)?;
        let result = env
            .call_method(&self.obj, "sign", "([B)[B", &[JValue::Object(&data)])?
            .l()?;
        ensure!(!result.is_null(), "keystore rejected signature");
        Ok(env.convert_byte_array(JByteArray::from(result))?)
    }
    fn notify(&self, status: &str) -> Result<()> {
        let mut env = self.vm.attach_current_thread()?;
        let text = env.new_string(status)?;
        env.call_method(
            &self.obj,
            "event",
            "(Ljava/lang/String;)V",
            &[JValue::Object(&text)],
        )?;
        Ok(())
    }
    fn memory(&self) -> Option<u64> {
        let mut env = self.vm.attach_current_thread().ok()?;
        env.call_method(&self.obj, "available", "()J", &[])
            .ok()?
            .j()
            .ok()?
            .try_into()
            .ok()
    }
}

#[derive(Clone)]
struct Key(Arc<Bridge>);
impl std::fmt::Debug for Key {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str("AndroidKeystore")
    }
}
impl SigningKey for Key {
    fn choose_scheme(&self, offered: &[SignatureScheme]) -> Option<Box<dyn Signer>> {
        offered
            .contains(&self.scheme())
            .then(|| Box::new(self.clone()) as Box<dyn Signer>)
    }
    fn algorithm(&self) -> SignatureAlgorithm {
        SignatureAlgorithm::ECDSA
    }
}
impl Signer for Key {
    fn sign(&self, message: &[u8]) -> Result<Vec<u8>, rustls::Error> {
        self.0
            .sign(message)
            .map_err(|_| rustls::Error::General("Keystore unavailable".into()))
    }
    fn scheme(&self) -> SignatureScheme {
        SignatureScheme::ECDSA_NISTP256_SHA256
    }
}
#[derive(Debug)]
struct Identity(Arc<CertifiedKey>);
impl rustls::client::ResolvesClientCert for Identity {
    fn resolve(&self, _: &[&[u8]], schemes: &[SignatureScheme]) -> Option<Arc<CertifiedKey>> {
        schemes
            .contains(&SignatureScheme::ECDSA_NISTP256_SHA256)
            .then(|| self.0.clone())
    }
    fn has_certs(&self) -> bool {
        true
    }
}
struct Lease(Arc<Bridge>, i64);
impl Drop for Lease {
    fn drop(&mut self) {
        if let Ok(mut env) = self.0.vm.attach_current_thread() {
            let _ = env.call_method(
                &self.0.obj,
                "releaseMemory",
                "(J)V",
                &[JValue::Long(self.1)],
            );
        }
    }
}
struct Android {
    bridge: Arc<Bridge>,
    certs: Vec<CertificateDer<'static>>,
    resolver: Arc<Identity>,
    limit: u64,
}
impl Platform for Android {
    fn reserve(&self, network: u64, tensors: u64) -> Result<Option<Arc<dyn Send + Sync>>> {
        let mut env = self.bridge.vm.attach_current_thread()?;
        let id = env
            .call_method(
                &self.bridge.obj,
                "reserveMemory",
                "(JJ)J",
                &[
                    JValue::Long(network.try_into()?),
                    JValue::Long(tensors.try_into()?),
                ],
            )?
            .j()?;
        ensure!(id > 0, "Android memory pressure or quota exceeded");
        Ok(Some(Arc::new(Lease(self.bridge.clone(), id))))
    }
    fn resources(&self) -> (Budget, Health) {
        let get = |name| {
            self.bridge
                .vm
                .attach_current_thread()
                .ok()?
                .call_method(&self.bridge.obj, name, "()I", &[])
                .ok()?
                .i()
                .ok()
        };
        (
            Budget {
                user_limit_bytes: self.limit,
                available_bytes: self.bridge.memory().unwrap_or_default(),
                reserve_bytes: 0,
            },
            Health {
                charging: get("charging").filter(|v| *v >= 0).map(|v| v == 1),
                battery_percent: get("battery").and_then(|i| i.try_into().ok()),
                temperature_millicelsius: get("temperature").filter(|v| *v != i32::MIN),
            },
        )
    }
    fn prepare(&self, p: TransferPlan, r: Route, pool: &Pool) -> Result<Channel> {
        Channel::mobile(p, r, self.certs.clone(), self.resolver.clone(), pool)
    }
    fn event(&self, s: &str) {
        let _ = self.bridge.notify(s);
    }
}
async fn run(bridge: Arc<Bridge>, v: serde_json::Value) -> Result<()> {
    let field = |k: &str| v[k].as_str().context("missing field");
    let addr = field("address")?.parse::<std::net::SocketAddr>()?;
    let leaf = CertificateDer::from(STANDARD.decode(field("cert")?)?);
    let root = CertificateDer::from(STANDARD.decode(field("ca")?)?);
    let node = NodeId::try_from(hex::decode(field("node")?)?.as_slice())?;
    let boot = hex::decode(field("boot")?)?;
    let limit = v["mib"]
        .as_u64()
        .filter(|i| (32..=i32::MAX as u64).contains(i))
        .context("limit")?
        << 20;
    let mut roots = rustls::RootCertStore::empty();
    roots.add(root.clone())?;
    let resolver = Arc::new(Identity(Arc::new(CertifiedKey::new(
        vec![leaf.clone()],
        Arc::new(Key(bridge.clone())),
    ))));
    #[allow(deprecated, reason = "Match the worker TLS provider")]
    let provider = rustls::crypto::ring::default_provider();
    let mut config = rustls::ClientConfig::builder_with_provider(Arc::new(provider))
        .with_protocol_versions(&[&rustls::version::TLS13])?
        .with_root_certificates(roots)
        .with_client_cert_resolver(resolver.clone());
    config.alpn_protocols.push(b"h2".to_vec());
    let tls = TlsConnector::from(Arc::new(config));
    let selection = v["backend"].as_str().unwrap_or("auto");
    anyhow::ensure!(
        matches!(selection, "auto" | "vulkan" | "cpu"),
        "invalid Android backend"
    );
    let device = tokio::task::block_in_place(|| infer_worker::Device::new(selection))?;
    let worker = Worker {
        device: Arc::new(Mutex::new(device)),
        platform: Android {
            bridge: bridge.clone(),
            resolver,
            certs: vec![leaf, root],
            limit,
        },
        node,
        boot,
        pool: Pool::new(limit.min(u32::MAX as u64)),
    };
    loop {
        bridge.notify("connecting")?;
        let connector = tls.clone();
        let endpoint = tonic::transport::Endpoint::from_static("http://c2.infer");
        let connect = endpoint.connect_with_connector(tower::service_fn(move |_| {
            let tls = connector.clone();
            async move {
                let socket = tokio::net::TcpStream::connect(addr).await?;
                let secure = tls.connect("c2.infer".try_into().unwrap(), socket).await?;
                Ok::<_, std::io::Error>(hyper_util::rt::TokioIo::new(secure))
            }
        }));
        if let Ok(Ok(channel)) = tokio::time::timeout(Duration::from_secs(8), connect).await {
            if let Err(err) = worker.session(channel).await {
                if err.downcast_ref::<tonic::Status>().is_some_and(|s| {
                    matches!(
                        s.code(),
                        tonic::Code::AlreadyExists
                            | tonic::Code::PermissionDenied
                            | tonic::Code::Unauthenticated
                    )
                }) {
                    return Err(err);
                }
            }
        }
        bridge.notify("offline")?;
        tokio::time::sleep(Duration::from_secs(3)).await;
    }
}
static RUNTIME: OnceLock<tokio::runtime::Runtime> = OnceLock::new();
static TASK: Mutex<Option<tokio::task::JoinHandle<()>>> = Mutex::new(None);
fn start(env: &mut JNIEnv, obj: JObject, input: JString) -> Result<()> {
    let text: String = env.get_string(&input)?.into();
    let data = serde_json::from_str(&text)?;
    let bridge = Arc::new(Bridge {
        vm: env.get_java_vm()?,
        obj: env.new_global_ref(obj)?,
    });
    if RUNTIME.get().is_none() {
        let _ = RUNTIME.set(
            tokio::runtime::Builder::new_multi_thread()
                .worker_threads(2)
                .enable_all()
                .build()?,
        );
    }
    let mut guard = TASK.lock().map_err(|_| anyhow::anyhow!("task"))?;
    if let Some(task) = guard.take() {
        task.abort()
    }
    *guard = Some(RUNTIME.get().context("runtime")?.spawn(async move {
        if run(bridge.clone(), data).await.is_err() {
            let _ = bridge.notify("error");
        }
    }));
    Ok(())
}
#[unsafe(no_mangle)]
pub extern "system" fn Java_local_infer_worker_NativeWorker_start(
    mut env: JNIEnv,
    obj: JObject,
    input: JString,
) -> jboolean {
    start(&mut env, obj, input).is_ok() as jboolean
}
#[unsafe(no_mangle)]
pub extern "system" fn Java_local_infer_worker_NativeWorker_stop(_: JNIEnv, _: JObject) {
    if let Ok(mut guard) = TASK.lock() {
        if let Some(task) = guard.take() {
            task.abort()
        }
    }
}
