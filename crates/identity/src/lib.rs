//! OpenSSL reference enrollment for PC workers. The issuer never accepts CSR extensions.
use anyhow::{Result, ensure};
use base64::{Engine, engine::general_purpose::STANDARD};
use openssl::{
    asn1::Asn1Time,
    bn::BigNum,
    ec::{EcGroup, EcKey},
    hash::MessageDigest,
    nid::Nid,
    pkey::{HasPublic, PKey, Private},
    rand::rand_bytes,
    ssl::{SslAcceptor, SslConnector, SslMethod, SslStream, SslVerifyMode},
    x509::{
        X509, X509NameBuilder, X509Req, X509ReqBuilder,
        extension::{BasicConstraints, ExtendedKeyUsage, KeyUsage, SubjectAlternativeName},
        store::X509StoreBuilder,
    },
};
use serde_json::{Value, json};
use std::{
    fs,
    io::{Read, Write},
    net::{SocketAddr, TcpStream},
    path::Path,
    time::{Duration, Instant},
};

pub fn secret_file(path: &Path, data: &[u8]) -> Result<()> {
    let mut options = fs::OpenOptions::new();
    options.write(true).create_new(true);
    #[cfg(unix)]
    {
        use std::os::unix::fs::OpenOptionsExt;
        options.mode(0o600);
    }
    options.open(path)?.write_all(data)?;
    Ok(())
}
pub fn random<const N: usize>() -> Result<String> {
    let mut buf = [0; N];
    rand_bytes(&mut buf)?;
    Ok(hex::encode(buf))
}
fn key() -> Result<PKey<Private>> {
    let group = EcGroup::from_curve_name(Nid::X9_62_PRIME256V1)?;
    Ok(PKey::from_ec_key(EcKey::generate(&group)?)?)
}
pub fn fingerprint(cert: &X509) -> Result<String> {
    Ok(hex::encode(cert.digest(MessageDigest::sha256())?))
}
pub struct Credentials {
    pub cert: X509,
    private: PKey<Private>,
}
enum Usage {
    Authority,
    Server,
    Worker,
}
fn issue<T: HasPublic>(
    name: &str,
    public: &PKey<T>,
    signer: &PKey<Private>,
    parent: Option<&X509>,
    usage: Usage,
) -> Result<X509> {
    let mut builder = X509::builder()?;
    let mut subject = X509NameBuilder::new()?;
    subject.append_entry_by_text("CN", name)?;
    let subject = subject.build();
    builder.set_version(2)?;
    builder.set_subject_name(&subject)?;
    builder.set_issuer_name(parent.map(|p| p.subject_name()).unwrap_or(&subject))?;
    builder.set_pubkey(public)?;
    let serial = BigNum::from_hex_str(&random::<16>()?)?.to_asn1_integer()?;
    builder.set_serial_number(&serial)?;
    let start = Asn1Time::days_from_now(0)?;
    let end = Asn1Time::days_from_now(if parent.is_none() { 3650 } else { 30 })?;
    builder.set_not_before(&start)?;
    builder.set_not_after(&end)?;
    match usage {
        Usage::Authority => {
            builder
                .append_extension(BasicConstraints::new().critical().ca().pathlen(0).build()?)?;
            builder.append_extension(KeyUsage::new().critical().key_cert_sign().build()?)?;
        }
        Usage::Worker | Usage::Server => {
            builder.append_extension(BasicConstraints::new().critical().build()?)?;
            builder.append_extension(KeyUsage::new().critical().digital_signature().build()?)?;
            let mut eku = ExtendedKeyUsage::new();
            if matches!(usage, Usage::Server) {
                eku.server_auth();
                let san = SubjectAlternativeName::new()
                    .dns("c2.infer")
                    .build(&builder.x509v3_context(None, None))?;
                builder.append_extension(san)?;
            } else {
                eku.client_auth().server_auth();
                let san = SubjectAlternativeName::new()
                    .dns("worker.infer")
                    .build(&builder.x509v3_context(None, None))?;
                builder.append_extension(san)?;
            }
            builder.append_extension(eku.build()?)?;
        }
    }
    builder.sign(signer, MessageDigest::sha256())?;
    Ok(builder.build())
}

impl Credentials {
    fn save(&self, path: &Path) -> Result<()> {
        let mut pem = self.private.private_key_to_pem_pkcs8()?;
        pem.extend(self.cert.to_pem()?);
        secret_file(path, &pem)
    }
    pub fn read(path: &Path) -> Result<Self> {
        let pem = fs::read(path)?;
        let private = PKey::private_key_from_pem(&pem)?;
        let cert = X509::from_pem(&pem)?;
        ensure!(cert.public_key()?.public_eq(&private), "key mismatch");
        Ok(Self { cert, private })
    }
    pub fn authority(path: &Path) -> Result<Self> {
        if path.exists() {
            return Self::read(path);
        }
        let private = key()?;
        let cert = issue("Infer cluster", &private, &private, None, Usage::Authority)?;
        let ca = Self { private, cert };
        ca.save(path)?;
        Ok(ca)
    }
    pub fn acceptor(&self, mtls: bool) -> Result<SslAcceptor> {
        let mut tls = SslAcceptor::mozilla_intermediate_v5(SslMethod::tls_server())?;
        let private = key()?;
        let server = issue(
            "c2.infer",
            &private,
            &self.private,
            Some(&self.cert),
            Usage::Server,
        )?;
        tls.set_certificate(&server)?;
        tls.set_private_key(&private)?;
        if mtls {
            tls.cert_store_mut().add_cert(self.cert.clone())?;
            tls.set_verify(SslVerifyMode::PEER | SslVerifyMode::FAIL_IF_NO_PEER_CERT);
        }
        Ok(tls.build())
    }
    pub fn sign_worker(&self, node: &str, csr: &X509Req) -> Result<X509> {
        ensure!(
            node.len() == 32 && node.bytes().all(|b| b.is_ascii_hexdigit()),
            "bad node"
        );
        let public = csr.public_key()?;
        ensure!(
            public.ec_key()?.group().curve_name() == Some(Nid::X9_62_PRIME256V1)
                && csr.verify(&public)?,
            "bad CSR"
        );
        issue(
            node,
            &public,
            &self.private,
            Some(&self.cert),
            Usage::Worker,
        )
    }
}

pub struct Invitation {
    code: Option<String>,
    created: Instant,
}
impl Invitation {
    pub fn new() -> Result<Self> {
        Ok(Self {
            code: Some(random::<32>()?),
            created: Instant::now(),
        })
    }
    pub fn encode(&self, ca: &X509, addr: SocketAddr) -> Result<String> {
        Ok(json!({"v":1,"address":addr.to_string(),"ca":STANDARD.encode(ca.to_der()?),"code":self.code}).to_string())
    }
    pub fn consume(&mut self, code: &str) -> Result<()> {
        let token = self
            .code
            .as_deref()
            .ok_or_else(|| anyhow::anyhow!("already used"))?;
        ensure!(
            self.created.elapsed() < Duration::from_secs(120)
                && token.len() == code.len()
                && openssl::memcmp::eq(token.as_bytes(), code.as_bytes()),
            "invalid invitation"
        );
        self.code = None;
        Ok(())
    }
}

pub fn configure(stream: &TcpStream) -> Result<()> {
    stream.set_read_timeout(Some(Duration::from_secs(15)))?;
    stream.set_write_timeout(Some(Duration::from_secs(15)))?;
    Ok(())
}
pub fn send(stream: &mut SslStream<TcpStream>, value: Value) -> Result<()> {
    let bytes = serde_json::to_vec(&value)?;
    ensure!(bytes.len() <= 8192, "frame limit");
    stream.write_all(&(bytes.len() as u32).to_be_bytes())?;
    stream.write_all(&bytes)?;
    Ok(())
}
pub fn receive(stream: &mut SslStream<TcpStream>) -> Result<Value> {
    let mut size = [0; 4];
    stream.read_exact(&mut size)?;
    let len = u32::from_be_bytes(size) as usize;
    ensure!((1..=8192).contains(&len), "frame limit");
    let mut msg = vec![0; len];
    stream.read_exact(&mut msg)?;
    Ok(serde_json::from_slice(&msg)?)
}
pub fn csr_from_request(value: &Value) -> Result<X509Req> {
    Ok(X509Req::from_der(
        &STANDARD.decode(value["csr"].as_str().unwrap_or_default())?,
    )?)
}
pub fn csr_id(csr: &X509Req) -> Result<String> {
    Ok(hex::encode(openssl::sha::sha256(&csr.to_der()?)))
}
pub fn response(cert: &X509) -> Result<Value> {
    Ok(json!({"certificate":STANDARD.encode(cert.to_der()?)}))
}

pub fn enroll(
    invite: &str,
    addr_override: Option<SocketAddr>,
    out: &Path,
    old: Option<&Credentials>,
) -> Result<()> {
    ensure!(!out.exists(), "output already exists");
    let doc: Value = serde_json::from_str(invite)?;
    ensure!(doc["v"] == 1, "unsupported invitation");
    let ca = X509::from_der(&STANDARD.decode(doc["ca"].as_str().unwrap_or_default())?)?;
    let addr = if let Some(addr) = addr_override {
        addr
    } else {
        doc["address"].as_str().unwrap_or_default().parse()?
    };
    let mut trust = X509StoreBuilder::new()?;
    trust.add_cert(ca.clone())?;
    let mut tls = SslConnector::builder(SslMethod::tls_client())?;
    tls.set_cert_store(trust.build());
    if let Some(old) = old {
        ensure!(
            old.cert.verify(ca.public_key()?.as_ref())?,
            "unexpected issuer"
        );
        tls.set_private_key(&old.private)?;
        tls.set_certificate(&old.cert)?;
    }
    let socket = TcpStream::connect_timeout(&addr, Duration::from_secs(5))?;
    configure(&socket)?;
    let mut channel = tls.build().connect("c2.infer", socket)?;
    let private = key()?;
    let mut csr = X509ReqBuilder::new()?;
    csr.set_pubkey(&private)?;
    csr.sign(&private, MessageDigest::sha256())?;
    let csr = csr.build();
    eprintln!("CSR SHA256 {}", csr_id(&csr)?);
    send(
        &mut channel,
        json!({"code":doc["code"],"csr":STANDARD.encode(csr.to_der()?)}),
    )?;
    channel
        .get_ref()
        .set_read_timeout(Some(Duration::from_secs(130)))?;
    let reply = receive(&mut channel)?;
    let cert =
        X509::from_der(&STANDARD.decode(reply["certificate"].as_str().unwrap_or_default())?)?;
    ensure!(
        cert.verify(ca.public_key()?.as_ref())? && cert.public_key()?.public_eq(&private),
        "unexpected certificate"
    );
    let mut bundle = private.private_key_to_pem_pkcs8()?;
    bundle.extend(cert.to_pem()?);
    bundle.extend(ca.to_pem()?);
    secret_file(out, &bundle)
}

impl Credentials {
    /// Generate a server leaf without exposing the signing key to the transport.
    pub fn server_leaf(&self) -> Result<(Vec<u8>, Vec<u8>)> {
        let private = key()?;
        let cert = issue(
            "c2.infer",
            &private,
            &self.private,
            Some(&self.cert),
            Usage::Server,
        )?;
        Ok((cert.to_pem()?, private.private_key_to_pem_pkcs8()?))
    }
    pub fn node_id(&self) -> Result<String> {
        let entry = self
            .cert
            .subject_name()
            .entries_by_nid(Nid::COMMONNAME)
            .next()
            .ok_or_else(|| anyhow::anyhow!("missing node ID"))?;
        Ok(std::str::from_utf8(entry.data().as_slice())?.to_owned())
    }
}
pub fn peer_fingerprint(der: &[u8]) -> String {
    hex::encode(openssl::sha::sha256(der))
}

/// Only the public root at the end of an enrollment bundle is trusted.
pub fn enrolled_root(pem: &[u8]) -> Result<Vec<u8>> {
    let certificates = X509::stack_from_pem(pem)?;
    ensure!(
        certificates.len() == 2,
        "expected worker and CA certificates; append public CA for legacy bundles"
    );
    Ok(certificates[1].to_pem()?)
}
#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn invitation_single_use_and_expiry() {
        let mut invite = Invitation::new().unwrap();
        let code = invite.code.clone().unwrap();
        assert!(invite.consume("wrong").is_err());
        invite.consume(&code).unwrap();
        assert!(invite.consume(&code).is_err());
        let mut expired = Invitation::new().unwrap();
        expired.created -= Duration::from_secs(121);
        let code = expired.code.clone().unwrap();
        assert!(expired.consume(&code).is_err());
    }
    #[test]
    fn persistent_ca_and_rejected_substitution() {
        let tmp = tempfile::tempdir().unwrap();
        let path = tmp.path().join("ca.pem");
        let ca = Credentials::authority(&path).unwrap();
        let loaded = Credentials::authority(&path).unwrap();
        assert_eq!(ca.cert.to_der().unwrap(), loaded.cert.to_der().unwrap());
        let rogue = Credentials::authority(&tmp.path().join("fake.pem")).unwrap();
        let tls = rogue.acceptor(false).unwrap();
        let listener = std::net::TcpListener::bind("127.0.0.1:0").unwrap();
        let addr = listener.local_addr().unwrap();
        let doc = Invitation::new().unwrap().encode(&ca.cert, addr).unwrap();
        let t = std::thread::spawn(move || {
            let socket = listener.accept().unwrap().0;
            configure(&socket).unwrap();
            assert!(tls.accept(socket).is_err());
        });
        let output = tmp.path().join("worker.pem");
        assert!(enroll(&doc, None, &output, None).is_err());
        t.join().unwrap();
        assert!(!output.exists());
    }
}
