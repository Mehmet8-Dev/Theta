//! Local operator entry point. A single listener can issue at most one certificate.
use anyhow::{Result, bail, ensure};
use infer_identity::{
    Credentials, Invitation, configure, csr_from_request, csr_id, fingerprint, random, receive,
    response, secret_file, send,
};
use infer_storage::postgres::Store;
use std::{
    env, fs, io,
    net::{SocketAddr, TcpListener},
    path::PathBuf,
    time::{Duration, Instant},
};

struct Files(Vec<PathBuf>);
impl Drop for Files {
    fn drop(&mut self) {
        for f in &self.0 {
            let _ = fs::remove_file(f);
        }
    }
}
impl Files {
    fn add(&mut self, path: PathBuf, data: &[u8]) -> Result<()> {
        secret_file(&path, data)?;
        self.0.push(path);
        Ok(())
    }
}

pub async fn run(url: &str, args: &[String]) -> Result<()> {
    let [operation, value] = args else {
        bail!("c2-server pair IP:port | pair-qr IP:port | renew IP:port | revoke NODE_ID")
    };
    let db = Store::open(url).await?;
    if operation == "revoke" {
        db.revoke(value).await?;
        return Ok(());
    }
    ensure!(
        matches!(operation.as_str(), "pair" | "pair-qr" | "renew"),
        "invalid operation"
    );
    let renewal = operation == "renew";
    let addr: SocketAddr = value.parse()?;
    ensure!(
        !addr.ip().is_unspecified() && addr.port() != 0,
        "use a concrete IP and port"
    );
    let dir = PathBuf::from(env::var_os("C2_DATA_DIR").unwrap_or_else(|| "var".into()));
    fs::create_dir_all(&dir)?;
    let ca = Credentials::authority(&dir.join("ca.pem"))?;
    let id = fingerprint(&ca.cert)?;
    ensure!(
        db.pin_authority(&id).await?,
        "database pinned to a different authority"
    );
    let tls = ca.acceptor(renewal)?;
    let listener = TcpListener::bind(addr)?;
    listener.set_nonblocking(true)?;
    let _advertisement = match infer_discovery::announce(addr, &id[..16]) {
        Ok(a) => Some(a),
        Err(_) => {
            eprintln!("mDNS unavailable, use the invitation address");
            None
        }
    };
    let mut invite = Invitation::new()?;
    let text = invite.encode(&ca.cert, addr)?;
    let qr = qrcode::QrCode::new(text.as_bytes())?;
    let mut files = Files(vec![]);
    if operation == "pair-qr" {
        use qrcode::render::unicode::Dense1x2;
        let pixels = qr.render::<Dense1x2>().build();
        println!("Theta Worker · QR ile eşleştir · 120 saniye");
        for row in pixels.lines() {
            println!("\x1b[30;107m{row}\x1b[0m");
        }
    } else {
        let svg = qr.render::<qrcode::render::svg::Color>().build();
        let stem = random::<8>()?;
        files.add(dir.join(format!("{stem}.invite.svg")), svg.as_bytes())?;
        files.add(dir.join(format!("{stem}.invite.json")), text.as_bytes())?;
        println!("Invitation {} (120s)", files.0[1].display());
    }
    let deadline = Instant::now() + Duration::from_secs(120);
    for _ in 0..5 {
        let socket = loop {
            ensure!(Instant::now() < deadline, "invitation expired");
            match listener.accept() {
                Ok((s, _)) => break s,
                Err(e) if e.kind() == io::ErrorKind::WouldBlock => {
                    tokio::time::sleep(Duration::from_millis(50)).await
                }
                Err(e) => return Err(e.into()),
            }
        };
        socket.set_nonblocking(false)?;
        configure(&socket)?;
        let Ok(mut channel) = tls.accept(socket) else {
            continue;
        };
        let Ok(req) = receive(&mut channel) else {
            continue;
        };
        let old = channel
            .ssl()
            .peer_certificate()
            .map(|c| fingerprint(&c))
            .transpose()?;
        let node = if renewal {
            let Some(fp) = old.as_deref() else { continue };
            let Some(node) = db.active_node(fp).await? else {
                continue;
            };
            node
        } else {
            random::<16>()?
        };
        if invite
            .consume(req["code"].as_str().unwrap_or_default())
            .is_err()
        {
            continue;
        }
        drop(files);
        let csr = csr_from_request(&req)?;
        let digest = csr_id(&csr)?;
        let interactive = operation == "pair-qr";
        if interactive {
            let groups = (0..64)
                .step_by(4)
                .map(|i| &digest[i..i + 4])
                .collect::<Vec<_>>();
            println!(
                "{}\nTelefondaki parmak izi aynı mı? [e/H]",
                groups.join(" ")
            );
        } else {
            println!("CSR SHA256 {digest}");
            println!("Compare the worker fingerprint and type its first 12 characters to approve:");
        }
        let mut answer = String::new();
        io::stdin().read_line(&mut answer)?;
        ensure!(
            Instant::now() < deadline
                && if interactive {
                    answer.trim().eq_ignore_ascii_case("e")
                } else {
                    answer.trim() == &digest[..12]
                },
            "approval rejected or expired"
        );
        let cert = ca.sign_worker(&node, &csr)?;
        db.issue(&node, old.as_deref(), &fingerprint(&cert)?)
            .await?;
        println!("Issued node {node}");
        send(&mut channel, response(&cert)?)?;
        return Ok(());
    }
    bail!("attempt limit reached")
}
