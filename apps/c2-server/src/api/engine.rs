use super::*;
use anyhow::{Context, Result, ensure};
use infer_protocol::inference::v1::{Event, Generate, event::Payload};
use prost::Message;
use std::{io::Read, net::TcpListener, path::PathBuf, process::Stdio};
use tokio::{
    io::{AsyncReadExt, AsyncWriteExt},
    process::{Child, ChildStdout, Command},
    time::{Instant, timeout_at},
};

#[derive(Deserialize)]
pub struct Engine {
    pub model: PathBuf,
    pub binary: PathBuf,
    pub cache: PathBuf,
    pub digest: String,
    pub pins: Vec<String>,
    #[serde(default)]
    phones: Vec<Phone>,
    hub: Option<std::net::Ipv4Addr>,
}

#[derive(Deserialize)]
struct Phone {
    adb: PathBuf,
    serial: String,
    directory: String,
}

// Owned by the HTTP future or SSE body. Dropping either cancels all ranks.
pub struct Run {
    children: Vec<Child>,
    reader: ChildStdout,
    pub request: Generate,
    pub ids: Vec<usize>,
    sent: usize,
    deadline: Instant,
    pub eos: bool,
}
impl Engine {
    fn command(&self, rank: usize, frame_len: usize) -> Result<(Command, PathBuf)> {
        let selection = std::env::var("THETA_BACKEND").unwrap_or_else(|_| "cpu".into());
        if rank == 0 || self.phones.is_empty() {
            let mut cmd = Command::new(&self.binary);
            cmd.env_clear().env("THETA_BACKEND", selection).arg("api");
            return Ok((cmd, self.cache.clone()));
        }
        let phone = &self.phones[rank - 1];
        // adb shell joins arguments into a shell string. Only allow generated
        // paths, numbers, validated backend names and hex digests after -T.
        let suffix = phone
            .directory
            .strip_prefix("/data/local/tmp/theta-")
            .context("invalid staging path")?;
        let hex = |v: &str, n| v.len() == n && v.bytes().all(|b| b.is_ascii_hexdigit());
        ensure!(
            hex(suffix, 24) && hex(&self.digest, 64) && self.pins.iter().all(|s| hex(s, 64)),
            "invalid rank setup"
        );
        let choice = if selection.contains(',') {
            selection.split(',').nth(rank).context("missing backend")?
        } else {
            &selection
        };
        ensure!(
            matches!(choice, "auto" | "cpu" | "vulkan" | "vulkan:0"),
            "unsupported Android backend"
        );
        let mut cmd = Command::new(&phone.adb);
        cmd.env_clear()
            .args(["-s", &phone.serial, "shell", "-T", "exec", "env"])
            .arg(format!("THETA_BACKEND={choice}"))
            .arg(format!("{}/c5", phone.directory))
            .arg(format!("api-{frame_len}"));
        Ok((cmd, PathBuf::from(&phone.directory)))
    }

    pub async fn start(&self, ids: Vec<usize>, max_tokens: u32, temperature: f32) -> Result<Run> {
        ensure!((2..=4).contains(&self.pins.len()), "invalid group");
        let mut nonce = [0u8; 16];
        Read::read_exact(&mut std::fs::File::open("/dev/urandom")?, &mut nonce)?;
        let request = Generate {
            request_id: format!("msg_{}", hex::encode(nonce)),
            input_ids: ids.into_iter().map(|i| i as u32).collect(),
            max_tokens,
            temperature,
            seed: u64::from_le_bytes(nonce[..8].try_into()?),
        };
        let frame = request.encode_to_vec();
        let ip = if self.phones.is_empty() {
            std::net::Ipv4Addr::LOCALHOST
        } else {
            ensure!(
                self.phones.len() + 1 == self.pins.len(),
                "missing Android ranks"
            );
            self.hub.context("missing LAN address")?
        };
        let addr = TcpListener::bind((ip, 0))?.local_addr()?;
        let mut children = vec![];
        for rank in 0..self.pins.len() {
            let (mut command, cache) = self.command(rank, frame.len())?;
            let mut child = command
                .arg(rank.to_string())
                .arg(&cache)
                .arg(&self.digest)
                .arg("10485760")
                .arg(addr.to_string())
                .arg(cache.join(format!("{rank}.pem")))
                .args(&self.pins)
                .kill_on_drop(true)
                .stdin(Stdio::piped())
                .stdout(if rank == 0 {
                    Stdio::piped()
                } else {
                    Stdio::null()
                })
                .stderr(Stdio::null())
                .spawn()?;
            child
                .stdin
                .take()
                .context("stdin")?
                .write_all(&frame)
                .await?;
            children.push(child);
        }
        let reader = children[0].stdout.take().context("stdout")?;
        Ok(Run {
            children,
            reader,
            request,
            ids: vec![],
            sent: 0,
            deadline: Instant::now() + Duration::from_secs(32),
            eos: false,
        })
    }
}

impl Run {
    pub async fn next(&mut self, model: &Model) -> Result<(String, bool)> {
        timeout_at(self.deadline, self.read(model)).await?
    }
    async fn read(&mut self, model: &Model) -> Result<(String, bool)> {
        let size = self.reader.read_u32_le().await?;
        ensure!(size <= 512, "event too large");
        let mut buf = vec![0; size as usize];
        self.reader.read_exact(&mut buf).await?;
        let event = Event::decode(&buf[..])?;
        ensure!(event.request_id == self.request.request_id, "wrong request");
        let count = self.ids.len() as u32;
        let done = match event.payload {
            Some(Payload::Token(t))
                if t.index == count
                    && count < self.request.max_tokens
                    && t.id < 512
                    && t.id != 2 =>
            {
                self.ids.push(t.id as usize);
                false
            }
            Some(Payload::Finish(f))
                if f.count == count && (f.eos || count == self.request.max_tokens) =>
            {
                for child in &mut self.children {
                    ensure!(child.wait().await?.success(), "rank failed");
                }
                self.eos = f.eos;
                true
            }
            _ => anyhow::bail!("invalid or failed generation"),
        };
        // Byte tokens can split a UTF-8 character. Hold an incomplete suffix.
        let text = model.decode(&self.ids)?;
        let stable = if done {
            &text
        } else {
            text.trim_end_matches('\u{fffd}')
        };
        let piece = stable
            .get(self.sent..)
            .context("unstable prefix")?
            .to_owned();
        self.sent = stable.len();
        Ok((piece, done))
    }
}
