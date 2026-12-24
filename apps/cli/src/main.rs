use anyhow::{Result, bail};
use infer_identity::{Credentials, enroll};
use std::{env, fs, path::Path, time::Duration};

fn main() -> Result<()> {
    let args: Vec<_> = env::args().skip(1).collect();
    match args.first().map(String::as_str) {
        #[cfg(unix)]
        Some(
            "nodes" | "weighted-reduce" | "weighted-allreduce" | "reduce" | "allreduce" | "matmul"
            | "plan" | "start" | "cancel" | "watch",
        ) => {
            use std::{
                io::{Read, Write},
                net::Shutdown,
                os::unix::net::UnixStream,
                path::PathBuf,
            };
            let path = PathBuf::from(env::var_os("C2_DATA_DIR").unwrap_or_else(|| "var".into()))
                .join("control.sock");
            let watch = args[0] == "watch";
            let command = if watch {
                "nodes".to_string()
            } else {
                args.join(" ")
            };
            let mut last = String::new();
            loop {
                let mut stream = UnixStream::connect(&path)?;
                stream.set_read_timeout(Some(Duration::from_secs(3)))?;
                stream.write_all(command.as_bytes())?;
                stream.shutdown(Shutdown::Write)?;
                let mut result = String::new();
                stream.read_to_string(&mut result)?;
                if result.is_empty() {
                    bail!("C2 returned no data")
                }
                if result != last {
                    println!("{result}");
                    last = result;
                }
                if last.starts_with("{\"error\":") {
                    bail!("request rejected")
                }
                if !watch {
                    return Ok(());
                }
                std::thread::sleep(Duration::from_secs(1));
            }
        }
        Some("discover") => {
            for (cluster, addr) in infer_discovery::browse(Duration::from_secs(3))? {
                println!("{cluster} {addr}");
            }
            Ok(())
        }
        Some("pair" | "renew") => {
            let renewal = args[0] == "renew";
            let n = if renewal { 4 } else { 3 };
            if ![n, n + 1].contains(&args.len()) {
                bail!("expected invitation, output, [previous credentials for renew], [IP:port]")
            }
            let previous = if renewal {
                Some(Credentials::read(Path::new(&args[3]))?)
            } else {
                None
            };
            let manual = args.get(n).map(|s| s.parse()).transpose()?;
            let invite = if args[1] == "-" {
                use std::io::Read;
                let mut text = String::new();
                std::io::stdin().take(16385).read_to_string(&mut text)?;
                anyhow::ensure!(text.len() <= 16384, "invitation too large");
                text
            } else {
                fs::read_to_string(&args[1])?
            };
            enroll(&invite, manual, Path::new(&args[2]), previous.as_ref())
        }
        _ => bail!(
            "infer-cli nodes | watch | [weighted-](reduce|allreduce) HUB_ID IP:port PEER_ID... | matmul HUB_ID IP:port PEER_ID | plan BYTES [HUB_NODE IP:PORT ROUNDS] | start ID | cancel ID | discover | pair INVITE OUT [IP:port] | renew INVITE OUT PREVIOUS [IP:port]"
        ),
    }
}
