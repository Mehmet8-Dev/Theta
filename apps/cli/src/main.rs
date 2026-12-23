use anyhow::{Result, bail};
use infer_identity::{Credentials, enroll};
use std::{env, fs, path::Path, time::Duration};

fn main() -> Result<()> {
    let args: Vec<_> = env::args().skip(1).collect();
    match args.first().map(String::as_str) {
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
            enroll(
                &fs::read_to_string(&args[1])?,
                manual,
                Path::new(&args[2]),
                previous.as_ref(),
            )
        }
        _ => bail!(
            "infer-cli discover | pair INVITE OUT [IP:port] | renew INVITE OUT PREVIOUS [IP:port]"
        ),
    }
}
