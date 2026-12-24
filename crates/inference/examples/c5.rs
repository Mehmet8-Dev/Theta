//! Local controller helpers and one process per CPU rank.
mod common;
use anyhow::{Result, ensure};
use infer_inference::{KV_BYTES_PER_TOKEN, Sampling, Session};
use infer_model_manager::Model;
use std::{env, time::Duration};

fn ids(s: &str) -> Result<Vec<usize>> {
    if s.is_empty() {
        return Ok(Vec::new());
    }
    Ok(s.split(',').map(str::parse).collect::<Result<_, _>>()?)
}
fn csv(ids: &[usize]) -> String {
    ids.iter()
        .map(usize::to_string)
        .collect::<Vec<_>>()
        .join(",")
}
fn sampling(s: &str) -> Result<Sampling> {
    if s == "greedy" {
        return Ok(Sampling::Greedy);
    }
    let Some((seed, t)) = s.split_once(':') else {
        anyhow::bail!("expected greedy or seed:temperature")
    };
    let temperature: f32 = t.parse()?;
    ensure!(
        temperature.is_finite() && temperature > 0.,
        "bad temperature"
    );
    Ok(Sampling::Temperature {
        seed: seed.parse()?,
        temperature,
    })
}

#[tokio::main(worker_threads = 2)]
async fn main() -> Result<()> {
    let a: Vec<String> = env::args().skip(1).collect();
    ensure!(a.len() >= 3, "expected mode and arguments");
    match a[0].as_str() {
        "encode" => {
            println!("{}", csv(&Model::load(&a[1])?.encode(&a[2])?));
            return Ok(());
        }
        "decode" => {
            print!("{}", Model::load(&a[1])?.decode(&ids(&a[2])?)?);
            return Ok(());
        }
        "reference" => {
            ensure!(a.len() == 5, "expected model prompt count sampling");
            let model = Model::load(&a[1])?;
            let result = Session::new("cpu")?.generate(
                &model,
                &a[2],
                a[3].parse()?,
                sampling(&a[4])?,
                &infer_tensor::Pool::new(128 * KV_BYTES_PER_TOKEN),
                || false,
            )?;
            println!("{:?} {}", result.stop, csv(&result.ids));
            print!("{}{}", a[2], result.text);
            return Ok(());
        }
        mode if mode == "api" || mode.starts_with("api-") => return serve(&a).await,
        "rank" => {}
        _ => anyhow::bail!("unknown mode"),
    }
    ensure!(a.len() >= 12, "missing rank arguments");
    let count = a[1].parse()?;
    let sampler = sampling(&a[2])?;
    let input = ids(&a[3])?;
    let (worker, channel, pool) = common::prepare(&a[3..], &input, count, &a[2])?;
    let network = worker.budget().network;
    let result = tokio::time::timeout(Duration::from_secs(30), async {
        worker
            .generate(channel.matrix_link().await?, count, sampler, |position| {
                // Test harness only. A local parent can kill this rank before its ack.
                if env::var("THETA_C5_PAUSE").ok().and_then(|v| v.parse().ok()) == Some(position) {
                    eprintln!("paused before ack {position}");
                    std::thread::sleep(Duration::from_secs(10));
                }
                Ok(())
            })
            .await
    })
    .await;
    ensure!(pool.available() == network, "network reservation leaked");
    eprintln!("network released");
    let output = result??;
    println!("{:?} {}", output.stop, csv(&output.ids));
    Ok(())
}

// One request per process. Only rank zero publishes the agreed stream.
async fn serve(a: &[String]) -> Result<()> {
    use infer_protocol::inference::v1::{Event, Failure, Finish, Generate, Token, event::Payload};
    use prost::Message;
    use std::io::{Read, Write};
    let mut buf = vec![];
    if let Some(size) = a[0].strip_prefix("api-") {
        let size = size.parse::<usize>()?;
        ensure!((1..=2048).contains(&size), "invalid frame size");
        buf.resize(size, 0);
        std::io::stdin().read_exact(&mut buf)?;
    } else {
        std::io::stdin().take(2049).read_to_end(&mut buf)?;
    }
    ensure!(buf.len() <= 2048, "oversize request");
    let req = Generate::decode(&buf[..])?;
    let ids: Vec<_> = req.input_ids.iter().map(|i| *i as usize).collect();
    let count = req.max_tokens as usize;
    let sampler = if req.temperature == 0. {
        Sampling::Greedy
    } else {
        Sampling::Temperature {
            seed: req.seed,
            temperature: req.temperature,
        }
    };
    let emit = |payload| -> Result<()> {
        if a[1] == "0" {
            let bytes = Event {
                request_id: req.request_id.clone(),
                payload: Some(payload),
            }
            .encode_to_vec();
            let mut stdout = std::io::stdout().lock();
            stdout.write_all(&(bytes.len() as u32).to_le_bytes())?;
            stdout.write_all(&bytes)?;
            stdout.flush()?;
        }
        Ok(())
    };
    let (rank, channel, pool) = common::prepare(a, &ids, count, &req.request_id)?;
    let budget = rank.budget().network;
    let result = tokio::time::timeout(Duration::from_secs(30), async {
        rank.stream(
            channel.matrix_link().await?,
            count,
            sampler,
            |_| Ok(()),
            |index, id| {
                emit(Payload::Token(Token {
                    index: index as u32,
                    id: id as u32,
                }))
            },
        )
        .await
    })
    .await;
    ensure!(pool.available() == budget, "network reservation leaked");
    match result {
        Ok(Ok(tokens)) => emit(Payload::Finish(Finish {
            count: tokens.ids.len() as u32,
            eos: tokens.stop == infer_inference::Stop::Eos,
        })),
        _ => {
            emit(Payload::Failure(Failure {
                code: "rank_failed".into(),
            }))?;
            anyhow::bail!("rank failed")
        }
    }
}
