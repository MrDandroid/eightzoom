//! Standalone resident host for testing trusted, dynamically loaded table kernels.
#[path = "v7_hot_bench/module.rs"]
mod module;

use module::{Images, Module};
use serde::Deserialize;
use serde_json::{json, Value};
use std::io::{self, BufRead, Write};
use std::path::PathBuf;
use std::time::Instant;
use zoom8_mccfr::hot_bench_store::Harness;

#[derive(Deserialize)]
#[serde(tag = "cmd", rename_all = "lowercase", deny_unknown_fields)]
enum Command {
    Load { path: PathBuf },
    Run { threads: usize },
    Status,
    Quit,
}

struct Session {
    table: Harness,
    active: Option<Module>,
    previous_verified: Option<Module>,
    active_verified: bool,
    images: Images,
    generation: u64,
}

impl Session {
    fn execute(&mut self, command: Command) -> io::Result<Value> {
        let mut event = match command {
            Command::Load { path } => {
                let start = Instant::now();
                self.generation += 1;
                let candidate = self.images.load(&path, self.generation)?;
                // ABI and layout were checked. The trusted module is held
                // for the entire call and all workers join before returning.
                unsafe { self.table.preflight(candidate.run) }?;
                let previous = self.active.replace(candidate);
                if self.active_verified {
                    self.previous_verified = previous;
                }
                self.active_verified = false;
                json!({"event":"loaded","switch_ms":start.elapsed().as_secs_f64()*1000.0})
            }
            Command::Run { threads } => {
                let active = self
                    .active
                    .as_ref()
                    .ok_or_else(|| io::Error::other("load a module first"))?;
                if threads == 0 || threads > std::thread::available_parallelism()?.get() {
                    return Err(io::Error::other(
                        "thread count exceeds available logical processors or is zero",
                    ));
                }
                let mut event = match unsafe { self.table.run(active.run, threads) } {
                    Ok(event) => event,
                    Err(err) => {
                        self.active = self.previous_verified.take();
                        self.active_verified = self.active.is_some();
                        return Err(err);
                    }
                };
                self.active_verified = true;
                event["event"] = json!("result");
                event
            }
            Command::Status => {
                let mut v = self.table.info();
                v["event"] = json!("status");
                v
            }
            Command::Quit => json!({"event":"bye"}),
        };
        if let Some(active) = &self.active {
            event["name"] = json!(active.name);
            event["sha256"] = json!(active.sha256);
        }
        Ok(event)
    }

    fn handle(&mut self, line: &str) -> Value {
        let result = serde_json::from_str(line)
            .map_err(io::Error::from)
            .and_then(|cmd| self.execute(cmd));
        let mut event =
            result.unwrap_or_else(|err| json!({"event":"error","message":err.to_string()}));
        event["pid"] = json!(std::process::id());
        event["loads"] = json!(1);
        if event["event"] == "error" {
            event["active_name"] = json!(self.active.as_ref().map(|m| &m.name));
        }
        event
    }
}

fn reply(mut output: impl Write, event: &Value) -> io::Result<()> {
    serde_json::to_writer(&mut output, event)?;
    output.write_all(b"\n")?;
    output.flush()
}

#[cfg(target_os = "linux")]
struct Endpoint {
    listener: std::os::unix::net::UnixListener,
    path: PathBuf,
}
#[cfg(target_os = "linux")]
impl Endpoint {
    fn bind(path: PathBuf) -> io::Result<Self> {
        use std::os::unix::fs::{MetadataExt, PermissionsExt};
        let dir = path
            .parent()
            .ok_or_else(|| io::Error::other("expected a local socket directory"))?;
        let metadata = std::fs::metadata(dir)?;
        if !path.is_absolute()
            || metadata.mode() & 0o077 != 0
            || metadata.uid() != unsafe { libc::geteuid() }
        {
            return Err(io::Error::other(
                "use an absolute socket path in your own private directory (0700)",
            ));
        }
        let socket = Self {
            listener: std::os::unix::net::UnixListener::bind(&path)?,
            path,
        };
        std::fs::set_permissions(&socket.path, std::fs::Permissions::from_mode(0o600))?;
        Ok(socket)
    }
    fn serve(&self, session: &mut Session) -> io::Result<()> {
        use std::io::Read;
        for stream in self.listener.incoming() {
            let mut stream = stream?;
            stream.set_read_timeout(Some(std::time::Duration::from_secs(5)))?;
            let mut line = String::new();
            let read = io::BufReader::new((&stream).take(65537)).read_line(&mut line);
            if !matches!(read, Ok(1..=65536)) {
                continue;
            }
            let event = session.handle(&line);
            // A client disconnect must not tear down the resident store.
            let _ = reply(&mut stream, &event);
            if event["event"] == "bye" {
                break;
            }
        }
        Ok(())
    }
}
#[cfg(target_os = "linux")]
impl Drop for Endpoint {
    fn drop(&mut self) {
        let _ = std::fs::remove_file(&self.path);
    }
}

fn main() -> io::Result<()> {
    let mut args = std::env::args_os().skip(1);
    let checkpoint = PathBuf::from(args.next().ok_or_else(|| {
        io::Error::other(
            "usage: v7_hot_bench CHECKPOINT [--samples N] [--seed N] [--socket PATH (Linux)]",
        )
    })?);
    let mut samples = 65536;
    let mut seed = 11;
    #[cfg(target_os = "linux")]
    let mut endpoint = None;
    while let Some(flag) = args.next() {
        let value = args
            .next()
            .ok_or_else(|| io::Error::other("option requires a value"))?;
        match flag.to_str() {
            Some("--samples") => {
                samples = value
                    .to_string_lossy()
                    .parse()
                    .map_err(|_| io::Error::other("invalid sample count"))?
            }
            Some("--seed") => {
                seed = value
                    .to_string_lossy()
                    .parse()
                    .map_err(|_| io::Error::other("invalid seed"))?
            }
            #[cfg(target_os = "linux")]
            Some("--socket") => endpoint = Some(Endpoint::bind(value.into())?),
            _ => return Err(io::Error::other("unknown command-line option")),
        }
    }
    let start = Instant::now();
    let table = Harness::open(&checkpoint, samples, seed)?;
    let mut session = Session {
        table,
        active: None,
        previous_verified: None,
        active_verified: false,
        images: Images::create()?,
        generation: 0,
    };
    let mut ready = session.table.info();
    ready["event"] = json!("ready");
    ready["loads"] = json!(1);
    ready["pid"] = json!(std::process::id());
    ready["open_seconds"] = json!(start.elapsed().as_secs_f64());
    reply(io::stdout().lock(), &ready)?;
    #[cfg(target_os = "linux")]
    if let Some(endpoint) = endpoint {
        return endpoint.serve(&mut session);
    }
    for line in io::stdin().lock().lines() {
        let event = session.handle(&line?);
        reply(io::stdout().lock(), &event)?;
        if event["event"] == "bye" {
            break;
        }
    }
    Ok(())
}
