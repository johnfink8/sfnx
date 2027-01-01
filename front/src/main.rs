//! `sfnx-front --engine sfnx --config serve/sfnx.json`
use sfnx_front::config::{self, Config, pairs, usage_error};
use sfnx_front::contract::{Engine, Vision};
use sfnx_front::files::Files;
use sfnx_front::monitor::say;
use sfnx_front::profile::{Output, Profile};
use sfnx_front::server::{self, Access, host_names, lan_addresses};
use sfnx_front::service::{Parts, Service};
use sfnx_front::telemetry::Telemetry;
use sfnx_front::template::Template;
use sfnx_front::tokenizer::Tokenizer;
use sfnx_front::upstreams::Models;
use sfnx_front::json::dumps;
use sfnx_front::value::J;
use sfnx_front::{engine, http, mock, process, vision};
use std::path::Path;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::{Arc, OnceLock, Weak};
use std::time::Duration;

/// What has been started, for the way out.
#[derive(Default)]
struct Started {
    engine: OnceLock<Arc<dyn Engine>>,
    vision: OnceLock<Arc<dyn Vision>>,
    service: Arc<OnceLock<Weak<Service>>>,
    signals: AtomicUsize,
}

impl Started {
    /// One call for every signal: the first closes everything and ends the process, a second one ends the engine at once.
    fn stop(&self) {
        if self.signals.fetch_add(1, Ordering::SeqCst) > 0 {
            if let Some(e) = self.engine.get() {
                e.kill();
            }
            return;
        }
        say("\n[sfnx] stopping (Ctrl+C again to end the engine at once) ...");
        http::stop_accepting();
        let closed = self.close();
        say("[sfnx] stopped");
        std::process::exit(if closed { 0 } else { 1 });
    }

    fn close(&self) -> bool {
        let closed = self.engine.get().map_or(Ok(()), |e| e.close());
        if let Err(e) = &closed {
            say(&format!("[sfnx] {e}"));
        }
        if let Some(v) = self.vision.get() {
            v.shutdown(); // and its folder of pictures
        }
        if let Some(s) = self.service.get().and_then(Weak::upgrade) {
            s.close();
        }
        closed.is_ok()
    }
}

fn main() {
    let args: Vec<String> = std::env::args_os().skip(1).map(|a| a.to_string_lossy().into_owned()).collect();
    let done = match &args[..] {
        [flag, path] if flag == "--check-config" => config::check(Path::new(path))
            .map(|()| say(&format!("[sfnx] {path}: the front end takes it (the engine checks the context against the model when it starts)")))
            .map_err(|e| (1, e)),
        [flag, ..] if flag == "--check-config" => Err(usage_error("--check-config takes the config's path and nothing else")),
        _ => run(args),
    };
    match done {
        Ok(()) => {}
        Err((0, text)) => say(&text),
        Err((code, text)) => {
            eprintln!("{text}");
            std::process::exit(code);
        }
    }
}

fn run(args: Vec<String>) -> Result<(), (i32, String)> {
    let cfg = config::from_args(args)?;
    // before anything slow starts: a signal while the model loads takes the clean way too
    let started = Arc::new(Started::default());
    let at_stop = started.clone();
    process::on_stop(move || {
        let s = at_stop.clone();
        // a thread each: the first waits for the engine's end, and the next must get through meanwhile
        if std::thread::Builder::new().name("stop".into()).spawn(move || s.stop()).is_err() {
            at_stop.stop();
        }
    });
    start(cfg, &started).inspect_err(|_| {
        // what a stop cut short is no failure: the stop ends the process
        while started.signals.load(Ordering::SeqCst) > 0 {
            std::thread::park();
        }
        started.close();
    })
}

fn start(cfg: Config, started: &Started) -> Result<(), (i32, String)> {
    let stop = |e: String| (1, format!("[sfnx] {e}"));
    let dir = &cfg.tokenizer;
    let summary = dir.join("tokenizer.json");
    if !summary.is_file() {
        return Err(usage_error(&format!(
            "the tokenizer's {} is missing: it names the pre-tokenizer (tools/tokenizer_pack.py writes it)",
            summary.display()
        )));
    }
    let tok = Tokenizer::load(dir).map_err(|e| usage_error(&format!("the tokenizer's {}: {e}", dir.display())))?;
    let path = dir.join("chat_template.jinja");
    if !path.is_file() {
        return Err(usage_error(&format!("the tokenizer's chat template {} is missing (tools/tokenizer_pack.py writes it)", path.display())));
    }
    let bad = |e: String| usage_error(&format!("{}: {e}", path.display()));
    let template = std::fs::read_to_string(&path).map_err(|e| e.to_string()).and_then(|s| Template::new(&s)).map_err(bad)?;
    let profile = Profile::of(&template).map_err(bad)?;
    say(&format!("[sfnx] chat template: {} ({})", profile.name, path.display()));
    config::check_pack_ids(&tok, profile).map_err(|e| usage_error(&format!("the tokenizer's {}: {e}", dir.display())))?;
    let tok = Arc::new(tok);

    let idle_s = cfg.files.as_ref().map(|f| f.idle_s);
    let files = cfg.files.map(Files::open).transpose().map_err(stop)?;
    if let Some(f) = &files {
        let (n, bytes) = f.size();
        say(&format!("[sfnx] uploaded files on (/v1/files): {n} kept from before, {} MiB; one that no prompt names for {} s is deleted", bytes >> 20, idle_s.unwrap_or(0)));
    }

    let service = started.service.clone();
    let rates = service.clone();
    let telemetry = Telemetry::start(
        cfg.gpus.clone(),
        Box::new(move || rates.get().and_then(Weak::upgrade).map_or(J::Map(vec![]), |s| s.rates())),
    );

    let scripted = cfg.mock.is_some();
    let (engine, vision) = match cfg.mock {
        Some(mut script) => {
            if script.texts.is_empty() {
                script.texts.push(match profile.output {
                    Output::Mistral => "[THINK]Thinking about it.[/THINK]Hello from the mock engine.".into(),
                    Output::Qwen => "Thinking about it.</think>\n\nHello from the mock engine.".into(),
                });
            }
            script.end = profile.stop_tokens.last().copied().unwrap_or_default().to_owned();
            (mock::start(tok.clone(), script), None)
        }
        None => {
            if cfg.settings.sampling.truthy() {
                say(&format!("[sfnx] sampling defaults from the config: {}", pairs(&cfg.settings.sampling)));
            }
            // before the engine: an encoder on a card takes its VRAM before the engine sizes its cache
            let vision = match cfg.vision {
                Some(spawn) => {
                    say("[sfnx] loading the vision encoder ...");
                    let v = vision::start(spawn, |v| {
                        let _ = started.vision.set(v); // known while it loads, as the engine below
                    }).map_err(|e| stop(e.to_string()))?;
                    Some(v)
                }
                None => None,
            };
            say("[sfnx] loading the model ...");
            let cards = telemetry.clone();
            let engine = engine::start(engine::Spawn {
                exe: cfg.exe,
                args: cfg.engine_args,
                cwd: cfg.cwd,
                log: cfg.log,
                env: cfg.engine_env,
                eos: profile.eos_ids.to_vec(),
                silence_s: cfg.silence_s,
                gpu_busy: Box::new(move || cards.gpu_busy()),
            }, |e| {
                let _ = started.engine.set(e); // known while it loads: a stop then ends it cleanly
            })
            .map_err(|e| stop(e.to_string()))?;
            (engine, vision)
        }
    };
    let _ = started.engine.set(engine.clone());
    let info = engine.info();
    let turn = info.get("turn").unwrap_or(&J::Null);
    if !scripted {
        check_turn(turn, profile).map_err(stop)?;
    }

    if let Some(level) = &cfg.settings.reasoning_effort {
        say(&format!("[sfnx] thinking level: {level} (reasoning_effort in the config; a request, or the Chat settings shared with other apps, can set its own)"));
    }
    if cfg.empty_key {
        eprintln!("[sfnx] the api_key in the config is empty: this server has no API key (anyone who can reach it can use it); set one, or leave api_key out");
    }
    if cfg.allowed_hosts.iter().any(|h| h == "*") {
        say("[sfnx] Host check off: any name reaches this server (allowed_hosts \"*\")");
    } else if !cfg.allowed_hosts.is_empty() {
        say(&format!("[sfnx] also answers to the host names {} (allowed_hosts)", cfg.allowed_hosts.join(", ")));
    }
    let keyed = !cfg.keys.is_empty();
    if cfg.api_monitor {
        let open = if keyed { "" } else { "; anyone who can reach this server can read them (no API key)" };
        say(&format!("[sfnx] API request monitor on (/api-monitor): the last 100 requests' prompts and answers are kept in memory{open}"));
    }
    if cfg.settings.reasoning_budget_tokens > 0 {
        say(&format!("[sfnx] thinking budget: {} tokens (reasoning_budget_tokens; a request can set its own)", cfg.settings.reasoning_budget_tokens));
    }
    if cfg.shared.truthy() {
        say(&format!("[sfnx] other apps use the Chat settings: {}", pairs(&cfg.shared)));
    }

    for u in &cfg.upstreams {
        say(&format!("[sfnx] {:?} is served by http://{}", u.model, u.address()));
    }
    if !cfg.upstreams.is_empty() {
        say(&format!("[sfnx] every request must name its model: this one is {:?}", cfg.model_name));
    }
    let models = Models { own: cfg.model_name.clone(), others: cfg.upstreams };

    let images = vision.is_some();
    let svc = Service::new(Parts {
        engine: engine.clone(),
        vision,
        picture_cache_bytes: cfg.picture_cache_bytes,
        files,
        tok,
        template,
        profile,
        model: cfg.model_name,
        settings: cfg.settings,
        requested_slots: cfg.requested_slots,
        api_monitor: cfg.api_monitor,
        api_key: keyed,
        shared: cfg.shared,
        shared_path: cfg.shared_path,
        telemetry: Some(telemetry),
    })
    .map_err(stop)?;
    let _ = service.set(Arc::downgrade(&svc));
    if let Some(every) = idle_s.map(|s| Duration::from_secs(s.min(60))) {
        let svc = svc.clone();
        let tidy = move || loop {
            std::thread::sleep(every);
            svc.parts.files.iter().for_each(Files::tidy);
        };
        std::thread::Builder::new().name("files".into()).spawn(tidy).map_err(|e| stop(format!("no thread to delete expired files: {e}")))?;
    }

    let listener = config::listener(&cfg.host, cfg.port)?;
    let port = listener.local_addr().map_err(|e| stop(e.to_string()))?.port();
    let access = Access { keys: cfg.keys, names: host_names(&cfg.host, &cfg.allowed_hosts), allowed_hosts: cfg.allowed_hosts, monitor: cfg.api_monitor, models: Arc::new(models) };
    banner(&cfg.host, port, engine.max_context(), images, keyed);
    server::serve(listener, svc, access).map(|never| match never {}).map_err(|e| stop(format!("the server cannot run: {e}")))
}

/// An engine built for another model than the pack's template.
fn check_turn(turn: &J, profile: &Profile) -> Result<(), String> {
    if *turn == J::from(profile.turn_id) {
        return Ok(());
    }
    let format = match profile.output {
        Output::Qwen => "qwen",
        Output::Mistral => "mistral",
    };
    Err(format!(
        "the engine ends a turn at {}, the tokenizer pack's {format} format at {}: build the engine for the pack's model (FNX_MODEL)",
        dumps(turn),
        profile.turn_id
    ))
}

fn banner(host: &str, port: u16, context: usize, images: bool, keyed: bool) {
    let here = if ["0.0.0.0", "", "::"].contains(&host) { "127.0.0.1" } else { host };
    say(&format!(
        "ready: http://{here}:{port}/v1  (OpenAI: /v1/chat/completions, Anthropic: /v1/messages, context {context} tokens{}{})",
        if images { ", images on" } else { "" },
        if keyed { ", API key required" } else { "" }
    ));
    say(&format!("       open http://{here}:{port}/ in a browser to chat"));
    if ["127.0.0.1", "localhost", "::1"].contains(&host) {
        return;
    }
    let ips = lan_addresses();
    for ip in &ips {
        say(&format!("       from other devices: http://{ip}:{port}/   (API: http://{ip}:{port}/v1)"));
    }
    if ips.is_empty() {
        say(&format!("       from other devices: http://<this machine's IP address>:{port}/"));
    }
    if !keyed {
        say(&format!("       WARNING: no API key: anyone who can reach port {port} can use the model. Add an API key to keep others out."));
    }
}
