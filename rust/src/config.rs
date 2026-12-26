//! The command line and the run config: read, checked and refused before anything loads.
use crate::http::{listen, py_int};
use crate::json;
use crate::mock::Script;
use crate::monitor::say;
use crate::profile::Profile;
use crate::service::Settings;
use crate::template::Template;
use crate::tokenizer::Tokenizer;
use crate::value::{J, py_float, py_strip};
use crate::vision;
use std::path::{Component, Path, PathBuf};
use unicode_properties::{GeneralCategory as G, UnicodeGeneralCategory};

/// The engine's limits: tools/sfnx_input.hpp MAX_SLOTS, src/kernels.hpp TOPK_N, src/engine.hpp Engine::PEN_CAP and
/// src/session.hpp Sampling::seed.
pub const PARALLEL_MAX: i128 = 8;
pub const TOP_K_MAX: i128 = 64;
pub const PENALTY_LAST_N_MAX: i128 = 4096;
pub const SEED_MAX: i128 = u64::MAX as i128;
const ENGINE_SILENCE_S: f64 = 300.0;
const REPEAT_STOP_TOKENS: i128 = 256;
const MOCK_CONTEXT: usize = 32768;

/// Any other key stops the start: a typo would otherwise be ignored without a word.
const KEYS: [&str; 24] = [
    "allowed_hosts",
    "answer_room",
    "anthropic_thinking",
    "api_key",
    "api_monitor",
    "args",
    "cwd",
    "engine_silence_s",
    "env",
    "exe",
    "fit_max_tokens",
    "gpu",
    "host",
    "lib_dirs",
    "log",
    "model_name",
    "parallel",
    "port",
    "reasoning_budget_tokens",
    "reasoning_close_retry",
    "reasoning_effort",
    "repeat_stop_tokens",
    "sampling",
    "tokenizer",
];
const VISION_KEYS: [&str; 10] = ["exe", "cpu_exe", "mmproj", "model", "gpu", "threads", "max_tokens", "min_tokens", "cuda_device", "cache_mib"];
const PICTURE_CACHE_MIB: i128 = 256;
const VISION_FILES: [&str; 4] = ["exe", "cpu_exe", "mmproj", "model"];

/// Everything `main` needs, checked.
pub struct Config {
    /// `texts` empty: the format's own greeting. `end` is the profile's, filled in once the template is read.
    pub mock: Option<Script>,
    pub host: String,
    pub port: u16,
    pub tokenizer: PathBuf,
    pub model_name: String,
    pub exe: String,
    pub engine_args: Vec<String>,
    pub cwd: PathBuf,
    pub log: Option<PathBuf>,
    pub engine_env: Vec<(String, String)>,
    pub silence_s: f64,
    pub vision: Option<vision::Spawn>,
    pub picture_cache_bytes: u64,
    pub gpus: Vec<u32>,
    pub requested_slots: usize,
    pub keys: Vec<String>,
    pub allowed_hosts: Vec<String>,
    pub settings: Settings,
    pub api_monitor: bool,
    /// The Chat settings shared with other apps, kept next to the config.
    pub shared_path: Option<PathBuf>,
    /// What that file holds, checked (a J::Map).
    pub shared: J,
    /// The config has an api_key, and it is empty.
    pub empty_key: bool,
}

type Refusal = (i32, String);

/// A mistake on the command line, or in what it names.
pub fn usage_error(message: &str) -> Refusal {
    (2, format!("{USAGE}\nsfnx-front: error: {message}"))
}

/// A mistake in the config.
fn stop(message: impl std::fmt::Display) -> Refusal {
    (1, format!("[sfnx] {message}"))
}

const USAGE: &str = "usage: sfnx-front [-h] [--engine {mock,sfnx}] [--config CONFIG] [--host HOST] [--port PORT] [--parallel N] [--gpu GPU]
                  [--tokenizer DIR] [--fit-max-tokens] [--no-fit-max-tokens] [--api-key KEY] [--no-api-key]
                  [--api-monitor | --no-api-monitor] [--script TEXT] [--script-cycle] [--script-delay S]
       sfnx-front --check-config CONFIG";

const HELP: &str = "
sFNX's OpenAI, Anthropic and Responses endpoints over an engine that maps token ids to tokens.

  sfnx-front --engine sfnx --config serve/sfnx.json              the server
  sfnx-front --engine mock --tokenizer data/tokenizer            a scripted engine, for clients and tests
  sfnx-front --check-config serve/sfnx.json                      what the server would refuse at start

  --engine {mock,sfnx}   (default: mock)
  --config CONFIG        the run config (JSON: exe, args, cwd, tokenizer, model_name, ...; serve/sfnx.json, docs/config.md)
  --host HOST            the address to listen on: 127.0.0.1 = this machine only (the default), 0.0.0.0 = the network too;
                         also \"host\" in the config
  --port PORT            the port to listen on (default 8095; also \"port\" in the config)
  --parallel N           request this many simultaneous engine slots without changing the config
  --gpu GPU              the GPUs to run on, as nvidia-smi numbers them (\"0,1,2\"; also \"gpu\" in the config)
  --tokenizer DIR        the tokenizer directory (vocab.json, merges.txt, token_type.json, tokenizer.json,
                         chat_template.jinja; also \"tokenizer\" in the config)
  --fit-max-tokens       clamp max_tokens to the remaining context instead of rejecting the request (the default)
  --no-fit-max-tokens    answer 400 when prompt + max_tokens does not fit the context, like llama.cpp (also
                         \"fit_max_tokens\": false in the config). A prompt that alone does not fit is always 400
  --api-key KEY          require this key on /v1/* (Authorization: Bearer ... or x-api-key); also $STRATA_API_KEY. Several
                         keys: separate them with commas (key1,key2)
  --no-api-key           serve on the network without an API key (also \"api_key\": \"none\" in the config)
  --[no-]api-monitor     the API request monitor (/api-monitor and the Monitor tab's request details): keeps the last 100
                         requests' prompts and answers in memory, each cut to its start and end (on by default; also
                         \"api_monitor\" in the config)
  --script TEXT          the mock engine's answer; given more than once, requests get them in turn and the last one repeats
  --script-cycle         repeat the scripts by position instead of staying on the last one
  --script-delay S       seconds to wait between the mock engine's tokens";

/// repr() of a string.
pub fn py_quote(s: &str) -> String {
    let q = if s.contains('\'') && !s.contains('"') { '"' } else { '\'' };
    let mut out = String::from(q);
    for c in s.chars() {
        let hidden = matches!(
            c.general_category(),
            G::Control | G::Format | G::Surrogate | G::PrivateUse | G::Unassigned | G::LineSeparator | G::ParagraphSeparator | G::SpaceSeparator
        );
        match (c, c as u32) {
            ('\n', _) => out.push_str("\\n"),
            ('\r', _) => out.push_str("\\r"),
            ('\t', _) => out.push_str("\\t"),
            ('\\', _) => out.push_str("\\\\"),
            (' ', _) => out.push(' '),
            _ if c == q => out.extend(['\\', c]),
            (_, n) if hidden && n < 0x100 => out.push_str(&format!("\\x{n:02x}")),
            (_, n) if hidden && n < 0x10000 => out.push_str(&format!("\\u{n:04x}")),
            (_, n) if hidden => out.push_str(&format!("\\U{n:08x}")),
            _ => out.push(c),
        }
    }
    out.push(q);
    out
}

/// repr() of a JSON value.
pub fn py_repr(v: &J) -> String {
    let join = |l: Vec<String>| l.join(", ");
    match v {
        J::Null => "None".into(),
        J::Bool(b) => if *b { "True" } else { "False" }.into(),
        J::Int(i) => i.to_string(),
        J::Float(f) if f.is_nan() => "nan".into(),
        J::Float(f) if f.is_infinite() => if *f > 0.0 { "inf" } else { "-inf" }.into(),
        J::Float(f) => {
            let mut out = String::new();
            py_float(*f, &mut out);
            out
        }
        J::Str(s) => py_quote(s),
        J::List(l) => format!("[{}]", join(l.iter().map(py_repr).collect())),
        J::Map(m) => format!("{{{}}}", join(m.iter().map(|(k, v)| format!("{}: {}", py_quote(k), py_repr(v))).collect())),
    }
}

/// str() of a JSON value.
pub fn py_str(v: &J) -> String {
    v.str().map_or_else(|| py_repr(v), str::to_owned)
}

/// "temperature=0.7, top_k=20", as the start-up lines have it.
pub fn pairs(m: &J) -> String {
    m.map().unwrap_or_default().iter().map(|(k, v)| format!("{k}={}", py_str(v))).collect::<Vec<_>>().join(", ")
}

/// float(text)
fn to_float(text: &str) -> Option<f64> {
    let t = py_strip(text);
    let digit = |c: Option<char>| c.is_some_and(|c| c.is_ascii_digit());
    let ok = t.char_indices().all(|(i, c)| c != '_' || (digit(t[..i].chars().next_back()) && digit(t[i + 1..].chars().next())));
    ok.then(|| t.replace('_', "").parse().ok()).flatten()
}

/// A whole number, also one written as a float.
fn whole(v: &J) -> Option<i128> {
    match v {
        J::Int(i) => Some(*i),
        J::Float(f) if f.is_finite() && f.fract() == 0.0 => Some(*f as i128),
        _ => None,
    }
}

/// The checkout: relative paths in a config start from it. The binary is <checkout>/bin/sfnx-front.
fn root() -> Result<PathBuf, String> {
    if let Some(r) = std::env::var_os("SFNX_ROOT").filter(|r| !r.is_empty()) {
        return Ok(resolve(Path::new(&r)));
    }
    let exe = std::env::current_exe().and_then(|p| p.canonicalize()).map_err(|e| format!("this program's own path: {e} (SFNX_ROOT names the checkout)"))?;
    Ok(exe.parent().and_then(Path::parent).unwrap_or(Path::new("/")).to_owned())
}

/// Path(a) / b
fn join(a: &Path, b: impl AsRef<Path>) -> PathBuf {
    a.join(b).components().collect()
}

/// os.path.abspath: "." and ".." taken out by the text alone.
fn absolute(p: &Path) -> PathBuf {
    let mut out = PathBuf::new();
    for c in std::env::current_dir().unwrap_or_else(|_| "/".into()).join(p).components() {
        match c {
            Component::ParentDir => drop(out.pop()),
            c => out.push(c),
        }
    }
    out
}

/// Path.resolve(): the links followed as far as the path exists.
fn resolve(p: &Path) -> PathBuf {
    let mut out = PathBuf::new();
    for c in std::env::current_dir().unwrap_or_else(|_| "/".into()).join(p).components() {
        match c {
            Component::ParentDir => drop(out.pop()),
            c => out.push(c),
        }
        out = out.canonicalize().unwrap_or(out);
    }
    out
}

fn text(p: &Path) -> String {
    p.to_string_lossy().into_owned()
}

/// The run config's JSON. A mistake in it is said with its place in the file.
fn read(path: &Path) -> Result<J, String> {
    let name = path.display();
    let bytes = std::fs::read(path).map_err(|e| format!("{name}: {e}"))?;
    let s = String::from_utf8(bytes).map_err(|e| format!("{name} is not UTF-8 text: {e}"))?;
    let cfg = json::loads(s.strip_prefix('\u{feff}').unwrap_or(&s)).map_err(|e| {
        let place = e.rsplit_once(": line ").and_then(|(m, at)| Some((m, at.split_once(" column ")?)));
        let what = match place {
            Some((m, (line, rest))) => format!("{m} at line {line}, column {}", rest.split(' ').next().unwrap_or("")),
            None => e,
        };
        format!(
            "{name} is not valid JSON: {what}. Check the commas between the entries of \"args\" (each option and each value is its own quoted entry, e.g. \"--ple-io\", \"mmap\",) and that no entry is followed by a comma at the end of a list."
        )
    })?;
    let kind = match &cfg {
        J::Map(_) => return Ok(cfg),
        J::List(_) => "list",
        J::Str(_) => "str",
        J::Int(_) => "int",
        J::Float(_) => "float",
        J::Bool(_) => "bool",
        J::Null => "NoneType",
    };
    Err(format!("{name}: a config is a JSON object, not {kind}"))
}

fn check_keys(cfg: &J, path: &Path) -> Result<(), String> {
    let path = path.display();
    let known = |k: &str| k == "vision" || KEYS.contains(&k);
    let mut unknown: Vec<String> = cfg.map().unwrap_or_default().iter().filter(|(k, _)| !known(k)).map(|(k, _)| k.clone()).collect();
    unknown.sort();
    match cfg.get("vision") {
        None | Some(J::Null) => {}
        Some(J::Map(v)) => {
            let mut bad: Vec<String> = v.iter().filter(|(k, _)| !VISION_KEYS.contains(&k.as_str())).map(|(k, _)| format!("vision.{k}")).collect();
            bad.sort();
            unknown.extend(bad);
        }
        Some(_) => return Err(format!("{path}: \"vision\" must be an object (the picture encoder's settings)")),
    }
    if unknown.is_empty() {
        return Ok(());
    }
    Err(format!("{path}: unknown config key(s) {}; sFNX reads {}, vision (docs/config.md)", unknown.join(", "), KEYS.join(", ")))
}

/// A key's text; None when it is not there, null or empty.
fn string<'a>(cfg: &'a J, key: &str) -> Result<Option<&'a str>, String> {
    match cfg.get(key) {
        None | Some(J::Null) => Ok(None),
        Some(J::Str(s)) => Ok(Some(s).filter(|s| !s.is_empty()).map(String::as_str)),
        Some(v) => Err(format!("config {key:?} must be a string, not {}", py_repr(v))),
    }
}

fn strings(cfg: &J, key: &str) -> Result<Vec<String>, String> {
    let bad = |v: &J| format!("config {key:?} must be a list of strings, not {}", py_repr(v));
    match cfg.get(key) {
        None | Some(J::Null) => Ok(vec![]),
        Some(J::List(l)) => l.iter().map(|x| x.str().map(str::to_owned).ok_or_else(|| bad(x))).collect(),
        Some(v) => Err(bad(v)),
    }
}

/// A relative "cwd" is the checkout's, a relative "tokenizer" or "log" the cwd's.
fn checkout_paths(cfg: &mut J, root: &Path) -> Result<(), String> {
    let cwd = root.join(string(cfg, "cwd")?.unwrap_or("."));
    for k in ["tokenizer", "log"] {
        if let Some(v) = string(cfg, k)? {
            let v = text(&resolve(&cwd.join(v)));
            cfg.set(k, v.into());
        }
    }
    cfg.set("cwd", text(&resolve(&cwd)).into());
    Ok(())
}

/// The cards the engine runs on, as nvidia-smi numbers them: [0, 1, 2], "0,1,2" or one number.
pub fn gpu_list(cfg: &J) -> Result<Vec<u32>, String> {
    let items: Vec<String> = match cfg.get("gpu") {
        None | Some(J::Null) => vec![],
        Some(J::List(l)) => l.iter().map(py_str).collect(),
        Some(v) => py_str(v).split(',').map(str::to_owned).collect(),
    };
    let card = |x: &String| py_int(x, 10).and_then(|n| u32::try_from(n).ok()).ok_or_else(|| format!("config \"gpu\": {} is not the number of a card", py_quote(x)));
    items.iter().filter(|x| !py_strip(x).is_empty()).map(card).collect()
}

pub fn engine_silence_s(cfg: &J) -> Result<f64, String> {
    match cfg.get("engine_silence_s") {
        None | Some(J::Null) => Ok(ENGINE_SILENCE_S),
        Some(v) => v
            .num()
            .filter(|n| *n >= 0.0)
            .ok_or_else(|| format!("\"engine_silence_s\" must be a number of seconds >= 0 (0 = no limit), not {}", py_repr(v))),
    }
}

/// reasoning_close_retry, answer_room and fit_max_tokens.
fn switches(cfg: &J) -> Result<(bool, bool, bool), String> {
    let on = |k: &str, default: bool| match cfg.get(k) {
        None | Some(J::Null) => Ok(default),
        Some(J::Bool(b)) => Ok(*b),
        Some(v) => Err(format!("\"{k}\" must be true or false, not {}", py_repr(v))),
    };
    Ok((on("reasoning_close_retry", false)?, on("answer_room", true)?, on("fit_max_tokens", true)?))
}

/// The environment's numbers, which are read where they are used: one that is no number is refused at the start.
fn numbers(env: &dyn Fn(&str) -> Option<String>) -> Result<(), String> {
    for k in ["STRATA_ENGINE_READY_S", "STRATA_ENGINE_STALL_S", "STRATA_VISION_READY_S", "STRATA_VISION_ENCODE_S"] {
        if let Some(v) = env(k).filter(|v| !v.is_empty() && v.trim().parse::<f64>().map_or(true, f64::is_nan)) {
            return Err(format!("{k}={v}: expected a number of seconds"));
        }
    }
    for k in ["STRATA_MAX_BODY_MIB", "STRATA_HTTP_BACKLOG"] {
        if let Some(v) = env(k).filter(|v| !v.is_empty() && py_int(v, 10).is_none()) {
            return Err(format!("{k}={v}: expected a whole number"));
        }
    }
    Ok(())
}

/// The config's own arguments, and --batch for "parallel".
pub fn engine_args(cfg: &J) -> Result<Vec<String>, String> {
    let mut args = strings(cfg, "args")?;
    let has = |a: &str| args.iter().any(|x| x == a);
    if cfg.get("vision").is_some_and(|v| v.map().is_some()) && !has("--vision") {
        return Err("config: a \"vision\" section needs \"--vision\" in \"args\" (the engine refuses every picture without it)".into());
    }
    let n = match cfg.get("parallel") {
        None | Some(J::Null) => return Ok(args),
        Some(J::Int(n)) if (1..=PARALLEL_MAX).contains(n) => *n,
        Some(v) => return Err(format!("\"parallel\" must be a whole number of requests 1..{PARALLEL_MAX} (the engine's batch slots), not {}", py_repr(v))),
    };
    if has("--batch") {
        return Err("\"parallel\" and the args' own --batch both set the batch slots: keep one".into());
    }
    if n > 1 {
        args.extend(["--batch".into(), n.to_string()]);
    }
    Ok(args)
}

type Env = Vec<(String, String)>;

fn put(env: &mut Env, key: &str, value: String) {
    match env.iter_mut().find(|(k, _)| k == key) {
        Some(x) => x.1 = value,
        None => env.push((key.to_owned(), value)),
    }
}

/// The engine's environment: the cards, the config's "env", and its "lib_dirs" first on the library search path.
fn child_env(cfg: &J, mut env: Env, gpus: &[u32]) -> Result<Env, String> {
    if !gpus.is_empty() {
        // CUDA's own order, fastest first, can number the cards otherwise
        put(&mut env, "CUDA_DEVICE_ORDER", "PCI_BUS_ID".into());
        put(&mut env, "CUDA_VISIBLE_DEVICES", gpus.iter().map(u32::to_string).collect::<Vec<_>>().join(","));
    }
    match cfg.get("env") {
        None | Some(J::Null) => {}
        Some(J::Map(m)) => m.iter().for_each(|(k, v)| put(&mut env, k, py_str(v))),
        Some(v) => return Err(format!("config \"env\" must be an object, not {}", py_repr(v))),
    }
    let mut dirs: Vec<String> = strings(cfg, "lib_dirs")?.into_iter().filter(|d| Path::new(d).is_dir()).collect();
    if !dirs.is_empty() {
        dirs.extend(env.iter().find(|(k, v)| k == "LD_LIBRARY_PATH" && !v.is_empty()).map(|(_, v)| v.clone()));
        put(&mut env, "LD_LIBRARY_PATH", dirs.join(":"));
    }
    Ok(env)
}

/// This process's own environment. A variable that is not UTF-8 is left out, and said.
fn own_env() -> Env {
    let mut out = vec![];
    for (k, v) in std::env::vars_os() {
        match (k.into_string(), v.into_string()) {
            (Ok(k), Ok(v)) => out.push((k, v)),
            (k, _) => say(&format!("[sfnx] the environment variable {k:?} is not UTF-8 text: the engine does not get it")),
        }
    }
    out
}

/// The picture encoder's command line.
fn reader_args(v: &J) -> Result<Vec<String>, String> {
    let file = |k: &str| string(v, k)?.map(str::to_owned).ok_or_else(|| format!("config: \"vision\" needs \"{k}\""));
    let mut args = vec![file("exe")?, "--mmproj".into(), file("mmproj")?, "--model".into(), file("model")?];
    if v.get("gpu").is_some_and(J::truthy) {
        args.push("--gpu".into());
    }
    for (k, flag) in [("threads", "--threads"), ("max_tokens", "--max-tokens"), ("min_tokens", "--min-tokens")] {
        if let Some(n) = v.get(k).filter(|n| n.truthy()) {
            args.extend([flag.into(), py_str(n)]);
        }
    }
    Ok(args)
}

/// What the prompts' pictures kept for the next turn may hold ("cache_mib" of "vision", 0: none are kept).
fn picture_cache_bytes(cfg: &J) -> Result<u64, String> {
    let n = cfg.get("vision").and_then(|v| v.get("cache_mib")).cloned().unwrap_or(J::Int(PICTURE_CACHE_MIB));
    let bytes = if let J::Int(n) = &n { u64::try_from(*n).ok().and_then(|n| n.checked_mul(1 << 20)) } else { None };
    bytes.ok_or_else(|| format!("\"cache_mib\" of \"vision\" must be a whole number of MiB >= 0 (0 = off), not {}", py_repr(&n)))
}

fn vision_spawn(cfg: &J, cwd: &Path, env: &Env, log: Option<PathBuf>) -> Result<Option<vision::Spawn>, String> {
    let Some(mut v) = cfg.get("vision").filter(|v| v.truthy()).cloned() else { return Ok(None) };
    for k in VISION_FILES {
        if let Some(p) = string(&v, k)? {
            let p = text(&absolute(&cwd.join(p)));
            v.set(k, p.into());
        }
    }
    let args = reader_args(&v)?;
    let fallback = match v.get("cpu_exe").filter(|x| x.truthy()).cloned() {
        Some(exe) if v.get("gpu").is_some_and(J::truthy) => {
            let mut cpu = v.clone();
            cpu.set("exe", exe);
            cpu.set("gpu", false.into());
            Some(reader_args(&cpu)?)
        }
        _ => None,
    };
    let mut env = env.clone();
    if let Some(card) = v.get("cuda_device").filter(|c| !c.is_null()) {
        put(&mut env, "CUDA_DEVICE_ORDER", "PCI_BUS_ID".into());
        put(&mut env, "CUDA_VISIBLE_DEVICES", py_str(card));
    }
    Ok(Some(vision::Spawn { args, fallback, env, log }))
}

/// The config's `sampling` block, checked, under the canonical names: defaults for the fields a request leaves out.
pub fn sampling_defaults(cfg: &J) -> Result<J, String> {
    let mut block = match cfg.get("sampling") {
        Some(b @ J::Map(_)) => b.clone(),
        None => J::Map(vec![]),
        Some(v) if !v.truthy() => J::Map(vec![]),
        Some(v) => return Err(format!("config \"sampling\" must be an object, not {}", py_repr(v))),
    };
    let given = |b: &J, k: &str| b.get(k).filter(|v| !v.is_null()).cloned();
    for (alias, name) in [("repeat_penalty", "repetition_penalty"), ("repeat_last_n", "penalty_last_n")] {
        let Some(v) = given(&block, alias) else { continue };
        if given(&block, name).is_some() {
            return Err(format!("config sampling: both '{alias}' and '{name}' are set; they are the same setting, keep one"));
        }
        if let J::Map(m) = &mut block {
            m.retain(|(k, _)| k != alias);
        }
        block.set(name, v);
    }
    let mut out = J::Map(vec![]);
    for (key, value) in block.map().unwrap_or_default().iter().filter(|(_, v)| !v.is_null()) {
        let bad = |want: String| Err(format!("config sampling.{key}={}: {want}", py_repr(value)));
        let n = value.num();
        if n.is_some_and(|n| !n.is_finite()) {
            return bad("expected a finite number".into());
        }
        let float = |ok: fn(f64) -> bool| n.filter(|n| ok(*n)).map(J::Float);
        let int = |low: i128, high: i128| whole(value).filter(|n| (low..=high).contains(n)).map(J::Int);
        let (v, want) = match key.as_str() {
            "temperature" => (float(|n| n >= 0.0), "expected a number >= 0 (0 = greedy)".to_owned()),
            "top_p" => (float(|n| n > 0.0 && n <= 1.0), "expected 0 < top_p <= 1".into()),
            "min_p" => (float(|n| (0.0..=1.0).contains(&n)), "expected 0 <= min_p <= 1".into()),
            "top_k" => (int(1, TOP_K_MAX), format!("the sampled path takes an integer 1..{TOP_K_MAX}")),
            "presence_penalty" | "frequency_penalty" => (float(|n| n >= 0.0), "expected a number >= 0".into()),
            "repetition_penalty" => (float(|n| n > 0.0), "expected a number > 0 (1 = off)".into()),
            "penalty_last_n" => (int(0, PENALTY_LAST_N_MAX), format!("expected an integer 0..{PENALTY_LAST_N_MAX}")),
            "seed" => (int(0, SEED_MAX), format!("expected an integer 0..{SEED_MAX}")),
            _ => {
                return Err(format!(
                    "config sampling.{key}: not a sampling setting (temperature, top_p, top_k, min_p, presence_penalty, repetition_penalty, frequency_penalty, penalty_last_n, seed)"
                ));
            }
        };
        match v {
            Some(v) => out.set(key, v),
            None => return bad(want),
        }
    }
    Ok(out)
}

/// POST /settings' defaults: known keys only, each checked (a J::Map).
pub fn clean_shared(defaults: &J) -> Result<J, String> {
    let mut out = J::Map(vec![]);
    let items = match defaults {
        J::Null => return Ok(out),
        J::Map(m) => m,
        _ => return Err("defaults must be an object".into()),
    };
    for (key, value) in items.iter().filter(|(_, v)| !v.is_null() && v.str() != Some("")) {
        let n = value.num();
        if n.is_some_and(|n| !n.is_finite()) {
            return Err(format!("{key}: a finite number, not {}", py_repr(value)));
        }
        let int = |low: i128, high: i128| whole(value).filter(|n| (low..=high).contains(n)).map(J::Int);
        let (v, want) = match key.as_str() {
            "reasoning_effort" => (
                value.str().filter(|v| ["none", "low", "medium", "high", "xhigh"].contains(v)).map(J::from),
                "none, low, medium, high or xhigh".to_owned(),
            ),
            "temperature" => (n.filter(|n| (0.0..=2.0).contains(n)).map(J::Float), "0..2".into()),
            "top_p" => (n.filter(|n| *n > 0.0 && *n <= 1.0).map(J::Float), "0 < top_p <= 1".into()),
            "top_k" => (int(1, TOP_K_MAX), format!("an integer 1..{TOP_K_MAX}")),
            "seed" => (int(0, SEED_MAX), format!("an integer 0..{SEED_MAX}")),
            "max_tokens" => (int(1, i128::MAX), "a positive integer".into()),
            "reasoning_budget_tokens" => (int(0, i128::MAX), "a whole number of tokens (0: no budget)".into()),
            _ => return Err(format!("unknown setting {}", py_quote(key))),
        };
        out.set(key, v.ok_or_else(|| format!("{key}: {want}"))?);
    }
    Ok(out)
}

/// The keys a server accepts: "k1,k2" is two, a config list is taken as it is. The spaces and line ends around a key are
/// dropped, since a header cannot carry them; a value that is only those is refused, it never means "no key".
pub fn key_list(value: &J) -> Result<Vec<String>, String> {
    let strip = |s: String| py_strip(&s).to_owned();
    let keys: Vec<String> = match value {
        J::Null => return Ok(vec![]),
        J::Str(s) if s.is_empty() => return Ok(vec![]),
        J::List(l) => l.iter().map(|k| strip(py_str(k))).collect(),
        v => py_str(v).split(',').map(|k| strip(k.to_owned())).filter(|k| !k.is_empty()).collect(),
    };
    if keys.is_empty() || keys.iter().any(String::is_empty) {
        return Err("an API key was given but it is empty".into());
    }
    Ok(keys)
}

/// "none" is the choice to serve without a key, never a key called that.
fn no_key(value: &J) -> bool {
    value.str().is_some_and(|v| py_strip(v).to_lowercase() == "none")
}

/// Host names, "*" or ".example.com" (it and every name below it), from the config and $STRATA_ALLOWED_HOSTS. A scheme, port
/// or path is dropped.
pub fn allowed_hosts(value: Option<&J>, env: &str) -> Result<Vec<String>, String> {
    let mut items: Vec<&str> = match value {
        None | Some(J::Null) => vec![],
        Some(J::Str(s)) if s.is_empty() => vec![],
        Some(J::Str(s)) => vec![s],
        Some(v) => v.list().and_then(|l| l.iter().map(J::str).collect()).ok_or("allowed_hosts: expected a host name or a list of them")?,
    };
    items.extend(env.split(',').filter(|x| !py_strip(x).is_empty()));
    let mut out: Vec<String> = vec![];
    for raw in items {
        let given = py_strip(raw).to_lowercase();
        let x = given.split_once("://").map_or(given.as_str(), |(_, rest)| rest).split('/').next().unwrap_or("");
        let name = match x.strip_prefix('.') {
            _ if given == "*" => given.clone(),
            Some(rest) => format!(".{}", crate::server::host_name(rest)),
            None => crate::server::host_name(x),
        };
        if name.is_empty() || name == "." {
            return Err(format!("allowed_hosts: {} is not a host name like sfnx.example.com", py_quote(raw)));
        }
        if !out.contains(&name) {
            out.push(name);
        }
    }
    Ok(out)
}

/// Why the server cannot listen. Only an address that is taken says "already in use".
fn listen_problem(host: &str, port: u16, code: i32, what: &str) -> String {
    if code == libc::EADDRINUSE {
        return format!("port {port} is already in use - is sfnx.service (or another server) already running? Stop it, or start this one with a different --port");
    }
    let hint = match code {
        libc::EACCES => "no permission to listen there: start this one with a different --port".to_owned(),
        libc::EADDRNOTAVAIL => format!("{host} is not an address of this machine: check \"host\" in the config or --host"),
        _ => "check --host and --port".to_owned(),
    };
    format!("cannot listen on {host}:{port}: {what} [{code}]. {hint}")
}

/// The listener, or why there is none.
pub fn listener(host: &str, port: u16) -> Result<std::net::TcpListener, Refusal> {
    listen(host, port).map_err(|(code, what)| usage_error(&listen_problem(host, port, code, &what)))
}

/// Refuses a pack that numbers the format's stop and turn tokens otherwise than the engine built for it.
pub fn check_pack_ids(tok: &Tokenizer, profile: &Profile) -> Result<(), String> {
    let id = |t: &str| {
        let mut ids = vec![];
        tok.encode(t, &[], &mut ids, &mut vec![]);
        (ids.len() == 1).then(|| ids[0])
    };
    let show = |ids: Vec<Option<u32>>| {
        let mut ids: Vec<String> = ids.into_iter().map(|i| i.map_or("None".into(), |i| i.to_string())).collect();
        ids.sort();
        ids.dedup();
        format!("[{}]", ids.join(", "))
    };
    let eos: Vec<Option<u32>> = profile.stop_tokens.iter().map(|t| id(t)).collect();
    let want: Vec<Option<u32>> = profile.eos_ids.iter().copied().map(Some).collect();
    let turn = id(profile.turn_token);
    if show(eos.clone()) == show(want.clone()) && turn == Some(profile.turn_id) {
        return Ok(());
    }
    Err(format!(
        "its {} and {} are ids {} and {}; the engine built for this format stops on {} and opens turns at {}",
        profile.stop_tokens.join(", "),
        profile.turn_token,
        show(eos),
        turn.map_or("None".into(), |t| t.to_string()),
        show(want),
        profile.turn_id
    ))
}

#[derive(Default)]
struct Args {
    sfnx: bool,
    config: Option<PathBuf>,
    host: Option<String>,
    port: Option<i128>,
    parallel: Option<i128>,
    gpu: Option<String>,
    tokenizer: Option<String>,
    fit: bool,
    no_fit: bool,
    api_key: Option<String>,
    no_api_key: bool,
    api_monitor: Option<bool>,
    script: Vec<String>,
    script_cycle: bool,
    script_delay: f64,
}

const VALUES: [&str; 10] = ["--engine", "--config", "--host", "--port", "--parallel", "--gpu", "--tokenizer", "--api-key", "--script", "--script-delay"];
const FLAGS: [&str; 7] = ["--fit-max-tokens", "--no-fit-max-tokens", "--no-api-key", "--api-monitor", "--no-api-monitor", "--script-cycle", "--help"];

/// The command line as argparse reads it: "--name value", "--name=value", and any prefix that names one option.
fn parse(args: &[String]) -> Result<Args, Refusal> {
    let mut a = Args::default();
    let mut i = 0;
    while i < args.len() {
        let arg = args[i].as_str();
        i += 1;
        let (given, inline) = arg.split_once('=').map_or((arg, None), |(k, v)| (k, Some(v.to_owned())));
        let all = || VALUES.iter().chain(&FLAGS).copied();
        let found: Vec<&str> = match all().find(|o| *o == given || (given == "-h" && *o == "--help")) {
            Some(o) => vec![o],
            None if given.len() > 2 && given.starts_with("--") => all().filter(|o| o.starts_with(given)).collect(),
            None => vec![],
        };
        let name = match found[..] {
            [name] => name,
            [] => return Err(usage_error(&format!("unrecognized arguments: {arg}"))),
            _ => return Err(usage_error(&format!("ambiguous option: {given} could match {}", found.join(", ")))),
        };
        if FLAGS.contains(&name) {
            if let Some(v) = inline {
                return Err(usage_error(&format!("argument {name}: ignored explicit argument {}", py_quote(&v))));
            }
            match name {
                "--fit-max-tokens" => a.fit = true,
                "--no-fit-max-tokens" => a.no_fit = true,
                "--no-api-key" => a.no_api_key = true,
                "--script-cycle" => a.script_cycle = true,
                "--help" => return Err((0, format!("{USAGE}\n{HELP}"))),
                _ => a.api_monitor = Some(name == "--api-monitor"),
            }
            continue;
        }
        let is_value = |v: &String| !v.starts_with('-') || v == "-" || v.contains(' ') || to_float(v).is_some();
        let value = match inline {
            Some(v) => v,
            None => {
                i += 1;
                args.get(i - 1).filter(|v| is_value(v)).cloned().ok_or_else(|| usage_error(&format!("argument {name}: expected one argument")))?
            }
        };
        let int = |v: &str| py_int(v, 10).ok_or_else(|| usage_error(&format!("argument {name}: invalid int value: {}", py_quote(v))));
        match name {
            "--engine" => match value.as_str() {
                "mock" | "sfnx" => a.sfnx = value == "sfnx",
                v => return Err(usage_error(&format!("argument --engine: invalid choice: {} (choose from mock, sfnx)", py_quote(v)))),
            },
            "--config" => a.config = Some(value.into()),
            "--host" => a.host = Some(value),
            "--port" => a.port = Some(int(&value)?),
            "--parallel" => a.parallel = Some(int(&value)?),
            "--gpu" => a.gpu = Some(value),
            "--tokenizer" => a.tokenizer = Some(value),
            "--api-key" => a.api_key = Some(value),
            "--script" => a.script.push(value),
            _ => {
                let s = to_float(&value).ok_or_else(|| usage_error(&format!("argument {name}: invalid float value: {}", py_quote(&value))))?;
                a.script_delay = if s.is_finite() { s.max(0.0) } else { 0.0 };
            }
        }
    }
    Ok(a)
}

/// `Err`: the exit status and what to print.
pub fn from_args(args: Vec<String>) -> Result<Config, (i32, String)> {
    let env = |k: &str| std::env::var_os(k).map(|v| v.to_string_lossy().into_owned());
    build(parse(&args)?, &env)
}

/// The config's own values: a start takes them, `check` refuses the same ones.
struct Values {
    silence_s: f64,
    picture_cache_bytes: u64,
    close_retry: bool,
    answer_room: bool,
    fit: bool,
    effort: Option<String>,
    think_unasked: bool,
    repeat_stop: i128,
    budget: i128,
}

fn values(cfg: &J) -> Result<Values, String> {
    let (close_retry, answer_room, fit) = switches(cfg)?;
    let effort = J::obj([("reasoning_effort", cfg.get("reasoning_effort").cloned().unwrap_or_default())]);
    let effort = clean_shared(&effort)?.get("reasoning_effort").and_then(J::str).map(str::to_owned);
    let mode = cfg.get("anthropic_thinking").filter(|m| m.truthy()).map_or("model".to_owned(), py_str);
    if mode != "model" && mode != "on_request" {
        return Err(format!("anthropic_thinking must be \"model\" or \"on_request\", not {}", py_quote(&mode)));
    }
    let repeat = cfg.get("repeat_stop_tokens").cloned().unwrap_or(J::Int(REPEAT_STOP_TOKENS));
    let J::Int(repeat_stop @ 0..) = repeat else {
        return Err(format!("\"repeat_stop_tokens\" must be a whole number >= 0 (0 = off), not {}", py_repr(&repeat)));
    };
    let budget = cfg.get("reasoning_budget_tokens").filter(|b| !b.is_null()).cloned().unwrap_or(J::Int(0));
    let budget = whole(&budget).ok_or_else(|| format!("reasoning_budget_tokens={}: expected a whole number of tokens (0: no budget)", py_repr(&budget)))?;
    Ok(Values {
        silence_s: engine_silence_s(cfg)?,
        picture_cache_bytes: picture_cache_bytes(cfg)?,
        close_retry,
        answer_room,
        fit,
        effort,
        think_unasked: mode == "model",
        repeat_stop,
        budget,
    })
}

/// `given`: the command line's.
fn port_of(given: Option<i128>, cfg: &J) -> Result<u16, String> {
    let port = given.map(J::Int).or_else(|| cfg.get("port").cloned()).unwrap_or(J::Int(8095));
    whole(&port).and_then(|p| u16::try_from(p).ok()).ok_or_else(|| format!("the port must be a number 0..65535, not {}", py_repr(&port)))
}

fn api_monitor(given: Option<bool>, cfg: &J) -> Result<bool, String> {
    match (given.as_ref(), cfg.get("api_monitor")) {
        (Some(b), _) | (None, Some(J::Bool(b))) => Ok(*b),
        (None, None) => Ok(true),
        (None, Some(v)) => Err(format!("\"api_monitor\" must be true or false, not {}", py_repr(v))),
    }
}

/// The value of --batch in the config's engine arguments.
fn own_batch(cfg: &J) -> Result<Option<String>, String> {
    Ok(strings(cfg, "args")?.windows(2).find(|w| w[0] == "--batch").map(|w| w[1].clone()))
}

fn slots(cfg: &J) -> Result<usize, String> {
    let requested = match (cfg.get("parallel"), own_batch(cfg)?) {
        (Some(J::Int(n)), _) => Some(*n),
        (_, Some(n)) => Some(py_int(&n, 10).ok_or_else(|| format!("config: --batch {} is not a number of slots", py_quote(&n)))?),
        _ => None,
    };
    Ok(requested.and_then(|n| usize::try_from(n).ok()).filter(|n| *n > 0).unwrap_or(1))
}

fn build(a: Args, env: &dyn Fn(&str) -> Option<String>) -> Result<Config, Refusal> {
    let mut cfg = J::Map(vec![]);
    if let Some(path) = &a.config {
        cfg = read(path).map_err(stop)?;
        check_keys(&cfg, path).map_err(stop)?;
        if a.sfnx {
            checkout_paths(&mut cfg, &root().map_err(stop)?).map_err(stop)?;
        }
    }
    let config = |e: String| stop(format!("config {e}"));
    if let Some(n) = a.parallel {
        if !(1..=PARALLEL_MAX).contains(&n) {
            return Err(usage_error(&format!("--parallel must be in 1..{PARALLEL_MAX} (the engine's batch slots)")));
        }
        if own_batch(&cfg).map_err(stop)?.is_some() {
            return Err(usage_error("--parallel conflicts with an explicit --batch in the config's engine args"));
        }
        cfg.set("parallel", J::Int(n));
    }
    if let Some(g) = &a.gpu {
        cfg.set("gpu", g.as_str().into());
    }
    let host = match a.host.filter(|h| !h.is_empty()) {
        Some(h) => h,
        None => string(&cfg, "host").map_err(stop)?.unwrap_or("127.0.0.1").to_owned(),
    };
    let port = port_of(a.port, &cfg).map_err(stop)?;

    let given = a.api_key.clone().or_else(|| env("STRATA_API_KEY"));
    let blank = |k: &Option<String>| k.as_ref().is_some_and(|k| py_strip(k).is_empty());
    let empty = |e: &str| (2, format!("[sfnx] {e}: set a key, or leave it out"));
    if blank(&a.api_key) || blank(&env("STRATA_API_KEY")) {
        return Err(empty("an API key was given but it is empty"));
    }
    let raw = given.map(J::Str).or_else(|| cfg.get("api_key").cloned()).unwrap_or_default();
    let keys = if no_key(&raw) { vec![] } else { key_list(&raw).map_err(|e| empty(&e))? };
    let empty_key = keys.is_empty() && cfg.get("api_key").is_some() && !a.no_api_key && !no_key(&raw);

    drop(listener(&host, port)?); // before the minutes of loading: is the port free?

    let tokenizer = match a.tokenizer.filter(|t| !t.is_empty()) {
        Some(t) => Some(t),
        None => string(&cfg, "tokenizer").map_err(stop)?.map(str::to_owned),
    };
    let dir = PathBuf::from(tokenizer.clone().unwrap_or_default());
    let vocab = join(&dir, "vocab.json");
    if a.sfnx && !vocab.is_file() {
        return Err(usage_error(&format!("the model's tokenizer is missing ({}): \"tokenizer\" in the config names its directory (data/tokenizer)", vocab.display())));
    }
    if tokenizer.is_none() {
        return Err(usage_error("--engine mock needs a tokenizer: name its directory with --tokenizer (data/tokenizer), or \"tokenizer\" in the config"));
    }
    if a.sfnx && a.config.is_none() {
        return Err(usage_error("--engine sfnx needs --config"));
    }

    let gpus = gpu_list(&cfg).map_err(stop)?;
    let cwd = PathBuf::from(string(&cfg, "cwd").map_err(stop)?.unwrap_or("."));
    let log = string(&cfg, "log").map_err(stop)?.map(PathBuf::from);
    let (mut exe, mut engine, mut engine_env, mut spawn, mut sampling, mut requested_slots) = (String::new(), vec![], vec![], None, J::Map(vec![]), 1);
    if a.sfnx {
        let program = string(&cfg, "exe").map_err(stop)?.ok_or_else(|| stop("config: no \"exe\" (the engine to run)"))?;
        exe = text(&absolute(&cwd.join(program)));
        engine_env = child_env(&cfg, own_env(), &gpus).map_err(stop)?;
        sampling = sampling_defaults(&cfg).map_err(stop)?;
        spawn = vision_spawn(&cfg, &cwd, &engine_env, log.clone()).map_err(stop)?;
        engine = engine_args(&cfg).map_err(stop)?;
        requested_slots = slots(&cfg).map_err(stop)?;
    }
    let own = values(&cfg).map_err(config)?;
    numbers(env).map_err(stop)?;
    let allowed_hosts = allowed_hosts(cfg.get("allowed_hosts"), &env("STRATA_ALLOWED_HOSTS").unwrap_or_default()).map_err(config)?;
    let api_monitor = api_monitor(a.api_monitor, &cfg).map_err(config)?;

    let shared_path = a.config.as_ref().map(|c| PathBuf::from(format!("{}.shared-settings.json", c.with_extension("").display())));
    let shared = match &shared_path {
        Some(p) => read_shared(p).map_err(|e| stop(format!("{} (the Chat settings shared with other apps): {e}; fix it or delete the file", p.display())))?,
        None => J::Map(vec![]),
    };
    Ok(Config {
        mock: (!a.sfnx).then(|| Script { texts: a.script, end: String::new(), cycle: a.script_cycle, delay_s: a.script_delay, max_context: MOCK_CONTEXT }),
        host,
        port,
        tokenizer: dir,
        model_name: cfg.get("model_name").filter(|n| n.truthy()).map_or("sfnx".to_owned(), py_str),
        exe,
        engine_args: engine,
        cwd,
        log,
        engine_env,
        silence_s: own.silence_s,
        vision: spawn,
        picture_cache_bytes: own.picture_cache_bytes,
        gpus,
        requested_slots,
        keys,
        allowed_hosts,
        settings: Settings {
            sampling,
            reasoning_effort: own.effort,
            reasoning_budget_tokens: own.budget.max(0),
            reasoning_close_retry: own.close_retry,
            answer_room: own.answer_room,
            fit_max_tokens: a.fit || (!a.no_fit && own.fit),
            repeat_stop_tokens: usize::try_from(own.repeat_stop).unwrap_or(usize::MAX),
            anthropic_think_unasked: own.think_unasked,
        },
        api_monitor,
        shared_path,
        shared,
        empty_key,
    })
}

fn read_shared(path: &Path) -> Result<J, String> {
    match std::fs::read_to_string(path) {
        Ok(s) => clean_shared(&json::loads(&s)?),
        Err(e) if e.kind() == std::io::ErrorKind::NotFound => Ok(J::Map(vec![])),
        Err(e) => Err(e.to_string()),
    }
}

/// `--check-config PATH`: what `make install` runs; what the server would refuse at start, without starting. The context's
/// limit against the model's trained length needs the model itself: the engine refuses that one when it starts.
pub fn check(path: &Path) -> Result<(), String> {
    check_in(path, &root()?).map_err(|e| format!("[sfnx] {e}"))
}

fn check_in(path: &Path, root: &Path) -> Result<(), String> {
    let mut cfg = read(path)?;
    check_keys(&cfg, path)?;
    let at = |e: String| format!("{}: {e}", path.display());
    checkout_paths(&mut cfg, root).map_err(at)?;
    for k in ["exe", "args"] {
        if cfg.get(k).is_none() {
            return Err(at(format!("no \"{k}\" (the engine to run and its arguments)")));
        }
    }
    let args = engine_args(&cfg)?;
    sampling_defaults(&cfg)?;
    values(&cfg).map_err(at)?;
    child_env(&cfg, vec![], &gpu_list(&cfg).map_err(at)?).map_err(at)?;
    string(&cfg, "host").map_err(at)?;
    string(&cfg, "log").map_err(at)?;
    port_of(None, &cfg).map_err(at)?;
    slots(&cfg).map_err(at)?;
    api_monitor(None, &cfg).map_err(at)?;
    allowed_hosts(cfg.get("allowed_hosts"), "").map_err(at)?;
    if let Some(k) = cfg.get("api_key").filter(|k| !no_key(k)) {
        key_list(k).map_err(at)?;
    }
    let arg = |name: &str| args.iter().position(|a| a == name).and_then(|i| args.get(i + 1)).map(String::as_str);

    if let Some(ctx) = arg("--max-context").filter(|c| py_int(c, 10).is_none_or(|n| n <= 0) || !c.bytes().all(|b| b.is_ascii_digit())) {
        return Err(at(format!("--max-context {} is not a number of positions", py_quote(ctx))));
    }
    let given = [arg("--rope-scale").map(J::from), cfg.get("env").and_then(|e| e.get("FNX_ROPE_SCALE")).filter(|s| !s.is_null()).cloned()];
    let scales: Vec<J> = given.into_iter().flatten().collect();
    if let [a, b] = &scales[..]
        && a != b
    {
        let mut both = [py_str(a), py_str(b)];
        both.sort();
        return Err(at(format!("--rope-scale and env FNX_ROPE_SCALE disagree ({})", both.join(" / "))));
    }
    if let Some(s) = scales.first()
        && !to_float(&py_str(s)).is_some_and(|f| f.is_finite() && f >= 1.0)
    {
        return Err(at(format!("rope scale {}: want 1 (off) or a number above 1", py_repr(s))));
    }

    let cwd = PathBuf::from(string(&cfg, "cwd")?.unwrap_or("."));
    vision_spawn(&cfg, &cwd, &vec![], None).map_err(at)?;
    let tok = PathBuf::from(string(&cfg, "tokenizer").map_err(at)?.unwrap_or(""));
    let mut files: Vec<(String, PathBuf)> = ["vocab.json", "merges.txt", "token_type.json", "tokenizer.json", "chat_template.jinja"]
        .map(|n| (format!("tokenizer's {n}"), join(&tok, n)))
        .into();
    files.push(("exe".into(), join(&cwd, string(&cfg, "exe").map_err(at)?.unwrap_or(""))));
    let vision = cfg.get("vision").cloned().unwrap_or_default();
    files.extend(VISION_FILES.iter().filter_map(|k| Some((format!("vision.{k}"), join(&cwd, vision.get(k)?.str()?)))));
    // the engine's own files, as it resolves them: the model's first shard and the draft vocabulary
    files.extend(["--native", "--draft-vocab"].iter().filter_map(|f| Some((f.to_string(), join(&cwd, arg(f)?)))));
    let mut missing: Vec<String> = files.iter().filter(|(_, p)| !p.is_file()).map(|(what, p)| format!("{what} {}", p.display())).collect();
    // "nextn" is the draft layer inside the model's own file; else a directory, or a draft model
    if let Some(mtp) = arg("--mtp").filter(|m| *m != "nextn").map(|m| join(&cwd, m))
        && !(mtp.is_dir() || (mtp.extension().is_some_and(|e| e == "gguf") && mtp.is_file()))
    {
        missing.push(format!("--mtp {}", mtp.display()));
    }
    if !missing.is_empty() {
        return Err(at(format!("missing {}", missing.join("; "))));
    }
    let template = join(&tok, "chat_template.jinja");
    let source = std::fs::read_to_string(&template).map_err(|e| at(format!("{}: {e}", template.display())))?;
    Template::new(&source).and_then(|t| Profile::of(&t)).map(drop).map_err(|e| at(format!("{}: {e}", template.display())))
}

#[cfg(test)]
mod tests {
    use super::*;

    fn j(s: &str) -> J {
        json::loads(s).unwrap()
    }

    struct Folder(PathBuf);

    impl Folder {
        fn new(name: &str) -> Folder {
            let p = std::env::temp_dir().join(format!("sfnx-config-{name}-{}", std::process::id()));
            let _ = std::fs::remove_dir_all(&p);
            std::fs::create_dir_all(&p).unwrap();
            Folder(p.canonicalize().unwrap())
        }
        fn put(&self, name: &str, text: &str) -> String {
            let p = self.0.join(name);
            std::fs::create_dir_all(p.parent().unwrap()).unwrap();
            std::fs::write(&p, text).unwrap();
            super::text(&p)
        }
        fn path(&self, name: &str) -> String {
            super::text(&self.0.join(name))
        }
    }

    impl Drop for Folder {
        fn drop(&mut self) {
            let _ = std::fs::remove_dir_all(&self.0);
        }
    }

    fn checkout() -> PathBuf {
        Path::new(env!("CARGO_MANIFEST_DIR")).parent().unwrap().to_owned()
    }

    /// The config `args` give, with these environment variables.
    fn start(args: &[&str], env: &[(&str, &str)]) -> Result<Config, Refusal> {
        let args: Vec<String> = args.iter().map(|a| a.to_string()).collect();
        build(parse(&args)?, &|k| env.iter().find(|(n, _)| *n == k).map(|(_, v)| v.to_string()))
    }

    fn refusal(r: Result<Config, Refusal>) -> Refusal {
        r.err().expect("a refusal")
    }

    #[test]
    fn bad_json_names_the_place() {
        let d = Folder::new("json");
        let p = d.put("c.json", "{\"args\": [\"--ple-io\" \"mmap\"]}");
        let e = read(Path::new(&p)).unwrap_err();
        assert!(e.contains("is not valid JSON: Expecting ',' delimiter at line 1, column 22. Check"), "{e}");
        d.put("c.json", "\u{feff}{\"args\": [\"--ple-io\", \"mmap\"]}");
        assert_eq!(read(Path::new(&p)).unwrap(), j(r#"{"args": ["--ple-io", "mmap"]}"#));
        d.put("c.json", "[]");
        assert!(read(Path::new(&p)).unwrap_err().contains("a JSON object, not list"));
        assert!(read(Path::new("/none/x.json")).is_err());
    }

    #[test]
    fn unknown_keys_stop_the_start() {
        let check = |s: &str| check_keys(&j(s), Path::new("c.json"));
        check(r#"{"exe": "bin/sfnx", "args": [], "vision": {"exe": "v", "cuda_device": 2}}"#).unwrap();
        for (cfg, named) in [
            (r#"{"exe": "x", "vram_elastic": true, "mtp": false}"#, "mtp, vram_elastic"),
            (r#"{"vision": {"exe": "v", "elastic": true}}"#, "vision.elastic"),
            (r#"{"modle_name": "typo"}"#, "modle_name"),
            (r#"{"vision": "yes"}"#, "must be an object"),
        ] {
            assert!(check(cfg).unwrap_err().contains(named), "{cfg}");
        }
    }

    #[test]
    fn the_shipped_configs_pass() {
        let mut n = 0;
        for f in std::fs::read_dir(checkout().join("serve")).unwrap().flatten().map(|f| f.path()) {
            let name = super::text(&f);
            if name.ends_with(".json") && f.file_name().unwrap().to_string_lossy().starts_with("sfnx") && !name.contains("shared-settings") {
                let cfg = read(&f).unwrap();
                check_keys(&cfg, &f).unwrap();
                engine_args(&cfg).unwrap();
                sampling_defaults(&cfg).unwrap();
                n += 1;
            }
        }
        assert!(n >= 5);
    }

    #[test]
    fn engine_arguments() {
        let args = |s: &str| engine_args(&j(s));
        assert_eq!(args(r#"{"args": ["--vision"], "vision": {"exe": "v"}}"#).unwrap(), ["--vision"]);
        assert!(args(r#"{"args": ["--native", "m.gguf"], "vision": {"exe": "v"}}"#).unwrap_err().contains("--vision"));
        assert_eq!(args(r#"{"args": ["-x"], "parallel": 4}"#).unwrap(), ["-x", "--batch", "4"]);
        assert_eq!(args(r#"{"args": ["-x"], "parallel": 1}"#).unwrap(), ["-x"]);
        for bad in [r#"{"args": [], "parallel": 9}"#, r#"{"args": [], "parallel": true}"#, r#"{"args": ["--batch", "2"], "parallel": 2}"#, r#"{"args": [5]}"#] {
            assert!(args(bad).is_err(), "{bad}");
        }
        for (cfg, want) in [("{}", 300.0), (r#"{"engine_silence_s": 0}"#, 0.0), (r#"{"engine_silence_s": 900}"#, 900.0)] {
            assert_eq!(engine_silence_s(&j(cfg)), Ok(want));
        }
        for bad in ["-1", "\"300\"", "true", "NaN"] {
            assert!(engine_silence_s(&j(&format!("{{\"engine_silence_s\": {bad}}}"))).is_err());
        }
    }

    #[test]
    fn cards_and_environment() {
        let gpus = |s: &str| gpu_list(&j(&format!("{{\"gpu\": {s}}}")));
        assert_eq!([gpus("[0, 1, 2]"), gpus("\"0, 1,\""), gpus("2"), gpus("\"\""), gpus("null")], [vec![0, 1, 2], vec![0, 1], vec![2], vec![], vec![]].map(Ok));
        assert!(gpus("\"a\"").is_err() && gpus("-1").is_err() && gpus("true").is_err());
        let env: Env = vec![("LD_LIBRARY_PATH".into(), "/old".into()), ("A".into(), "1".into())];
        let cfg = j(r#"{"env": {"A": 2, "B": true, "C": 1.5}, "lib_dirs": ["/", "/no/such/dir"]}"#);
        let got = child_env(&cfg, env.clone(), &[2, 0]).unwrap();
        let get = |k: &str| got.iter().find(|(n, _)| n == k).map(|(_, v)| v.as_str());
        assert_eq!([get("A"), get("B"), get("C"), get("LD_LIBRARY_PATH")], [Some("2"), Some("True"), Some("1.5"), Some("/:/old")]);
        assert_eq!([get("CUDA_VISIBLE_DEVICES"), get("CUDA_DEVICE_ORDER")], [Some("2,0"), Some("PCI_BUS_ID")]);
        assert_eq!(child_env(&j("{}"), env.clone(), &[]).unwrap(), env);
    }

    #[test]
    fn the_picture_cache() {
        let of = |s: &str| picture_cache_bytes(&j(s));
        assert_eq!(of("{}"), Ok(256 << 20));
        assert_eq!(of(r#"{"vision": {"exe": "v"}}"#), Ok(256 << 20));
        assert_eq!(of(r#"{"vision": {"cache_mib": 0}}"#), Ok(0));
        assert_eq!(of(r#"{"vision": {"cache_mib": 1024}}"#), Ok(1 << 30));
        for bad in ["-1", "1.5", "\"64\"", "true", "null", "99999999999999999999"] {
            assert!(of(&format!(r#"{{"vision": {{"cache_mib": {bad}}}}}"#)).unwrap_err().contains("cache_mib"), "{bad}");
        }
    }

    #[test]
    fn the_picture_encoders_command() {
        let cfg = j(r#"{"vision": {"exe": "bin/v", "cpu_exe": "../cpu/v", "mmproj": "/m/mm.gguf", "model": "t.gguf", "gpu": true, "max_tokens": 1024, "min_tokens": 768, "cuda_device": 2}}"#);
        let s = vision_spawn(&cfg, Path::new("/w/x"), &vec![("CUDA_VISIBLE_DEVICES".into(), "0,1".into())], None).unwrap().unwrap();
        let tail = ["--mmproj", "/m/mm.gguf", "--model", "/w/x/t.gguf"];
        let limits = ["--max-tokens", "1024", "--min-tokens", "768"];
        assert_eq!(s.args, [&["/w/x/bin/v"][..], &tail, &["--gpu"], &limits].concat());
        assert_eq!(s.fallback.unwrap(), [&["/w/cpu/v"][..], &tail, &limits].concat());
        assert_eq!(s.env, [("CUDA_VISIBLE_DEVICES".to_owned(), "2".to_owned()), ("CUDA_DEVICE_ORDER".into(), "PCI_BUS_ID".into())]);
        let cpu = j(r#"{"vision": {"exe": "v", "cpu_exe": "c", "mmproj": "m", "model": "t", "threads": 6}}"#);
        let s = vision_spawn(&cpu, Path::new("/w"), &vec![], None).unwrap().unwrap();
        assert_eq!((&s.args[5..], s.fallback), (&["--threads".to_owned(), "6".to_owned()][..], None));
        assert!(vision_spawn(&j(r#"{"vision": {}}"#), Path::new("/"), &vec![], None).unwrap().is_none());
        assert!(vision_spawn(&j(r#"{"vision": {"exe": "v", "model": "m"}}"#), Path::new("/"), &vec![], None).err().unwrap().contains("mmproj"));
    }

    #[test]
    fn sampling_block() {
        let get = |s: &str| sampling_defaults(&j(&format!("{{\"sampling\": {s}}}")));
        assert_eq!(get(r#"{"repeat_penalty": 1.1, "repeat_last_n": 256}"#).unwrap(), j(r#"{"repetition_penalty": 1.1, "penalty_last_n": 256}"#));
        assert_eq!(get(r#"{"temperature": 1, "top_k": 20.0, "min_p": null, "seed": 18446744073709551615}"#).unwrap(), j(r#"{"temperature": 1.0, "top_k": 20, "seed": 18446744073709551615}"#));
        assert_eq!(get("null").unwrap(), J::Map(vec![]));
        for key in ["temperature", "top_p", "min_p", "top_k", "presence_penalty", "frequency_penalty", "repetition_penalty", "penalty_last_n", "seed"] {
            for v in ["NaN", "Infinity", "-Infinity", "\"hot\"", "true", "-1"] {
                assert!(get(&format!("{{\"{key}\": {v}}}")).unwrap_err().contains(key), "{key} {v}");
            }
        }
        for bad in [r#"{"temprature": 0.6}"#, r#"{"repeat_penalty": 1.1, "repetition_penalty": 1.2}"#, r#"{"penalty_last_n": 4097}"#, r#"{"seed": 18446744073709551616}"#, r#"{"top_k": 65}"#, "[1]"] {
            assert!(get(bad).is_err(), "{bad}");
        }
        assert_eq!(pairs(&get(r#"{"temperature": 0.6, "top_k": 20}"#).unwrap()), "temperature=0.6, top_k=20");
    }

    #[test]
    fn shared_settings() {
        let d = r#"{"temperature": 1, "top_p": 0.9, "top_k": 10, "seed": 0, "max_tokens": 77, "reasoning_effort": "low", "reasoning_budget_tokens": 0}"#;
        assert_eq!(clean_shared(&j(d)).unwrap(), j(&d.replace("\"temperature\": 1", "\"temperature\": 1.0")));
        assert_eq!(clean_shared(&J::Null).unwrap(), J::Map(vec![]));
        assert_eq!(clean_shared(&j(r#"{"top_p": null, "seed": ""}"#)).unwrap(), J::Map(vec![]));
        for key in ["temperature", "top_p", "top_k", "seed", "max_tokens", "reasoning_budget_tokens"] {
            for v in ["NaN", "Infinity", "-Infinity", "-1", "\"x\"", "true"] {
                assert!(clean_shared(&j(&format!("{{\"{key}\": {v}}}"))).unwrap_err().contains(key), "{key} {v}");
            }
        }
        for (bad, why) in [
            (r#"{"seed": 18446744073709551616}"#, "seed: an integer 0..18446744073709551615"),
            (r#"{"seed": 1.5}"#, "seed"),
            (r#"{"temperature": 9}"#, "temperature: 0..2"),
            (r#"{"temperature": NaN}"#, "temperature: a finite number, not nan"),
            (r#"{"max_tokens": 0}"#, "max_tokens: a positive integer"),
            (r#"{"reasoning_effort": "max"}"#, "none, low"),
            (r#"{"min_p": 0.1}"#, "unknown setting 'min_p'"),
            ("5", "must be an object"),
        ] {
            assert!(clean_shared(&j(bad)).unwrap_err().contains(why), "{bad}");
        }
    }

    #[test]
    fn keys() {
        let list = |s: &str| key_list(&j(s));
        for (v, want) in [("\" s3cret \"", "s3cret"), ("\"s3cret\\r\\n\"", "s3cret"), ("\"two words\"", "two words"), ("12345", "12345"), (r#"["a,b"]"#, "a,b")] {
            assert_eq!(list(v).unwrap(), [want], "{v}");
        }
        assert_eq!(list("\"sk-aaa, sk-bbb\"").unwrap(), ["sk-aaa", "sk-bbb"]);
        assert_eq!(list(r#"["sk-aaa", " sk-bbb "]"#).unwrap(), ["sk-aaa", "sk-bbb"]);
        assert_eq!([list("\"\""), list("null")], [Ok(vec![]), Ok(vec![])]);
        for bad in ["\" \"", "\"\\r\\n\"", "\",\"", "\" , \"", "[]", r#"[""]"#, r#"["a", " "]"#] {
            assert!(list(bad).is_err(), "{bad}");
        }
        assert!(["\"none\"", "\" None \"", "\"NONE\""].iter().all(|v| no_key(&j(v))));
        assert!(!["\"\"", "null", "\"sk-none\"", r#"["none"]"#, "\"none,x\""].iter().any(|v| no_key(&j(v))));
    }

    #[test]
    fn hosts_from_the_config() {
        let of = |v: &str, env: &str| allowed_hosts(Some(&j(v)), env);
        assert_eq!(of("null", "").unwrap(), Vec::<String>::new());
        assert_eq!(of("\"Sfnx.Example.com\"", "").unwrap(), ["sfnx.example.com"]);
        let many = of(r#"["https://a.example.com:8443/x", ".example.org", "*", "box"]"#, "box, nas.lan ,").unwrap();
        assert_eq!(many, ["a.example.com", ".example.org", "*", "box", "nas.lan"]);
        for bad in ["\"*/\"", "\"http://*\"", r#"["bad name"]"#, "5", "[3]", "\"http://\"", "\".\""] {
            assert!(of(bad, "").is_err(), "{bad}");
        }
    }

    #[test]
    fn why_it_cannot_listen() {
        assert!(listen_problem("127.0.0.1", 8080, libc::EADDRINUSE, "in use").contains("already in use"));
        let t = listen_problem("127.0.0.1", 80, libc::EACCES, "Permission denied");
        assert!(!t.contains("already in use") && t.contains("Permission denied") && t.contains("different --port"));
        assert!(listen_problem("10.9.9.9", 8080, libc::EADDRNOTAVAIL, "cannot assign").contains("10.9.9.9 is not an address of this machine"));
    }

    #[test]
    fn the_command_line() {
        let p = |a: &[&str]| parse(&a.iter().map(|s| s.to_string()).collect::<Vec<_>>());
        let a = p(&["--engine", "sfnx", "--port=0", "--tok", "t", "--script", "a", "--script", "- b", "--no-api-monitor", "--script-delay", "0.5"]).ok().unwrap();
        assert!(a.sfnx && a.port == Some(0) && a.tokenizer.as_deref() == Some("t") && a.script == ["a", "- b"] && a.api_monitor == Some(false) && a.script_delay == 0.5);
        for (args, why) in [
            (vec!["--engine", "x"], "invalid choice: 'x'"),
            (vec!["--port", "x"], "invalid int value: 'x'"),
            (vec!["--port"], "expected one argument"),
            (vec!["--host", "--port"], "expected one argument"),
            (vec!["--no-a"], "ambiguous option: --no-a could match --no-api-key, --no-api-monitor"),
            (vec!["--nope"], "unrecognized arguments: --nope"),
            (vec!["x"], "unrecognized arguments: x"),
            (vec!["--script-cycle=1"], "ignored explicit argument '1'"),
        ] {
            let (code, text) = p(&args).err().unwrap();
            assert!(code == 2 && text.contains(why) && text.starts_with("usage:"), "{text}");
        }
        assert_eq!(p(&["-h"]).err().unwrap().0, 0);
    }

    #[test]
    fn the_key_in_the_config() {
        let d = Folder::new("key");
        let run = |cfg: &str, args: &[&str], env: &[(&str, &str)]| {
            let p = d.put("cfg.json", cfg);
            start(&[&["--engine", "mock", "--port", "0", "--tokenizer", "x", "--config", &p][..], args].concat(), env)
        };
        let ok = |cfg, args: &[&str], env: &[(&str, &str)]| run(cfg, args, env).map(|c| (c.keys, c.empty_key)).unwrap();
        assert_eq!(ok(r#"{"api_key": ""}"#, &[], &[]), (vec![], true));
        assert_eq!(ok(r#"{"api_key": "cfg"}"#, &[], &[]), (vec!["cfg".into()], false));
        assert_eq!(ok("{}", &[], &[]), (vec![], false));
        assert_eq!(ok(r#"{"api_key": "none"}"#, &[], &[]), (vec![], false));
        assert_eq!(ok(r#"{"api_key": ""}"#, &["--no-api-key"], &[]), (vec![], false));
        assert_eq!(ok(r#"{"api_key": "cfg"}"#, &[], &[("STRATA_API_KEY", "env")]).0, ["env"]);
        assert_eq!(ok(r#"{"api_key": "cfg"}"#, &["--api-key", "a,b"], &[("STRATA_API_KEY", "env")]).0, ["a", "b"]);
        for (cfg, args, env) in [
            (r#"{"api_key": "   "}"#, vec![], vec![]),
            (r#"{"api_key": "\r\n"}"#, vec![], vec![]),
            (r#"{"api_key": []}"#, vec![], vec![]),
            ("{}", vec!["--api-key", ""], vec![]),
            ("{}", vec!["--api-key= "], vec![]),
            ("{}", vec![], vec![("STRATA_API_KEY", " ")]),
        ] {
            let (code, text) = refusal(run(cfg, &args, &env));
            assert_eq!((code, text.as_str()), (2, "[sfnx] an API key was given but it is empty: set a key, or leave it out"));
        }
    }

    #[test]
    fn a_whole_config() {
        let d = Folder::new("whole");
        for f in ["tok/vocab.json", "engine"] {
            d.put(f, "");
        }
        let cfg = format!(
            r#"{{"exe": "../x/engine", "args": ["--batch", "6", "--vision"], "cwd": "{}", "tokenizer": "tok", "log": "a/../sfnx.log", "port": 0, "gpu": [0, 2],
            "allowed_hosts": "box", "reasoning_effort": "high", "reasoning_budget_tokens": 100.0, "answer_room": false, "reasoning_close_retry": true,
            "fit_max_tokens": false, "anthropic_thinking": "on_request", "repeat_stop_tokens": 0, "sampling": {{"top_k": 5}}, "model_name": "m",
            "vision": {{"exe": "v", "mmproj": "m", "model": "t"}}}}"#,
            d.0.display()
        );
        let p = d.put("cfg.json", &cfg);
        d.put("cfg.shared-settings.json", r#"{"temperature": 0.5}"#);
        let run = |args: &[&str]| start(&[&["--engine", "sfnx", "--config", &p][..], args].concat(), &[("STRATA_ALLOWED_HOSTS", "nas")]);
        let c = run(&[]).unwrap_or_else(|e| panic!("{}", e.1));
        assert_eq!((c.exe, c.cwd, c.log), (super::text(&d.0.parent().unwrap().join("x/engine")), d.0.clone(), Some(d.0.join("sfnx.log"))));
        assert_eq!((c.engine_args.len(), c.requested_slots, c.gpus, c.model_name.as_str()), (3, 6, vec![0, 2], "m"));
        assert_eq!((c.allowed_hosts, c.host.as_str(), c.silence_s, c.api_monitor), (vec!["box".to_owned(), "nas".into()], "127.0.0.1", 300.0, true));
        let s = c.settings;
        assert_eq!((s.reasoning_effort.as_deref(), s.reasoning_budget_tokens, s.reasoning_close_retry, s.answer_room), (Some("high"), 100, true, false));
        assert_eq!((s.fit_max_tokens, s.repeat_stop_tokens, s.anthropic_think_unasked, s.sampling), (false, 0, false, j(r#"{"top_k": 5}"#)));
        assert_eq!((c.shared, c.shared_path), (j(r#"{"temperature": 0.5}"#), Some(d.0.join("cfg.shared-settings.json"))));
        assert!(run(&["--fit-max-tokens"]).ok().unwrap().settings.fit_max_tokens);
        assert!(refusal(run(&["--parallel", "2"])).1.contains("conflicts with an explicit --batch"));
        assert!(refusal(run(&["--parallel", "9"])).1.contains("1..8"));
        d.put("cfg.shared-settings.json", r#"{"temperature": 5}"#);
        let (code, text) = refusal(run(&[]));
        assert!(code == 1 && text.contains("temperature: 0..2; fix it or delete the file"), "{text}");
        d.put("cfg.shared-settings.json", "{}");
        for (from, to, why) in [
            ("\"on_request\"", "\"never\"", "anthropic_thinking must be"),
            ("\"repeat_stop_tokens\": 0", "\"repeat_stop_tokens\": -1", "repeat_stop_tokens"),
            ("100.0", "\"x\"", "reasoning_budget_tokens='x'"),
            ("\"high\"", "\"max\"", "reasoning_effort: none, low"),
            ("\"port\": 0", "\"port\": 70000", "0..65535"),
            ("\"port\": 0", "\"port\": 0, \"api_monitor\": 1", "\"api_monitor\" must be true or false, not 1"),
            ("\"fit_max_tokens\": false", "\"fit_max_tokens\": \"false\"", "\"fit_max_tokens\" must be true or false, not 'false'"),
            ("\"answer_room\": false", "\"answer_room\": 0", "\"answer_room\" must be true or false, not 0"),
            ("\"tok\"", "\"gone\"", "the model's tokenizer is missing"),
            ("\"args\": [", "\"args\": [7, ", "list of strings, not 7"),
        ] {
            d.put("cfg.json", &cfg.replace(from, to));
            assert!(refusal(run(&[])).1.contains(why), "{why}");
        }
    }

    #[test]
    fn an_environment_number_is_a_number() {
        let given = |k: &'static str, v: &'static str| numbers(&move |name: &str| (name == k).then(|| v.to_owned()));
        for (k, v) in [("STRATA_ENGINE_STALL_S", "5m"), ("STRATA_VISION_ENCODE_S", "nan"), ("STRATA_MAX_BODY_MIB", "1GB"), ("STRATA_HTTP_BACKLOG", "lots")] {
            assert!(given(k, v).unwrap_err().starts_with(&format!("{k}={v}: expected a ")));
        }
        for (k, v) in [("STRATA_ENGINE_STALL_S", " 0.5 "), ("STRATA_ENGINE_READY_S", "0"), ("STRATA_MAX_BODY_MIB", "64"), ("STRATA_HTTP_BACKLOG", "")] {
            given(k, v).unwrap();
        }
    }

    #[test]
    fn what_the_start_needs() {
        let taken = listen("127.0.0.1", 0).unwrap();
        let port = taken.local_addr().unwrap().port().to_string();
        let (code, text) = refusal(start(&["--port", &port], &[]));
        assert!(code == 2 && text.contains("already in use"));
        assert!(refusal(start(&["--port", "0"], &[])).1.contains("--engine mock needs a tokenizer"));
        assert!(refusal(start(&["--port", "0", "--engine", "sfnx"], &[])).1.contains("tokenizer is missing (vocab.json)"));
    }

    /// A config whose files are all there, `changes` made to it, and what check says.
    fn checked(d: &Folder, changes: &[(&str, J)]) -> Result<(), String> {
        let mut cfg = J::obj([
            ("exe", d.path("engine").into()),
            ("args", J::List(engine_files(d).into_iter().chain(["--max-context".into(), "262144".into()]).map(J::Str).collect())),
            ("tokenizer", d.path("tok").into()),
            ("sampling", j(r#"{"temperature": 0.6}"#)),
        ]);
        for (k, v) in changes {
            cfg.set(k, v.clone());
        }
        check_in(Path::new(&d.put("cfg.json", &json::dumps(&cfg))), &d.0)
    }

    fn engine_files(d: &Folder) -> Vec<String> {
        ["--native", "model.gguf", "--mtp", "mtp", "--draft-vocab", "vocab.bin"].iter().enumerate().map(|(i, a)| if i % 2 == 0 { a.to_string() } else { d.path(a) }).collect()
    }

    fn files(name: &str) -> Folder {
        let d = Folder::new(name);
        for f in ["tok/vocab.json", "tok/merges.txt", "tok/token_type.json", "tok/tokenizer.json", "tok/chat_template.jinja", "engine", "model.gguf", "vocab.bin"] {
            d.put(f, "");
        }
        std::fs::create_dir(d.0.join("mtp")).unwrap();
        d
    }

    fn args(d: &Folder, more: &[&str]) -> J {
        J::List(engine_files(d).into_iter().chain(more.iter().map(|s| s.to_string())).map(J::Str).collect())
    }

    #[test]
    fn check_refuses_what_the_start_would() {
        let d = files("check");
        let refused = |why: &str, changes: &[(&str, J)]| {
            let e = checked(&d, changes).unwrap_err();
            assert!(e.contains(why), "{why}: {e}");
        };
        let list = |l: &[&str]| J::List(l.iter().map(|s| J::from(*s)).collect());
        refused("unknown config key", &[("modle_name", "x".into())]);
        for (k, v) in [
            ("port", J::Int(70000)),
            ("api_monitor", J::Int(1)),
            ("anthropic_thinking", "never".into()),
            ("repeat_stop_tokens", J::Int(-1)),
            ("reasoning_budget_tokens", "x".into()),
            ("reasoning_effort", "max".into()),
            ("engine_silence_s", "x".into()),
            ("host", J::Int(1)),
            ("log", J::Int(1)),
            ("api_key", " ".into()),
            ("allowed_hosts", J::Int(1)),
            ("gpu", "a".into()),
        ] {
            assert!(checked(&d, &[(k, v)]).is_err(), "{k}");
        }
        refused("--batch", &[("args", args(&d, &["--batch", "x"]))]);
        refused("missing exe", &[("exe", d.path("nope").into())]);
        refused("vocab.json", &[("tokenizer", d.path("none").into())]);
        refused("--native", &[("args", list(&["--native", &d.path("gone.gguf")]))]);
        refused("--mtp", &[("args", list(&["--mtp", &d.path("engine")]))]);
        refused("--draft-vocab", &[("args", list(&["--draft-vocab", &d.path("gone.bin")]))]);
        let vision = J::obj([("exe", d.path("engine").into()), ("cache_mib", J::Int(-1))]);
        refused("cache_mib", &[("args", list(&["--vision"])), ("vision", vision)]);
        refused("needs \"--vision\"", &[("vision", J::obj([("exe", d.path("engine").into())]))]);
        refused("temperature", &[("sampling", j(r#"{"temperature": "hot"}"#))]);
        refused("\"env\" must be an object", &[("env", "x".into())]);
        refused("not a number of positions", &[("args", args(&d, &["--max-context", "lots"]))]);
        for bad in ["0.5", "2x", "nan"] {
            refused("want 1 (off) or a number above 1", &[("args", args(&d, &["--rope-scale", bad]))]);
        }
        refused("want 1 (off) or a number above 1", &[("env", j(r#"{"FNX_ROPE_SCALE": "inf"}"#))]);
        refused("disagree (2 / 4)", &[("args", args(&d, &["--rope-scale", "2"])), ("env", j(r#"{"FNX_ROPE_SCALE": "4"}"#))]);
        std::fs::remove_file(d.0.join("tok/merges.txt")).unwrap();
        refused("merges.txt", &[]);
        d.put("list.json", "[]");
        assert!(check_in(&d.0.join("list.json"), &d.0).unwrap_err().contains("a JSON object"));
    }

    #[test]
    #[ignore = "needs the merge"]
    fn check_takes_a_good_config() {
        let d = files("good");
        for pack in ["tokenizer", "tokenizer-35b", "tokenizer-nano"] {
            d.put("tok/chat_template.jinja", &std::fs::read_to_string(checkout().join("data").join(pack).join("chat_template.jinja")).unwrap());
            checked(&d, &[]).unwrap();
        }
        checked(&d, &[("args", args(&d, &["--max-context", "524288", "--rope-scale", "2"]))]).unwrap();
        checked(&d, &[("env", j(r#"{"FNX_ROPE_SCALE": "1"}"#))]).unwrap();
        checked(&d, &[("args", J::List(["--native", &d.path("model.gguf"), "--mtp", "nextn"].map(J::from).into()))]).unwrap();
        d.put("tok/chat_template.jinja", "{{ messages[0].content }}");
        assert!(checked(&d, &[]).unwrap_err().contains("none this server knows"));
    }

    #[test]
    fn text_as_python_prints_it() {
        for (s, want) in [("a'b", "\"a'b\""), ("a'\"b", "'a\\'\"b'"), ("é\u{a0}\u{ad}\n\\", "'é\\xa0\\xad\\n\\\\'"), ("\u{200b}\u{e0001}日", "'\\u200b\\U000e0001日'")] {
            assert_eq!(py_quote(s), want);
        }
        assert_eq!(py_repr(&j(r#"{"a": [1, 2.0, null, true, "x"], "b": -Infinity}"#)), "{'a': [1, 2.0, None, True, 'x'], 'b': -inf}");
        assert_eq!([to_float(" 1e3 "), to_float("1_0.5"), to_float("_1"), to_float("1x"), to_float("")], [Some(1000.0), Some(10.5), None, None, None]);
    }

    #[test]
    fn paths() {
        let d = Folder::new("paths");
        d.put("real/dir/f", "");
        std::os::unix::fs::symlink(d.0.join("real/dir"), d.0.join("link")).unwrap();
        assert_eq!(resolve(&d.0.join("link/../gone/./x")), d.0.join("real/gone/x"));
        assert_eq!(absolute(Path::new("/a/link/../b/./c")), Path::new("/a/b/c"));
        let mut cfg = j(r#"{"cwd": "link", "tokenizer": "../t", "log": "/var/x.log"}"#);
        checkout_paths(&mut cfg, &d.0).unwrap();
        assert_eq!(cfg.get("cwd").and_then(J::str), Some(super::text(&d.0.join("real/dir")).as_str()));
        assert_eq!(cfg.get("tokenizer").and_then(J::str), Some(super::text(&d.0.join("real/t")).as_str()));
    }
}
