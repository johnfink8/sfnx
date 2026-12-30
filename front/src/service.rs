//! One request from its messages to its events: the prompt planned, the engine run, the reply read.
use crate::config::{PENALTY_LAST_N_MAX, SEED_MAX};
use crate::contract::{Cancel, Encoded, Engine, Event, Figures, Flow, GenRequest, ImageSource, Parser, Step, Vision, still_here};
use crate::convert::{Calls, Chat, LATE_NOTE, OWN_BUDGETS, Picture, images_of};
use crate::error::{Error, Result};
use crate::fields::{self, given, number, refuse, unsupported, whole};
use crate::files::Files;
use crate::json;
use crate::literals::Literals;
use crate::monitor::Bounded;
use crate::profile::{Output, Profile};
use crate::reply::{Detokenizer, StopMatcher, in_open_code, stop_strings};
use crate::state::{RECORDS, Field, Live, Record, State, now};
use crate::telemetry::Telemetry;
use crate::template::Template;
use crate::tokenizer::{Kept, Tokenizer};
use crate::value::{J, round};
use rustc_hash::FxHashMap;
use std::collections::VecDeque;
use std::fs;
use std::io::{self, Read, Write};
use std::os::unix::fs::OpenOptionsExt;
use std::path::{Path, PathBuf};
use std::sync::{Arc, Condvar, Mutex, MutexGuard};
use std::time::{Duration, Instant};

/// The tokens the engine keeps free at the end of the context.
const CTX_SLACK: usize = 8;
/// From this max_tokens on, thinking without a budget is closed early enough to leave room to answer.
const ANSWER_ROOM_MIN_CAP: usize = 1024;
const ANSWER_RESERVE_MIN: usize = 512;
/// How often one reply may quote a stop token in an open code span and go on.
const LITERAL_STOPS_PER_REPLY: usize = 4;
const QUEUE_BEAT: Duration = Duration::from_secs(10);
/// A tool argument held back until it is whole leaves the stream quiet: a keep-alive is due at least this often.
const KEEPALIVE: Duration = Duration::from_secs(10);
/// The answer to an upload, or to a file's id, of a server whose config has no "files".
pub const NO_UPLOADS: &str = "this server keeps no uploaded files (\"files\" in its config turns them on): send the picture itself";
const STARTING: &str = "the engine is starting (a minute or two); try again shortly";

/// A journal line. The journal going away must not end a request.
macro_rules! say {
    ($($t:tt)*) => {{
        let line = format!("[sfnx] {}\n", format_args!($($t)*));
        let _ = std::io::Write::write_all(&mut std::io::stdout().lock(), line.as_bytes());
    }};
}

/// The run config's settings for requests.
#[derive(Clone, Debug)]
pub struct Settings {
    /// The config's `sampling` block, checked and under its canonical names (a J::Map).
    pub sampling: J,
    pub reasoning_effort: Option<String>,
    /// 0: none.
    pub reasoning_budget_tokens: i128,
    pub reasoning_close_retry: bool,
    pub answer_room: bool,
    pub fit_max_tokens: bool,
    /// 0: off.
    pub repeat_stop_tokens: usize,
    pub anthropic_think_unasked: bool,
}

/// What a running request sends its API.
#[derive(Clone, Debug)]
pub enum Out {
    Event(Event),
    /// Nothing to say yet: a keep-alive is due.
    Ping,
    Done(Done),
}

#[derive(Clone, Debug, Default)]
pub struct Done {
    /// "stop", "length" or "cancel".
    pub finish: String,
    pub completion_tokens: usize,
    pub reused: u64,
    /// llama.cpp's timings (a J::Map), or J::Null.
    pub timings: J,
    pub reasoning_tokens: usize,
    pub stop_sequence: Option<String>,
}

/// The pictures of a prompt in one file, gone once no request and no later turn needs it.
struct Pictures {
    /// Where the engine opens it.
    path: PathBuf,
    /// The file itself when it is in memory: it has no name, so it lasts as long as this.
    memory: Option<fs::File>,
    keys: Vec<String>,
    bytes: u64,
}

/// How many files may be kept for a conversation's next turn: each is an open file, of the 1,024 a process usually gets.
const JOINED_FILES: usize = 64;

/// The last prompts' pictures: every turn of a conversation names the same ones again, at ~12 MB each.
struct Joined {
    kept: Mutex<VecDeque<Arc<Pictures>>>,
    /// What they may hold in all.
    room: u64,
}

impl Joined {
    fn new(room: u64) -> Joined {
        Joined { kept: Mutex::default(), room }
    }

    fn get(&self, dir: &Path, encoded: &[Encoded]) -> io::Result<Arc<Pictures>> {
        let keys = picture_keys(encoded);
        let mut kept = self.kept.lock().unwrap_or_else(|e| e.into_inner());
        let at = kept.iter().position(|p| p.keys == keys);
        if let Some(had) = at.and_then(|i| kept.remove(i)).filter(|p| p.path.is_file()) {
            kept.push_back(had.clone());
            return Ok(had);
        }
        drop(kept);
        let new = Arc::new(join_pictures(dir, encoded, keys)?);
        if new.bytes > self.room {
            return Ok(new);
        }
        let mut kept = self.kept.lock().unwrap_or_else(|e| e.into_inner());
        // a conversation's next turn has the pictures of this one: the shorter file is not asked for again
        kept.retain(|p| !new.keys.starts_with(&p.keys));
        kept.push_back(new.clone());
        while kept.len() > JOINED_FILES || kept.iter().map(|p| p.bytes).sum::<u64>() > self.room {
            kept.pop_front();
        }
        Ok(new)
    }

    fn clear(&self) {
        self.kept.lock().unwrap_or_else(|e| e.into_inner()).clear();
    }
}

fn picture_keys(encoded: &[Encoded]) -> Vec<String> {
    encoded.iter().map(|(p, _)| p.file_stem().unwrap_or_default().to_string_lossy().chars().take(16).collect()).collect()
}

impl Drop for Pictures {
    fn drop(&mut self) {
        if self.memory.is_none()
            && let Err(e) = fs::remove_file(&self.path)
            && e.kind() != io::ErrorKind::NotFound
        {
            say!("could not delete {}: {e}", self.path.display());
        }
    }
}

/// A request ready to run.
pub struct Plan {
    pub ids: Vec<u32>,
    pub thinking: bool,
    pub max_new: usize,
    /// Those the model may call.
    pub tools: J,
    /// The request's fields but for its conversation: sampling, stop strings, thinking budget.
    pub req: J,
    calls: Calls,
    keep: Option<usize>,
    pictures: Option<Arc<Pictures>>,
}

/// One holder at a time: a request alone on the engine, a picture being encoded, an engine being started.
#[derive(Default)]
struct Gate {
    held: Mutex<bool>,
    freed: Condvar,
}

struct Turn<'a>(&'a Gate);

impl Gate {
    fn enter(&self, wait: Duration) -> Option<Turn<'_>> {
        let held = self.held.lock().unwrap_or_else(|e| e.into_inner());
        let (mut held, _) = self.freed.wait_timeout_while(held, wait, |h| *h).unwrap_or_else(|e| e.into_inner());
        if *held {
            return None;
        }
        *held = true;
        Some(Turn(self))
    }
}

impl Drop for Turn<'_> {
    fn drop(&mut self) {
        *self.0.held.lock().unwrap_or_else(|e| e.into_inner()) = false;
        self.0.freed.notify_one();
    }
}

/// Counted as queued until dropped.
struct Queued<'a>(&'a Service);

impl<'a> Queued<'a> {
    fn new(svc: &'a Service) -> Queued<'a> {
        svc.state().queued += 1;
        Queued(svc)
    }
}

impl Drop for Queued<'_> {
    fn drop(&mut self) {
        self.0.state().queued -= 1;
    }
}

pub struct Parts {
    pub engine: Arc<dyn Engine>,
    pub vision: Option<Arc<dyn Vision>>,
    /// What the prompts' pictures kept for the next turn may hold; 0: none are kept.
    pub picture_cache_bytes: u64,
    /// The uploaded pictures; None: this server takes none.
    pub files: Option<Files>,
    pub tok: Arc<Tokenizer>,
    pub template: Template,
    pub profile: &'static Profile,
    pub model: String,
    pub settings: Settings,
    pub requested_slots: usize,
    pub api_monitor: bool,
    /// A key is asked for (/health says so).
    pub api_key: bool,
    /// The Chat settings shared with other apps, checked (a J::Map), and the file they are kept in.
    pub shared: J,
    pub shared_path: Option<PathBuf>,
    pub telemetry: Option<Arc<Telemetry>>,
}

pub struct Service {
    pub parts: Parts,
    pub(crate) caps: J,
    pub(crate) state: Mutex<State>,
    literals: Literals,
    kept: Kept,
    turn: Gate,
    joined: Joined,
    /// The stop tokens, and each one's spelling as plain text.
    stops: FxHashMap<u32, Vec<u32>>,
    keep_empty: bool,
    literal_stops: usize,
    debug: bool,
}

/// Random hex digits.
pub fn hex_id(n: usize) -> String {
    let mut raw = vec![0u8; n.div_ceil(2)];
    fs::File::open("/dev/urandom").and_then(|mut f| f.read_exact(&mut raw)).expect("/dev/urandom can be read");
    let mut out: String = raw.iter().map(|b| format!("{b:02x}")).collect();
    out.truncate(n);
    out
}

fn env_is(name: &str, value: &str) -> bool {
    std::env::var(name).is_ok_and(|v| v == value)
}

/// The model card's sampling for a thinking state: used when nobody says otherwise.
fn card_sampling(card: &str, thinking: bool) -> Vec<(&'static str, J)> {
    match (card, thinking) {
        ("qwen4exp" | "qwen4", true) => vec![("temperature", J::Float(1.0)), ("top_p", J::Float(0.95)), ("top_k", J::Int(20))],
        ("qwen4exp" | "qwen4", false) => {
            vec![("temperature", J::Float(0.7)), ("top_p", J::Float(0.8)), ("top_k", J::Int(20)), ("presence_penalty", J::Float(1.5))]
        }
        ("nano", _) => vec![("temperature", J::Float(1.0)), ("min_p", J::Float(0.005))],
        _ => vec![],
    }
}

/// A request's sampling fields in their types and ranges, llama.cpp's names under OpenAI's.
fn check_sampling(req: &mut J) -> Result<()> {
    if given(req, "logit_bias").is_some_and(J::truthy) {
        return Err(unsupported("logit_bias", "logit_bias is not supported"));
    }
    if whole(req, "n", "")?.is_some_and(|n| n != 1) {
        return Err(unsupported("n", "n must be 1: this server writes one answer to a request"));
    }
    if fields::flag(req, "logprobs", "")? == Some(true) {
        return Err(unsupported("logprobs", "logprobs are not supported"));
    }
    if whole(req, "top_logprobs", "")?.is_some_and(|n| n != 0) {
        return Err(unsupported("top_logprobs", "top_logprobs are not supported"));
    }
    let ranges = [("temperature", 0.0, 2.0), ("top_p", 0.0, 1.0), ("min_p", 0.0, 1.0), ("presence_penalty", -2.0, 2.0), ("frequency_penalty", -2.0, 2.0)];
    for (key, low, high) in ranges {
        if let Some(n) = number(req, key, "")?.filter(|n| !(low..=high).contains(n)) {
            return Err(refuse(key, format!("{key} must be from {low} to {high}, not {n}")));
        }
    }
    for key in ["repetition_penalty", "repeat_penalty"] {
        if let Some(n) = number(req, key, "")?.filter(|n| *n <= 0.0 || !n.is_finite()) {
            return Err(refuse(key, format!("{key} must be above 0, not {n}")));
        }
    }
    // -1 is no limit to vLLM's top_k and a random seed to llama.cpp; its -1 for the window is the whole context, more
    // than the engine keeps
    for (key, low, high) in [("top_k", -1, i128::MAX), ("penalty_last_n", 0, PENALTY_LAST_N_MAX), ("repeat_last_n", 0, PENALTY_LAST_N_MAX), ("seed", -1, SEED_MAX)] {
        if let Some(n) = whole(req, key, "")?.filter(|n| !(low..=high).contains(n)) {
            return Err(refuse(key, if n < low { format!("{key} must be at least {low}, not {n}") } else { format!("{key} must be at most {high}, not {n}") }));
        }
    }
    for (theirs, ours) in [("repeat_penalty", "repetition_penalty"), ("repeat_last_n", "penalty_last_n")] {
        if let (Some(v), None) = (given(req, theirs).cloned(), given(req, ours)) {
            req.set(ours, v);
        }
    }
    Ok(())
}

/// A file in memory without a name, and the path under which the engine opens it. Not in /dev/shm: systemd-logind deletes
/// a user's files there when the user's last login ends (RemoveIPC), whoever still needs them.
#[cfg(target_os = "linux")]
fn memory_file() -> io::Result<(fs::File, PathBuf)> {
    use std::os::fd::{AsRawFd, FromRawFd};
    let fd = unsafe { libc::memfd_create(c"sfnx-pictures".as_ptr(), libc::MFD_CLOEXEC) };
    if fd < 0 {
        return Err(io::Error::last_os_error());
    }
    // SAFETY: just made, and nobody else's.
    let f = unsafe { fs::File::from_raw_fd(fd) };
    let path = PathBuf::from(format!("/proc/{}/fd/{}", std::process::id(), f.as_raw_fd()));
    Ok((f, path))
}

#[cfg(not(target_os = "linux"))]
fn memory_file() -> io::Result<(fs::File, PathBuf)> {
    Err(io::ErrorKind::Unsupported.into())
}

fn join_pictures(dir: &Path, encoded: &[Encoded], keys: Vec<String>) -> io::Result<Pictures> {
    let mut bytes = 0;
    for (p, _) in encoded {
        bytes += fs::metadata(p)?.len();
    }
    // made first, so a file written half way is deleted as well
    let mut out = Pictures { path: dir.join(format!("req-{}.sve", hex_id(12))), memory: None, keys, bytes };
    let mut on_disk;
    let f = match memory_file() {
        Ok((f, path)) => {
            out.path = path;
            out.memory.insert(f)
        }
        Err(e) => {
            if e.kind() != io::ErrorKind::Unsupported {
                say!("no file in memory for the pictures ({e}): written to {}", out.path.display());
            }
            on_disk = fs::OpenOptions::new().write(true).create_new(true).mode(0o600).open(&out.path)?;
            &mut on_disk
        }
    };
    for (p, _) in encoded {
        io::copy(&mut fs::File::open(p)?, f)?;
    }
    f.flush()?;
    Ok(out)
}

/// An uploaded file that turned out to be gone, with the field that names it.
fn at_field(e: Error, pictures: &[Picture]) -> Error {
    let Error::NoFile { id: gone, at: None } = e else { return e };
    let at = pictures.iter().find_map(|p| match p {
        Picture::Uploaded { id, at } if *id == gone => Some(at.clone()),
        _ => None,
    });
    Error::NoFile { id: gone, at }
}

fn is_url(source: &str) -> bool {
    source.starts_with("http://") || source.starts_with("https://")
}

impl Service {
    /// Deletes the pictures kept for later turns: the server ends.
    pub fn close(&self) {
        self.joined.clear();
    }

    pub fn new(parts: Parts) -> std::result::Result<Arc<Service>, String> {
        let mut stops = FxHashMap::default();
        for t in parts.profile.stop_tokens {
            let (id, text) = (encode(&parts.tok, t), encode_plain(&parts.tok, t));
            let [id] = id[..] else { return Err(format!("the tokenizer has no single token for {t}")) };
            stops.insert(id, text);
        }
        Ok(Arc::new(Service {
            literals: Literals::new(&parts.tok.controls, parts.profile.tool_response_wrap)?,
            caps: crate::profile::capabilities(&parts.template),
            state: Mutex::new(State::new(parts.shared.clone())),
            kept: Kept::default(),
            turn: Gate::default(),
            joined: Joined::new(parts.picture_cache_bytes),
            stops,
            keep_empty: env_is("STRATA_KEEP_EMPTY_TURNS", "1"),
            literal_stops: if env_is("STRATA_LITERAL_STOP", "0") { 0 } else { LITERAL_STOPS_PER_REPLY },
            debug: std::env::var("STRATA_DEBUG").is_ok_and(|v| !v.is_empty()),
            parts,
        }))
    }

    pub(crate) fn state(&self) -> MutexGuard<'_, State> {
        self.state.lock().unwrap_or_else(|e| e.into_inner())
    }

    // ---------------------------------------------------------------------------------------------- starting again
    fn vision_down(&self) -> bool {
        self.parts.vision.as_ref().is_some_and(|v| !v.alive())
    }

    fn running(&self) -> bool {
        self.parts.engine.alive() && !self.vision_down()
    }

    /// The caller holds the turn.
    fn ensure_loaded(&self) -> Result<()> {
        let engine = &self.parts.engine;
        let mut vision_started = None;
        // the encoder first, as at a start: on the GPU it takes its memory before the engine sizes its cache
        if let Some(v) = self.parts.vision.as_ref().filter(|v| !v.alive()) {
            say!("starting the vision encoder ...");
            v.restart().map_err(|e| Error::EngineDied(format!("the vision encoder failed to start: {e}")))?;
            vision_started = Some(v);
        }
        if engine.alive() {
            return Ok(());
        }
        let code = engine.exit_code().map_or("unknown".to_owned(), |c| c.to_string());
        say!("the engine had stopped (exit code {code}); starting it again (a minute or two) ...");
        if let Err(e) = engine.restart() {
            if let Some(v) = vision_started {
                v.unload();
            }
            return Err(e);
        }
        say!("the engine is running again");
        Ok(())
    }

    fn wait_turn(&self) -> Turn<'_> {
        loop {
            if let Some(t) = self.turn.enter(Duration::from_secs(3600)) {
                return t;
            }
        }
    }

    /// The engine (and the picture encoder) running, started again if one had stopped. `record`: see `run`.
    pub fn load(&self, record: Option<&str>) -> Result<()> {
        self.state().last_request_at = Some(now());
        if self.running() {
            return Ok(());
        }
        let waiting = Instant::now();
        let queued = Queued::new(self);
        let _turn = self.wait_turn();
        drop(queued);
        let loading = Instant::now();
        self.with_record(record, |r| {
            r.add("queue_s", (loading - waiting).as_secs_f64());
            r.set("state", J::from("loading"));
        });
        let out = self.ensure_loaded();
        self.with_record(record, |r| {
            r.add("load_s", loading.elapsed().as_secs_f64());
            r.set("state", J::from("queued"));
        });
        out
    }

    // ---------------------------------------------------------------------------------------------- the request's fields
    /// The thinking level of a request that names none.
    pub fn effort_default(&self) -> Option<String> {
        let shared = self.state().shared.get("reasoning_effort").and_then(J::str).map(str::to_owned);
        shared.or_else(|| self.parts.settings.reasoning_effort.clone())
    }

    /// The request with the shared thinking level and max tokens where it has none of its own.
    pub fn with_shared(&self, mut req: J, anthropic: bool) -> J {
        let has = |req: &J, k: &str| given(req, k).is_some();
        if let Some(n) = self.state().shared.get("max_tokens").cloned()
            && !has(&req, "max_tokens")
            && !has(&req, "max_completion_tokens")
        {
            req.set("max_tokens", n);
        }
        let Some(effort) = self.effort_default() else { return req };
        // null: the field is not there; an object without a level can take one
        let open = |req: &J, k: &str| given(req, k).is_none_or(|v| v.map().is_some() && given(v, "effort").is_none());
        if anthropic {
            if !has(&req, "thinking") && open(&req, "output_config") {
                if effort == "none" {
                    req.set("thinking", J::obj([("type", J::from("disabled"))]));
                } else {
                    let mut config = given(&req, "output_config").cloned().unwrap_or(J::Map(vec![]));
                    config.set("effort", J::from(effort));
                    req.set("output_config", config);
                }
            }
            return req;
        }
        let named = given(&req, "chat_template_kwargs").is_some_and(|k| {
            // asked to think, it does: a default of none gives way
            has(k, "reasoning_effort") || given(k, "enable_thinking").is_some_and(|on| on != &J::Bool(true) || effort == "none")
        });
        if !has(&req, "reasoning_effort") && !named && open(&req, "reasoning") {
            req.set("reasoning_effort", J::from(effort));
        }
        req
    }

    /// The most tokens a request may think (None: no budget): its own field, else the config's; 0 or less turns it off.
    fn reasoning_budget(&self, req: &J) -> Result<Option<usize>> {
        let n = whole(req, "reasoning_budget_tokens", "")?.unwrap_or(self.parts.settings.reasoning_budget_tokens);
        Ok((n > 0).then(|| usize::try_from(n).unwrap_or(usize::MAX)))
    }

    /// Refuses a bad budget, stop string or sampling field; returns the request with llama.cpp's names resolved.
    pub fn check_request(&self, mut req: J) -> Result<J> {
        for key in ["model", "user"] {
            fields::text(&req, key, "")?;
        }
        fields::object(&req, "metadata", "")?;
        fields::flag(&req, "store", "")?;
        for key in OWN_BUDGETS {
            whole(&req, key, "")?;
        }
        // one name for it, or the shared settings' own would come first
        if let (Some(n), None) = (given(&req, OWN_BUDGETS[1]).cloned(), given(&req, OWN_BUDGETS[0])) {
            req.set(OWN_BUDGETS[0], n);
        }
        stop_strings(&req)?;
        check_sampling(&mut req)?;
        Ok(req)
    }

    /// The sampling of a request: its own fields over the shared Chat settings, the config's block and the model card's.
    pub(crate) fn sampling(&self, req: &J, thinking: bool) -> J {
        // the mock engine reports no facts, and has no model card
        let card = if self.parts.engine.info().truthy() { card_sampling(self.parts.profile.model_card, thinking) } else { vec![] };
        let mut out = J::Map(card.into_iter().map(|(k, v)| (k.to_owned(), v)).collect());
        let shared = self.state().shared.clone();
        for layer in [&self.parts.settings.sampling, &shared, req] {
            out.update(layer.map().unwrap_or_default().iter().filter(|(_, v)| !v.is_null()).cloned());
        }
        out
    }

    // ---------------------------------------------------------------------------------------------- the prompt
    /// The rendered and tokenized prompt. Control tokens spelled inside a message stay text: only the template's count.
    fn encode_prompt(&self, mut messages: Vec<J>, mut tools: J, kwargs: &J, store: bool) -> Result<Vec<u32>> {
        let changed = self.literals.mark(&mut messages, &mut tools);
        let tools = self.parts.profile.tools(tools);
        let kwargs = self.parts.profile.kwargs(kwargs)?;
        let prompt = self.parts.template.render(messages, tools, kwargs, self.keep_empty).map_err(Error::Invalid)?;
        let (prompt, plain) = if changed { self.literals.restore(&prompt) } else { (prompt, vec![]) };
        Ok(self.kept.encode(&self.parts.tok, prompt, plain, store))
    }

    /// The prompt's length with its pictures.
    pub fn count_tokens(&self, chat: Chat, cancel: &Cancel) -> Result<usize> {
        self.read_prompt(chat.messages, chat.tools, &chat.kwargs, None, false, cancel).map(|p| p.ids.len())
    }

    /// The prompt's ids, `force` after them, and its pictures, encoded. `store`: the next turn's prompt starts with it.
    fn read_prompt(&self, mut messages: Vec<J>, tools: J, kwargs: &J, force: Option<&str>, store: bool, cancel: &Cancel) -> Result<Prompt<'_>> {
        let mut fetched = FxHashMap::default();
        self.note_unreadable(&mut messages, &mut fetched, cancel)?;
        let images = images_of(&messages);
        let text = self.encode_prompt(messages, tools, kwargs, store)?;
        let mut ids = text.clone();
        if let Some(f) = force {
            ids.extend(encode(&self.parts.tok, f));
        }
        if images.is_empty() {
            return Ok(Prompt { text, ids, encoded: vec![], turn: None });
        }
        let Some(vision) = &self.parts.vision else {
            return Err(Error::invalid(
                "this server was started without the vision encoder (the config's \"vision\" section), so it cannot read images",
            ));
        };
        // downloaded before the turn is taken: a slow server must not hold every other request
        let sources = images.iter().map(|p| self.fetch(p, &mut fetched, cancel)).collect::<Result<Vec<_>>>()?;
        // the encoder and the engine must not both run on the GPU
        let turn = Some(self.picture_turn(cancel)?);
        let encoded = vision.encode_all(&sources, cancel).map_err(|e| at_field(e, &images))?;
        ids = self.place_pictures(ids, &encoded)?;
        Ok(Prompt { text, ids, encoded, turn })
    }

    /// Whether the reply may open with thinking: unless the request turned it off, in a template that can.
    fn thinks(&self, kwargs: &J) -> bool {
        kwargs.get("enable_thinking") != Some(&J::Bool(false)) || self.parts.profile.no_thinking.is_some()
    }

    /// Where the prompt's closing run of `notes` late notes starts.
    fn notes_start(&self, notes: usize, ids: &[u32]) -> Result<Option<usize>> {
        // Mistral's notes join the user turn before them: they have no turn of their own
        if notes == 0 || self.parts.profile.output == Output::Mistral {
            return Ok(None);
        }
        // each note opens one turn, and the reply's header opens the last
        let turn = self.parts.profile.turn_id;
        let at = ids.iter().enumerate().rev().filter(|(_, t)| **t == turn).nth(notes);
        at.map(|(i, _)| Some(i)).ok_or_else(|| Error::Invalid(format!("the prompt has too few turn starts for {notes} closing notes and the reply")))
    }

    /// The turn for a picture; ClientGone when the client leaves while waiting for it.
    fn picture_turn(&self, cancel: &Cancel) -> Result<Turn<'_>> {
        loop {
            if let Some(t) = self.turn.enter(Duration::from_millis(250)) {
                return Ok(t);
            }
            still_here(cancel)?;
        }
    }

    fn fetch(&self, picture: &Picture, fetched: &mut FxHashMap<String, ImageSource>, cancel: &Cancel) -> Result<ImageSource> {
        still_here(cancel)?;
        let source = match picture {
            Picture::Source(s) => s.as_str(),
            Picture::Uploaded { id, at } => {
                let files = self.parts.files.as_ref().ok_or_else(|| unsupported(at, NO_UPLOADS))?;
                // held from here on: a tool's picture is asked for twice, and must not expire in between
                if let Some(had) = fetched.get(id) {
                    return Ok(had.clone());
                }
                let got = files.named(id).map(ImageSource::Stored).map_err(|e| at_field(e, std::slice::from_ref(picture)))?;
                fetched.insert(id.clone(), got.clone());
                return Ok(got);
            }
        };
        if !is_url(source) {
            return Ok(ImageSource::Named(source.to_owned()));
        }
        if let Some(had) = fetched.get(source) {
            return Ok(had.clone());
        }
        let got = ImageSource::Bytes(Arc::new(crate::vision::download(source)?));
        fetched.insert(source.to_owned(), got.clone());
        Ok(got)
    }

    /// A picture a tool returned that this server cannot read becomes a note in its place: clients resend the whole
    /// history, so a refusal would fail every later request of the conversation. A picture the user sends is refused, and
    /// so is an id that names no file: the client can upload that one again.
    fn note_unreadable(&self, messages: &mut [J], fetched: &mut FxHashMap<String, ImageSource>, cancel: &Cancel) -> Result<()> {
        for m in messages.iter_mut().filter(|m| m.get("role").and_then(J::str) == Some("tool")) {
            let J::Map(m) = m else { continue };
            let Some((_, J::List(content))) = m.iter_mut().find(|(k, _)| k == "content") else { continue };
            for item in content.iter_mut() {
                let Some(picture) = Picture::of(item) else { continue };
                let read = match &self.parts.vision {
                    None => match &picture {
                        Picture::Uploaded { at, .. } => Err(unsupported(at, NO_UPLOADS)),
                        Picture::Source(_) => Err(Error::invalid("this server has no image encoder")),
                    },
                    Some(v) => self.fetch(&picture, fetched, cancel).and_then(|src| {
                        let _turn = self.picture_turn(cancel)?;
                        v.encode_all(&[src], cancel).map(|_| ()).map_err(|e| at_field(e, std::slice::from_ref(&picture)))
                    }),
                };
                match read {
                    Ok(()) => {}
                    Err(Error::Invalid(why)) => {
                        say!("a picture a tool returned was left out of the prompt: {why}");
                        *item = J::obj([("type", J::from("text")), ("text", J::from(format!("[image omitted: {why}]")))]);
                    }
                    Err(e) => return Err(e),
                }
            }
        }
        Ok(())
    }

    /// Each image marker the template wrote, once per embedding row of its picture.
    fn place_pictures(&self, ids: Vec<u32>, encoded: &[Encoded]) -> Result<Vec<u32>> {
        let (tok, prof) = (&self.parts.tok, self.parts.profile);
        let pad = encode(tok, prof.image_pad)[0];
        let start = prof.image_start.map(|s| encode(tok, s)[0]);
        let end = prof.image_end.map(|s| encode(tok, s)).unwrap_or_default();
        let literal = encode_plain(tok, prof.image_pad);
        let mismatch = || Error::invalid("the prompt and its images do not match");
        let mut left = encoded.iter();
        let mut out = Vec::with_capacity(ids.len() + encoded.iter().map(|e| e.1).sum::<usize>());
        for (j, t) in ids.iter().enumerate() {
            if *t != pad {
                out.push(*t);
            } else if start.is_none_or(|s| j > 0 && ids[j - 1] == s) {
                let (_, rows) = left.next().ok_or_else(mismatch)?;
                out.extend(std::iter::repeat_n(pad, *rows));
                out.extend_from_slice(&end);
            } else {
                out.extend_from_slice(&literal);
            }
        }
        if left.next().is_some() { Err(mismatch()) } else { Ok(out) }
    }

    /// `max_new`: None for the rest of the context.
    pub fn prepare(&self, chat: Chat, mut req: J, max_new: Option<i128>, calls: Calls, cancel: &Cancel) -> Result<Plan> {
        let callable = J::List(chat.callable());
        let Chat { messages, tools, kwargs, .. } = chat;
        let notes = messages.iter().rev().take_while(|m| m.get(LATE_NOTE).is_some_and(J::truthy)).count();
        let thinking = self.thinks(&kwargs);
        let force = calls.force.as_deref().filter(|_| !thinking);
        // the turn is kept until the pictures' files are joined, as another request's pictures can push these out
        let Prompt { text, ids, encoded, turn } = self.read_prompt(messages, tools, &kwargs, force, true, cancel)?;
        let engine = &self.parts.engine;
        let ctx = match engine.max_context() {
            0 if engine.starting() || engine.known_context() == 0 => return Err(Error::EngineStarting(STARTING.into())),
            // a restart failed: planned against the last context, so the request reaches run(), which starts it again
            0 => engine.known_context(),
            n => n,
        };
        let fit = self.parts.settings.fit_max_tokens;
        let room = ctx.saturating_sub(CTX_SLACK + ids.len());
        let asked = max_new.map(|n| usize::try_from(n).unwrap_or(usize::MAX));
        let refuse = |m: String| {
            // a prompt refused for its length does not come back unchanged
            self.kept.forget(&text);
            Err(Error::Param { message: format!("request exceeds the context window: {m}"), param: None, code: Some("context_length_exceeded".to_owned()) })
        };
        let max_new = match asked {
            None if room > 0 => room,
            Some(n) if n <= room => n,
            None => return refuse(format!("prompt ({} tokens) leaves no room to answer in the context ({ctx}); requests are never truncated", ids.len())),
            Some(_) if fit && room == 0 => {
                return refuse(format!("prompt ({} tokens) leaves no room to answer in the context ({ctx}); requests are never truncated", ids.len()));
            }
            Some(n) if !fit => {
                return refuse(format!(
                    "prompt ({} tokens) + max tokens ({n}) exceeds the context ({ctx}); requests are never truncated. Send a smaller max_tokens \
                     (at most {room} here), or add \"fit_max_tokens\": true to the server's config to shorten it to the room left (#545)",
                    ids.len()
                ));
            }
            Some(n) => {
                say!(
                    "max_tokens {n} shortened to {room}: the prompt ({} tokens) leaves that much of the context ({ctx}); \"fit_max_tokens\": false \
                     answers 400 instead",
                    ids.len()
                );
                room
            }
        };
        let keep = self.notes_start(notes, &ids)?;
        // written once nothing above can refuse the request
        let pictures = match (&self.parts.vision, encoded.is_empty()) {
            (Some(v), false) => {
                Some(self.joined.get(&v.dir(), &encoded).map_err(|e| Error::Busy(format!("the pictures could not be handed to the engine: {e}"), None))?)
            }
            _ => None,
        };
        drop(turn);
        if let J::Map(m) = &mut req {
            m.retain(|(k, _)| !matches!(k.as_str(), "messages" | "tools" | "input" | "system" | "instructions"));
        }
        Ok(Plan { ids, thinking, max_new, tools: callable, req, calls, keep, pictures })
    }

    // ---------------------------------------------------------------------------------------------- the reply
    /// Runs the plan, giving the sink events and pings, then one Out::Done unless it failed or the sink said Stop.
    /// `record`: the monitor's record of the request, if it keeps one. `declared_only`: see Profile::parser.
    pub fn run(&self, plan: Plan, cancel: &Cancel, record: Option<&str>, declared_only: bool, sink: &mut dyn FnMut(Out) -> Flow) -> Result<()> {
        let (prof, set) = (self.parts.profile, &self.parts.settings);
        let sampling = self.sampling(&plan.req, plan.thinking);
        let max_new = plan.max_new;
        let mut budget = if plan.thinking { self.reasoning_budget(&sampling)? } else { None };
        let reserve = (max_new / 4).max(ANSWER_RESERVE_MIN).min(max_new / 2);
        if plan.thinking && budget.is_none() && set.answer_room && max_new >= ANSWER_ROOM_MIN_CAP {
            // max_tokens counts the thinking too: closed early enough, it leaves the answer its part
            budget = Some(max_new - reserve);
            if max_new <= 32768 {
                say!(
                    "thinking limited to {} of max_tokens {max_new} so the answer has room (\"answer_room\": false in the config turns this off)",
                    max_new - reserve
                );
            }
        } else if let Some(b) = budget.filter(|b| *b > max_new - reserve) {
            say!("thinking capped at {} of max_tokens {max_new} to leave room for the answer (budget {b})", max_new - reserve);
            budget = Some((max_new - reserve).max(1));
        }
        let stops = stop_strings(&sampling)?;
        let id = hex_id(12);
        cancel.name(&id);
        let waiting = Instant::now();
        let queued = Queued::new(self);
        let mut turn = None;
        if self.parts.engine.batch() == 0 {
            let mut beat = Instant::now();
            while turn.is_none() {
                if !cancel.is_set() {
                    turn = self.turn.enter(Duration::from_millis(500));
                }
                if cancel.is_set() {
                    let done = Done { finish: "cancel".into(), ..Done::default() };
                    let _ = sink(Out::Done(done));
                    return Ok(());
                }
                if turn.is_none() && beat.elapsed() >= QUEUE_BEAT {
                    beat = Instant::now();
                    if sink(Out::Ping) == Flow::Stop {
                        return Ok(());
                    }
                }
            }
        }
        self.with_record(record, |r| {
            r.add("queue_s", waiting.elapsed().as_secs_f64());
            r.set("state", J::from("generating"));
        });
        if !self.running() {
            let _start = if turn.is_none() { Some(self.wait_turn()) } else { None };
            if !self.running() {
                self.ensure_loaded()?;
            }
        }
        {
            let mut st = self.state();
            st.live.push(Live::new(&id, record, plan.ids.len(), max_new, budget));
            st.last_request_at = Some(now());
        }
        drop(queued);
        let mut parser = prof.parser(plan.thinking, &plan.tools, declared_only);
        // without thinking the prompt ends with the forced opening: read as if the model had written it
        let mut force = plan.calls.force.clone();
        let opening = if plan.thinking { vec![] } else { force.take().map(|f| parser.feed(&f)).unwrap_or_default() };
        let mut reply = Reply {
            svc: self,
            sink,
            cancel,
            id: &id,
            record,
            parser,
            detok: Detokenizer::default(),
            stops: (!stops.is_empty()).then(|| StopMatcher::new(stops)),
            waiting,
            first_token_s: None,
            n: 0,
            thinking_n: 0,
            run: (None, 0),
            repeated: false,
            answered: false,
            tail: String::new(),
            raw: vec![],
            written: String::new(),
            budget,
            thought: 0,
            force,
            single: plan.calls.single.then_some(Single::Free),
            literal_left: self.literal_stops,
            called: false,
            seg: vec![],
            pause: None,
            stopped: false,
            gone: false,
            last_out: Instant::now(),
            last_print: now(),
            finish: "length",
            segments: vec![],
        };
        let mut settle = Settle { svc: self, id: &id, done: false };
        for ev in opening {
            if reply.send(Out::Event(ev)) == Flow::Stop {
                break;
            }
        }
        let result = reply.passes(&plan, &sampling);
        if result.is_err() {
            reply.finish = "error";
        }
        let timings = self.settle(&reply, plan.ids.len());
        settle.done = true;
        result?;
        if reply.gone {
            return Ok(());
        }
        let finish = reply.finish;
        let events = reply.parser.finish(Some(finish));
        let events = reply.cut(events);
        reply.emit(events);
        let (rescued, refused, unread) = reply.parser.counts();
        if rescued + refused > 0 {
            self.state().totals.rescued += rescued;
            say!("tool calls inside the thinking: {rescued} read as calls, {refused} kept as reasoning (quoted, or the turn did not end on a stop)");
        }
        if unread > 0 {
            say!(
                "{unread} <tool_call> block(s) in the answer did not read as a call of a declared tool and went back as text (a name the request did \
                 not declare, or a form the template does not use)"
            );
        }
        let mut stop_sequence = None;
        if let Some(s) = &mut reply.stops {
            stop_sequence = s.hit.clone();
            // the held tail was not a stop string after all
            let held = if stop_sequence.is_none() { s.flush() } else { String::new() };
            if !held.is_empty() {
                let _ = reply.send(Out::Event(Event::Content(held)));
            }
        }
        let done = Done {
            finish: finish.to_owned(),
            completion_tokens: reply.n,
            reused: timings.get("cache_n").and_then(J::num).unwrap_or(0.0) as u64,
            timings,
            reasoning_tokens: reply.thinking_n,
            stop_sequence,
        };
        let _ = reply.send(Out::Done(done));
        Ok(())
    }

    /// The request's figures into the history, the totals and its record; it is no longer running. Its timings.
    fn settle(&self, r: &Reply, prompt_total: usize) -> J {
        let last = total(&r.segments);
        let mut st = self.state();
        let Some(at) = st.live.iter().position(|l| l.id == r.id) else { return J::Null };
        let live = st.live.remove(at);
        let (started, t) = (live.started, now());
        // a read cancelled part way got only so far
        let seen = match &last {
            Some(f) if f.finish == "cancel" => prompt_total.min(f.prompt_tokens as usize),
            _ => prompt_total,
        };
        let fig = |get: &dyn Fn(&Figures) -> J| last.as_ref().map_or(J::Null, get);
        let speed = last.as_ref().filter(|f| f.generated > 0 && f.decode_ms > 0.0).map(|f| round(f.generated as f64 / (f.decode_ms / 1000.0), 1));
        let row = J::obj([
            ("id", J::from(r.id)),
            ("record", J::from(r.record)),
            ("time", J::from(live.started)),
            ("duration_s", J::from(round(t - live.started, 1))),
            ("finish", J::from(r.finish)),
            ("prompt_tokens", J::from(seen)),
            ("reused", fig(&|f| J::from(f.reused))),
            ("output_tokens", J::from(r.n)),
            ("first_engine_token_s", J::from(r.first_token_s)),
            ("prompt_total", J::from(prompt_total)),
            ("engine_generated", fig(&|f| J::from(f.generated))),
            ("prompt_ms", fig(&|f| J::from(f.prompt_ms))),
            ("decode_ms", fig(&|f| J::from(f.decode_ms))),
            ("decode_tok_s", J::from(speed.filter(|_| r.n > 0))),
            ("drafts_offered", fig(&|f| J::from(f.drafts_offered))),
            ("drafts_accepted", fig(&|f| J::from(f.drafts_accepted))),
        ]);
        if let Some(rec) = r.record.and_then(|id| st.record(id)) {
            rec.set("engine", row.clone());
        }
        st.history.push_back(row);
        if st.history.len() > 500 {
            st.history.pop_front();
        }
        let tot = &mut st.totals;
        tot.requests += 1;
        tot.prompt_tokens += seen as u64;
        tot.output_tokens += r.n as u64;
        let mut timings = J::Null;
        if let Some(f) = &last {
            tot.reused += f.reused;
            tot.prompt_ms += f.prompt_ms;
            tot.decode_ms += f.decode_ms;
            tot.drafts_offered += f.drafts_offered;
            tot.drafts_accepted += f.drafts_accepted;
            timings = request_timings(seen, r.n, f);
            let mut kept = timings.clone();
            kept.set("at", J::Int(t as i128));
            st.last_timings = kept;
        }
        st.last_request_at = Some(t);
        let wall = live.first_token.map(|ft| t - ft).filter(|w| *w >= crate::state::RATE_MIN_SPAN_S && r.n > 0);
        let rate = speed.or(wall.map(|w| round(r.n as f64 / w, 1)));
        st.last = Some(live.ended());
        drop(st);
        let rate = rate.map_or("no speed".to_owned(), |r| format!("{r:.1} tok/s"));
        let cancelled = if r.cancel.is_set() { ", cancelled" } else { "" };
        say!("done: {} tokens in {:.0} s ({rate}) ({}{cancelled})", r.n, t - started, r.finish);
        if r.finish == "length" && r.parser.thinking() {
            say!(
                "the reply reached max tokens while still thinking, so it has no answer: a thinking budget (reasoning_budget_tokens, in the request \
                 or in the config for every request) leaves room to answer"
            );
        }
        if self.debug && !r.raw.is_empty() {
            say!("raw: {:?}", decode(&self.parts.tok, &r.raw));
        }
        timings
    }

    // ---------------------------------------------------------------------------------------------- the monitor's records
    fn with_record(&self, id: Option<&str>, f: impl FnOnce(&mut Record)) {
        if let Some(id) = id
            && let Some(r) = self.state().record(id)
        {
            f(r);
        }
    }

    /// A monitor record for the request (None: the monitor is off). Its times count from `arrived`.
    pub fn begin_record(&self, path: &str, req: &J, arrived: Instant) -> Option<String> {
        if !self.parts.api_monitor {
            return None;
        }
        let mut input = Bounded::default();
        input.push(&json::pretty(req));
        let id = hex_id(12);
        let model = req.get("model").filter(|m| m.truthy()).cloned().unwrap_or_else(|| J::from(self.parts.model.as_str()));
        let format = req.get("response_format").and_then(|f| f.get("type")).cloned().unwrap_or(J::Null);
        let j = |k: &str, v: J| (k.to_owned(), Field::Value(v));
        let text = |k: &str, v: Bounded| (k.to_owned(), Field::Text(v));
        let fields = vec![
            j("id", J::from(id.as_str())),
            j("path", J::from(path)),
            j("model", model),
            j("started_at", J::from(now() - arrived.elapsed().as_secs_f64())),
            j("state", J::from("queued")),
            j("stream", J::from(req.get("stream").is_some_and(J::truthy))),
            j("response_format", format),
            text("input", input),
            text("output", Bounded::default()),
            text("reasoning", Bounded::default()),
            j("queue_s", J::from(0.0)),
            j("load_s", J::from(0.0)),
            j("first_token_s", J::Null),
            j("request_s", J::Null),
        ];
        let mut st = self.state();
        st.records.push_back(Record { id: id.clone(), clock: arrived, fields });
        if st.records.len() > RECORDS {
            st.records.pop_front();
        }
        Some(id)
    }

    pub fn note_record(&self, record: &str, fields: Vec<(&str, J)>) {
        self.with_record(Some(record), |r| {
            for (k, v) in fields {
                if k == "response" {
                    let mut text = Bounded::default();
                    text.push(&json::pretty(&v));
                    r.put(k, Field::Text(text));
                } else {
                    r.set(k, v);
                }
            }
        });
    }

    /// Adds to the record's "output" or "reasoning" text.
    pub fn append_record(&self, record: &str, field: &str, text: &str) {
        self.with_record(Some(record), |r| {
            if let Some((_, Field::Text(t))) = r.fields.iter_mut().find(|(k, _)| k == field) {
                t.push(text);
            }
        });
    }

    /// `output_left`: when the last of the model's output went to the client.
    pub fn end_record(&self, record: &str, output_left: Option<Instant>) {
        let mut request_s = J::Null;
        self.with_record(Some(record), |r| {
            request_s = J::from(output_left.map(|t| round((t - r.clock).as_secs_f64(), 3)));
            r.set("request_s", request_s.clone());
            r.set("wallclock_s", J::from(round(r.clock.elapsed().as_secs_f64(), 3)));
            r.set("finished_at", J::from(now()));
            let state = match (r.get("error"), r.get("outcome")) {
                (Some(e), _) if e.truthy() => J::from("error"),
                (_, Some(o)) => o.clone(),
                _ => J::from("completed"),
            };
            r.set("state", state);
        });
        let mut st = self.state();
        if let Some(row) = st.history.iter_mut().rev().find(|h| h.get("record").and_then(J::str) == Some(record)) {
            row.set("request_s", request_s);
        }
    }

    /// The Chat settings every client gets for what it leaves out (a J::Map; empty: none).
    pub fn shared(&self) -> J {
        self.state().shared.clone()
    }

    /// Checked settings, kept in their file.
    pub fn set_shared(&self, defaults: J) {
        if let Some(path) = &self.parts.shared_path {
            let kept = if defaults.truthy() {
                fs::write(path, json::pretty(&defaults))
            } else {
                fs::remove_file(path).or_else(|e| if e.kind() == io::ErrorKind::NotFound { Ok(()) } else { Err(e) })
            };
            if let Err(e) = kept {
                say!("could not save the shared settings: {e}");
            }
        }
        self.state().shared = defaults;
    }
}

/// The text's ids, special tokens read.
fn encode(tok: &Tokenizer, text: &str) -> Vec<u32> {
    let mut ids = vec![];
    tok.encode(text, &[], &mut ids, &mut vec![]);
    ids
}

/// The text's ids as text alone.
fn encode_plain(tok: &Tokenizer, text: &str) -> Vec<u32> {
    let mut ids = vec![];
    tok.encode(text, &[(0, text.len())], &mut ids, &mut vec![]);
    ids
}

fn decode(tok: &Tokenizer, ids: &[u32]) -> String {
    let mut d = Detokenizer::default();
    ids.iter().map(|t| d.push(tok, *t)).collect()
}

/// The passes of one request as one: the reuse of the first, the end of the last, the work of all.
fn total(segments: &[Figures]) -> Option<Figures> {
    let mut out = segments.last()?.clone();
    out.reused = segments[0].reused;
    out.prompt_ms = segments.iter().map(|s| s.prompt_ms).sum();
    out.decode_ms = segments.iter().map(|s| s.decode_ms).sum();
    out.generated = segments.iter().map(|s| s.generated).sum();
    out.drafts_offered = segments.iter().map(|s| s.drafts_offered).sum();
    out.drafts_accepted = segments.iter().map(|s| s.drafts_accepted).sum();
    Some(out)
}

/// A request's timings under llama.cpp's names, from the engine's clock.
fn request_timings(prompt_tokens: usize, generated: usize, f: &Figures) -> J {
    let read = (prompt_tokens as u64).saturating_sub(f.reused);
    let decoded = if f.generated > 0 { f.generated } else { generated as u64 };
    let per = |ms: f64, n: u64| (n > 0).then(|| round(ms / n as f64, 3));
    let speed = |ms: f64, n: u64| (n > 0 && ms > 0.0).then(|| round(n as f64 / (ms / 1000.0), 1));
    J::obj([
        ("cache_n", J::from(f.reused)),
        ("prompt_n", J::from(read)),
        ("prompt_ms", J::from(round(f.prompt_ms, 1))),
        ("prompt_per_token_ms", J::from(per(f.prompt_ms, read))),
        ("prompt_per_second", J::from(speed(f.prompt_ms, read))),
        ("predicted_n", J::from(generated)),
        ("predicted_ms", J::from(round(f.decode_ms, 1))),
        ("predicted_per_token_ms", J::from(per(f.decode_ms, decoded))),
        ("predicted_per_second", J::from(speed(f.decode_ms, decoded))),
        ("draft_n", J::from(f.drafts_offered)),
        ("draft_n_accepted", J::from(f.drafts_accepted)),
    ])
}

/// Takes a request that ended without being settled (a panic) off the running ones.
struct Settle<'a> {
    svc: &'a Service,
    id: &'a str,
    done: bool,
}

impl Drop for Settle<'_> {
    fn drop(&mut self) {
        if !self.done {
            self.svc.state().live.retain(|l| l.id != self.id);
        }
    }
}

/// Why a pass was ended here with the reply to go on.
enum Pause {
    /// The thinking budget is spent: wrap the thinking up.
    Wrap,
    /// The thinking is over: write the forced call's opening.
    Open,
    /// The model quoted a stop token: these ids are its text.
    Literal(Vec<u32>),
}

/// The one call of a reply that may make no more.
#[derive(PartialEq)]
enum Single {
    Free,
    /// It has begun, under this id.
    Open(String),
    /// Whole: nothing after it is sent.
    Done,
}

impl Single {
    /// Whether the event still goes out.
    fn takes(&mut self, ev: &Event) -> bool {
        let (id, whole) = match ev {
            _ if *self == Single::Done => return false,
            Event::ToolStart { id, .. } => (id, false),
            Event::ToolCall(c) => (&c.id, true),
            _ => return true,
        };
        let own = !matches!(self, Single::Open(first) if first != id);
        *self = if whole || !own { Single::Done } else { Single::Open(id.clone()) };
        own
    }
}

/// A prompt read whole.
struct Prompt<'a> {
    /// Its ids before the pictures and the forced opening.
    text: Vec<u32>,
    ids: Vec<u32>,
    encoded: Vec<Encoded>,
    /// Held while the pictures' files must stay.
    turn: Option<Turn<'a>>,
}

/// A reply as it is read.
struct Reply<'a> {
    svc: &'a Service,
    sink: &'a mut dyn FnMut(Out) -> Flow,
    cancel: &'a Cancel,
    id: &'a str,
    record: Option<&'a str>,
    parser: Box<dyn Parser>,
    detok: Detokenizer,
    stops: Option<StopMatcher>,
    waiting: Instant,
    first_token_s: Option<f64>,
    /// Tokens written, and those of them written while thinking.
    n: usize,
    thinking_n: usize,
    /// The token repeated last, and how often in a row.
    run: (Option<u32>, usize),
    repeated: bool,
    /// Content or a call came out.
    answered: bool,
    /// The last two characters written.
    tail: String,
    raw: Vec<u32>,
    written: String,
    budget: Option<usize>,
    thought: usize,
    force: Option<String>,
    /// How far the only call a reply may make has come.
    single: Option<Single>,
    literal_left: usize,
    /// A tool call came out: backticks in its arguments open no code span of the answer.
    called: bool,
    /// This pass's tokens, and why it was ended.
    seg: Vec<u32>,
    pause: Option<Pause>,
    /// A stop token came.
    stopped: bool,
    /// The client left.
    gone: bool,
    last_out: Instant,
    last_print: f64,
    finish: &'static str,
    segments: Vec<Figures>,
}

impl Reply<'_> {
    fn send(&mut self, out: Out) -> Flow {
        if !self.gone && (self.sink)(out) == Flow::Stop {
            self.gone = true;
        }
        if self.gone { Flow::Stop } else { Flow::Go }
    }

    fn emit(&mut self, events: Vec<Event>) {
        for ev in events {
            if self.single.as_mut().is_some_and(|s| !s.takes(&ev)) {
                continue;
            }
            self.answered |= !matches!(ev, Event::Reasoning(_) | Event::ToolArgs { .. });
            if self.send(Out::Event(ev)) == Flow::Stop {
                return;
            }
        }
    }

    fn stop_hit(&self) -> bool {
        self.stops.as_ref().is_some_and(|s| s.hit.is_some())
    }

    /// The events with the answer's text cut at a stop string, which does not run across thinking or a call.
    fn cut(&mut self, events: Vec<Event>) -> Vec<Event> {
        let Some(stops) = &mut self.stops else { return events };
        let mut out = vec![];
        for ev in events {
            if stops.hit.is_some() {
                break;
            }
            let (text, rest) = match ev {
                Event::Content(t) => (stops.push(&t), None),
                ev => (stops.flush(), Some(ev)),
            };
            if !text.is_empty() {
                out.push(Event::Content(text));
            }
            out.extend(rest);
        }
        out
    }

    /// One token into text and events; whether any event came of it, and whether a call began or came whole.
    fn write(&mut self, t: u32) -> (bool, bool) {
        self.raw.push(t);
        self.thinking_n += self.parser.thinking() as usize;
        let piece = self.detok.push(&self.svc.parts.tok, t);
        self.tail.push_str(&piece);
        let from = self.tail.char_indices().rev().nth(1).map_or(0, |(i, _)| i);
        self.tail.drain(..from);
        self.written.push_str(&piece);
        let events = self.parser.feed(&piece);
        let events = self.cut(events);
        self.note(&events);
        let call = events.iter().any(|e| matches!(e, Event::ToolStart { .. } | Event::ToolCall(_)));
        self.called |= call;
        let any = !events.is_empty();
        self.emit(events);
        (any, call)
    }

    /// Text the server writes into the reply.
    fn insert(&mut self, ids: &[u32]) {
        for t in ids {
            self.n += 1;
            self.write(*t);
        }
    }

    fn clean(&self) -> bool {
        self.parser.held().is_empty() && !self.detok.pending()
    }

    fn step(&mut self, step: Step) -> Flow {
        let t = match step {
            Step::Beat => {
                self.progress();
                self.last_out = Instant::now();
                return self.send(Out::Ping);
            }
            Step::Token(t) => t,
        };
        self.n += 1;
        if self.first_token_s.is_none() {
            self.first_token_s = Some(round(self.waiting.elapsed().as_secs_f64(), 3));
            self.svc.with_record(self.record, |r| r.set("first_token_s", J::from(round(r.clock.elapsed().as_secs_f64(), 3))));
        }
        if let Some(text) = self.svc.stops.get(&t) {
            self.at_stop(t, text);
            return Flow::Stop;
        }
        self.seg.push(t);
        self.run = if self.run.0 == Some(t) { (Some(t), self.run.1 + 1) } else { (Some(t), 1) };
        let most = self.svc.parts.settings.repeat_stop_tokens;
        if most > 0 && self.run.1 >= most {
            self.raw.push(t);
            self.thinking_n += self.parser.thinking() as usize;
            self.repeated = true;
            return Flow::Stop;
        }
        let (any, call) = self.write(t);
        self.progress();
        if any {
            self.last_out = Instant::now();
        } else if self.last_out.elapsed() >= KEEPALIVE {
            self.last_out = Instant::now();
            let _ = self.send(Out::Ping);
        }
        if self.gone {
            return Flow::Stop;
        }
        if self.stop_hit() || self.single == Some(Single::Done) {
            self.finish = "stop";
            return Flow::Stop;
        }
        if let Some(b) = self.budget
            && self.parser.in_reasoning()
        {
            self.thought += 1;
            // at a clean point: no tag held back, no character split across tokens
            if self.thought >= b && self.clean() {
                self.pause = Some(Pause::Wrap);
                return Flow::Stop;
            }
        }
        if self.force.is_some() {
            if call {
                self.force = None; // the model is writing a call of its own
            } else if self.parser.in_content() && self.clean() {
                self.pause = Some(Pause::Open);
                return Flow::Stop;
            }
        }
        Flow::Go
    }

    fn at_stop(&mut self, t: u32, text: &[u32]) {
        let p = &self.parser;
        if self.force.is_some() && p.in_reasoning() && p.held() == p.think_end() {
            self.pause = Some(Pause::Open); // the held tag was the thinking's end
            return;
        }
        self.finish = "stop";
        self.stopped = true;
        self.raw.push(t);
        if self.literal_left == 0 || self.called || !self.clean() || p.has_pending() {
            return;
        }
        let answer = self.written.rsplit_once(p.think_end()).map_or(self.written.as_str(), |(_, a)| a);
        if if p.in_reasoning() { p.in_code() } else { p.in_content() && in_open_code(answer) } {
            self.pause = Some(Pause::Literal(text.to_vec()));
        }
    }

    /// The engine's passes over the prompt and what was written after it, until the reply ends.
    fn passes(&mut self, plan: &Plan, sampling: &J) -> Result<()> {
        let svc = self.svc;
        let prof = svc.parts.profile;
        let mut prompt = plan.ids.clone();
        let (mut close_retried, mut first) = (false, true);
        while !self.gone {
            self.seg.clear();
            self.pause = None;
            self.stopped = false;
            self.finish = "length";
            self.last_out = Instant::now();
            let request = GenRequest {
                ids: &prompt,
                // the notes were read in the first pass
                keep: plan.keep.filter(|_| first),
                max_new: plan.max_new.saturating_sub(self.n),
                sampling,
                embeddings: plan.pictures.as_ref().map(|p| p.path.as_path()),
                image_keys: plan.pictures.as_ref().map_or(&[], |p| &p.keys),
            };
            first = false;
            let cancel = self.cancel;
            let ended = svc.parts.engine.generate(&request, cancel, &mut |step| self.step(step));
            self.segments.extend(ended.figures);
            if let Err(e) = ended.result {
                match &e {
                    Error::EngineDied(_) => svc.say_died(&e),
                    Error::SlotLost(m) => say!("parallel: {m}; the request ends with an error"),
                    Error::EngineRefused(m) => say!("the engine reported an error: {m}"),
                    _ => {}
                }
                return Err(e);
            }
            if self.gone || cancel.is_set() {
                break;
            }
            let left = plan.max_new.saturating_sub(self.n);
            let room = |ids: &[u32]| left > ids.len();
            let extra = match self.pause.take() {
                Some(Pause::Literal(text)) if room(&text) => {
                    self.literal_left -= 1;
                    say!("a stop token inside an open code span: the model quoted the marker; writing it as text and going on");
                    text
                }
                Some(why @ (Pause::Wrap | Pause::Open)) => {
                    let force = self.force.take().unwrap_or_default();
                    let wrap = matches!(why, Pause::Wrap);
                    let text = if wrap {
                        self.budget = None;
                        svc.with_live(self.id, |l| l.thinking_budget = None);
                        format!("{}{force}", prof.wrap_up)
                    } else {
                        // after the newlines the template puts before a call
                        let had = self.tail.chars().rev().take_while(|c| *c == '\n').count();
                        "\n".repeat(prof.call_gap.saturating_sub(had)) + &force
                    };
                    let ids = encode(&svc.parts.tok, &text);
                    if !room(&ids) {
                        break; // no room left to answer
                    }
                    if wrap {
                        say!("thinking budget reached ({} tokens): wrapping up the thinking", self.thought);
                    }
                    ids
                }
                _ => {
                    // the model reasoned and stopped without closing its thinking: an empty answer, unless it goes on
                    let p = &self.parser;
                    let unanswered = self.stopped && plan.thinking && !self.answered && p.in_reasoning() && p.held() != p.think_end();
                    if !svc.parts.settings.reasoning_close_retry || close_retried || !unanswered || self.stop_hit() {
                        break;
                    }
                    close_retried = true;
                    let ids = encode(&svc.parts.tok, prof.close);
                    if !room(&ids) {
                        break;
                    }
                    say!("the reply ended inside its thinking with no answer: closing the thinking once and continuing (reasoning_close_retry)");
                    ids
                }
            };
            self.insert(&extra);
            if self.stop_hit() {
                self.finish = "stop";
                break;
            }
            prompt.extend_from_slice(&self.seg);
            prompt.extend_from_slice(&extra);
        }
        if self.gone {
            self.finish = "disconnect";
        } else if self.cancel.is_set() {
            self.finish = "cancel";
        } else if let (true, (Some(t), times)) = (self.repeated, self.run) {
            say!(
                "the reply repeated one token ({:?}) {times} times in a row: ended as \"length\" (repeat_stop_tokens in the config; 0 turns this off). \
                 If a new request with a short prompt does the same, restart the service and report it (#606)",
                decode(&svc.parts.tok, &[t])
            );
        }
        Ok(())
    }

    /// What the monitor shows of the reply so far.
    fn note(&self, events: &[Event]) {
        let n = self.n;
        self.svc.with_live(self.id, |l| {
            l.wrote(n);
            for ev in events {
                let text = match ev {
                    Event::Reasoning(t) => {
                        l.phase = "thinking".into();
                        t
                    }
                    Event::Content(t) => {
                        l.phase = "answering".into();
                        t
                    }
                    Event::ToolStart { name, .. } => {
                        l.phase = format!("writing a tool call: {name}");
                        l.tool = Some(name.clone());
                        continue;
                    }
                    Event::ToolArgs { text, .. } => text,
                    Event::ToolCall(_) => {
                        l.phase = "tool call complete".into();
                        continue;
                    }
                };
                l.tail(text);
            }
        });
    }

    /// A line in the journal every second while the request runs.
    fn progress(&mut self) {
        let t = now();
        if t - self.last_print < 1.0 {
            return;
        }
        self.last_print = t;
        let progress = self.svc.parts.engine.progress();
        let line = self.svc.with_live(self.id, |l| {
            let el = t - l.started;
            let Some(first) = l.first_token else {
                let done = match progress {
                    Some((read, total)) if total > 0 => format!("{} of {}", commas(read), commas(total)),
                    _ => commas(l.prompt_tokens as u64),
                };
                return format!("reading the prompt: {done} tokens, {el:.0} s so far");
            };
            let rate = l.generated as f64 / (t - first).max(crate::state::RATE_MIN_SPAN_S);
            let limit = match l.thinking_budget {
                Some(b) if l.phase == "thinking" => format!("budget {b} (max {})", l.max_tokens),
                _ => format!("max {}", l.max_tokens),
            };
            format!("{}: {} of {limit} tokens, {rate:.1} tok/s, {el:.0} s", l.phase, l.generated)
        });
        if let Some(line) = line {
            say!("{line}");
        }
    }
}

fn commas(n: u64) -> String {
    let s = n.to_string();
    let mut out = String::new();
    for (i, c) in s.chars().enumerate() {
        if i > 0 && (s.len() - i) % 3 == 0 {
            out.push(',');
        }
        out.push(c);
    }
    out
}

impl Service {
    fn with_live<R>(&self, id: &str, f: impl FnOnce(&mut Live) -> R) -> Option<R> {
        self.state().live.iter_mut().find(|l| l.id == id).map(f)
    }

    fn say_died(&self, e: &Error) {
        let engine = &self.parts.engine;
        let log = engine.log().map(|(p, _)| format!(" Its log: {}", p.display())).unwrap_or_default();
        say!("{e}. {} The next request starts the engine again.{log}", engine.death_note());
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::process::Command;

    /// What systemd-logind does to this user's files when their last login ends.
    fn logged_out() {
        let ours = format!("sfnx-vision-{}-", std::process::id());
        for f in fs::read_dir("/dev/shm").into_iter().flatten().flatten() {
            if f.file_name().to_string_lossy().starts_with(&ours) {
                fs::remove_file(f.path()).unwrap();
            }
        }
    }

    #[test]
    fn a_requests_pictures_last_as_long_as_it_does() {
        let dir = std::env::temp_dir().join(format!("sfnx-pictures-{}", hex_id(12)));
        fs::create_dir(&dir).unwrap();
        let encoded: Vec<Encoded> = [("a.sve", "one"), ("b.sve", "two")].map(|(n, text)| (dir.join(n), text.len())).into();
        for ((p, _), text) in encoded.iter().zip(["one", "two"]) {
            fs::write(p, text).unwrap();
        }
        let joined = Joined::new(1 << 20);
        let first = joined.get(&dir, &encoded).unwrap();
        logged_out();
        // another process, as the engine is
        let read = |p: &Path| Command::new("cat").arg(p).output().unwrap().stdout;
        assert_eq!(read(&first.path), b"onetwo");
        assert_eq!(read(&first.path), b"onetwo"); // from the start again
        let again = joined.get(&dir, &encoded).unwrap();
        assert!(Arc::ptr_eq(&first, &again));
        let path = first.path.clone();
        // the path has a descriptor's number, which another test may be given next
        let file = |p: &Path| fs::metadata(p).ok().map(|m| (std::os::unix::fs::MetadataExt::dev(&m), std::os::unix::fs::MetadataExt::ino(&m)));
        let was = file(&path);
        joined.clear();
        assert_eq!(read(&path), b"onetwo"); // still the requests'
        drop((first, again));
        assert!(was.is_some() && file(&path) != was);
        // many small ones: the oldest go
        for i in 0..JOINED_FILES + 10 {
            let p = dir.join(format!("p{i}.sve"));
            fs::write(&p, "x").unwrap();
            joined.get(&dir, &[(p, 1)]).unwrap();
        }
        assert_eq!(joined.kept.lock().unwrap().len(), JOINED_FILES);
        // six bytes a prompt: the room decides what stays, and a prompt without room is joined all the same
        let turned = [encoded[1].clone(), encoded[0].clone()];
        for (room, stays) in [(0, 0), (5, 0), (6, 1), (12, 2)] {
            let joined = Joined::new(room);
            joined.get(&dir, &encoded).unwrap();
            assert_eq!(read(&joined.get(&dir, &turned).unwrap().path), b"twoone");
            assert_eq!(joined.kept.lock().unwrap().len(), stays, "{room}");
        }
        fs::remove_dir_all(&dir).unwrap();
    }
}
