//! What the server knows of its requests, running and finished, and the JSON bodies of the endpoints that show it.
use crate::monitor::{Bounded, CacheLog};
use crate::service::Service;
use crate::value::J;
use std::collections::VecDeque;
use std::time::{Instant, SystemTime, UNIX_EPOCH};

/// The live rate is taken over this window: a mean since the first token starts absurdly high.
const RATE_WINDOW_S: f64 = 2.0;
/// Younger than this there is no rate yet.
pub const RATE_MIN_SPAN_S: f64 = 0.25;
/// New prompt tokens a read needs for its time to be a reading rate, not a turn's setup.
const READ_RATE_MIN: f64 = 1000.0;
const TAIL_CHARS: usize = 600;
/// The requests the API monitor keeps.
pub const RECORDS: usize = 100;

pub fn now() -> f64 {
    SystemTime::now().duration_since(UNIX_EPOCH).map_or(0.0, |d| d.as_secs_f64())
}

/// Python's round(x, digits).
pub fn py_round(x: f64, digits: usize) -> f64 {
    if !x.is_finite() {
        return x;
    }
    format!("{x:.digits$}").parse().expect("a formatted number reads back")
}

/// A running request.
#[derive(Clone)]
pub struct Live {
    pub id: String,
    pub record: Option<String>,
    pub busy: bool,
    pub phase: String,
    pub prompt_tokens: usize,
    pub generated: usize,
    pub started: f64,
    pub first_token: Option<f64>,
    pub tool: Option<String>,
    pub text: String,
    pub max_tokens: usize,
    pub thinking_budget: Option<usize>,
    rate: VecDeque<(f64, usize)>,
}

impl Live {
    pub fn new(id: &str, record: Option<&str>, prompt_tokens: usize, max_tokens: usize, thinking_budget: Option<usize>) -> Live {
        Live {
            id: id.to_owned(),
            record: record.map(str::to_owned),
            busy: true,
            phase: "reading the prompt".into(),
            prompt_tokens,
            generated: 0,
            started: now(),
            first_token: None,
            tool: None,
            text: String::new(),
            max_tokens,
            thinking_budget,
            rate: VecDeque::new(),
        }
    }

    pub fn wrote(&mut self, n: usize) {
        let t = now();
        self.generated = n;
        self.first_token.get_or_insert(t);
        self.rate.push_back((t, n));
        if self.rate.len() > 32 {
            self.rate.pop_front();
        }
    }

    pub fn tail(&mut self, text: &str) {
        self.text.push_str(text);
        // a character is at most four bytes: below that nothing can be over
        if self.text.len() > 4 * TAIL_CHARS {
            let from = self.text.char_indices().rev().nth(TAIL_CHARS - 1).map_or(0, |(i, _)| i);
            self.text.drain(..from);
        }
    }

    /// The end of the answer is not kept once it is done.
    pub fn ended(mut self) -> Live {
        self.busy = false;
        self.text = String::new();
        self.tool = None;
        self
    }

    fn tok_s(&self) -> f64 {
        let Some(first) = self.first_token else { return 0.0 };
        let t = now();
        let oldest = self.rate.iter().find(|(at, _)| t - at <= RATE_WINDOW_S);
        if let (Some(new), Some(old)) = (self.rate.back(), oldest)
            && new.0 - old.0 >= RATE_MIN_SPAN_S
        {
            return new.1.saturating_sub(old.1) as f64 / (new.0 - old.0);
        }
        self.generated as f64 / (t - first).max(RATE_MIN_SPAN_S)
    }

    fn tok_s_mean(&self) -> f64 {
        self.first_token.map_or(0.0, |f| self.generated as f64 / (now() - f).max(1e-6))
    }
}

pub enum Field {
    Value(J),
    Text(Bounded),
}

/// What the monitor keeps of a request, in the order it is shown.
pub struct Record {
    pub id: String,
    pub clock: Instant,
    pub fields: Vec<(String, Field)>,
}

impl Record {
    pub fn get(&self, key: &str) -> Option<&J> {
        self.fields.iter().find(|(k, _)| k == key).and_then(|(_, v)| if let Field::Value(v) = v { Some(v) } else { None })
    }

    pub fn put(&mut self, key: &str, v: Field) {
        match self.fields.iter_mut().find(|(k, _)| k == key) {
            Some(x) => x.1 = v,
            None => self.fields.push((key.to_owned(), v)),
        }
    }

    pub fn set(&mut self, key: &str, v: J) {
        self.put(key, Field::Value(v));
    }

    /// Seconds onto a total of seconds.
    pub fn add(&mut self, key: &str, s: f64) {
        let had = self.get(key).and_then(J::num).unwrap_or(0.0);
        self.set(key, J::Float(had + py_round(s, 3)));
    }

    fn whole(&self) -> J {
        let mut out = vec![];
        for (k, v) in &self.fields {
            match v {
                Field::Value(v) => out.push((k.clone(), v.clone())),
                Field::Text(t) => out.extend([
                    (k.clone(), J::from(t.text())),
                    (format!("{k}_chars"), J::from(t.chars())),
                    (format!("{k}_truncated"), J::from(t.truncated())),
                ]),
            }
        }
        J::Map(out)
    }

    fn row(&self) -> J {
        let chars = |key: &str| self.fields.iter().find(|(k, _)| k == key).map_or(0, |(_, v)| if let Field::Text(t) = v { t.chars() } else { 0 });
        let values = self.fields.iter().filter_map(|(k, v)| if let Field::Value(v) = v { Some((k.clone(), v.clone())) } else { None });
        let mut out = J::Map(values.collect());
        if out.get("wallclock_s").is_none() {
            out.set("wallclock_s", J::from(py_round(self.clock.elapsed().as_secs_f64(), 3)));
        }
        out.set("input_chars", J::from(chars("input")));
        out.set("output_chars", J::from(chars("output")));
        out
    }
}

/// Since the server started.
#[derive(Clone, Default)]
pub struct Totals {
    pub since: f64,
    pub requests: u64,
    pub prompt_tokens: u64,
    pub reused: u64,
    pub output_tokens: u64,
    pub prompt_ms: f64,
    pub decode_ms: f64,
    pub drafts_offered: u64,
    pub drafts_accepted: u64,
    /// Tool calls read out of the thinking.
    pub rescued: u64,
}

impl Totals {
    fn view(&self) -> J {
        let mut out = J::obj([
            ("since", J::from(self.since)),
            ("requests", J::from(self.requests)),
            ("prompt_tokens", J::from(self.prompt_tokens)),
            ("reused", J::from(self.reused)),
            ("output_tokens", J::from(self.output_tokens)),
            ("prompt_ms", J::from(self.prompt_ms)),
            ("decode_ms", J::from(self.decode_ms)),
            ("drafts_offered", J::from(self.drafts_offered)),
            ("drafts_accepted", J::from(self.drafts_accepted)),
        ]);
        if self.rescued > 0 {
            out.set("tool_calls_from_reasoning", J::from(self.rescued));
        }
        out
    }
}

pub struct State {
    pub queued: usize,
    /// The running requests, the newest last, and the one that ended last.
    pub live: Vec<Live>,
    pub last: Option<Live>,
    /// The finished requests' figures, the newest last.
    pub history: VecDeque<J>,
    pub totals: Totals,
    pub records: VecDeque<Record>,
    pub last_timings: J,
    pub last_request_at: Option<f64>,
    /// The Chat settings shared with other apps (a J::Map).
    pub shared: J,
    cache_log: CacheLog,
}

impl State {
    pub fn new(shared: J) -> State {
        State {
            queued: 0,
            live: vec![],
            last: None,
            history: VecDeque::new(),
            totals: Totals { since: now(), ..Totals::default() },
            records: VecDeque::new(),
            last_timings: J::Null,
            last_request_at: None,
            shared,
            cache_log: CacheLog::default(),
        }
    }

    pub fn record(&mut self, id: &str) -> Option<&mut Record> {
        self.records.iter_mut().rev().find(|r| r.id == id)
    }
}

fn is(slot: &J, state: &str) -> bool {
    slot.get("state").and_then(J::str) == Some(state)
}

fn extend(out: &mut J, more: &J) {
    for (k, v) in more.map().unwrap_or_default() {
        out.set(k, v.clone());
    }
}

fn field(v: &J, key: &str) -> J {
    v.get(key).cloned().unwrap_or(J::Null)
}

/// The newest finished request that read enough new tokens to give a reading rate.
fn last_read(history: &VecDeque<J>) -> J {
    for r in history.iter().rev() {
        let n = |k: &str| r.get(k).and_then(J::num).unwrap_or(0.0);
        let (read, ms) = (n("prompt_tokens") - n("reused"), n("prompt_ms"));
        if read >= READ_RATE_MIN && ms > 0.0 {
            return J::obj([
                ("tokens", J::from(read as u64)),
                ("ms", J::from(ms)),
                ("tok_s", J::from(py_round(read / (ms / 1000.0), 1))),
                ("time", field(r, "time")),
            ]);
        }
    }
    J::Null
}

fn cache_view(info: &J, history: &VecDeque<J>, totals: &Totals, parked: &J) -> J {
    let mib = info.get("conversation_cache_mib").filter(|v| matches!(v, J::Int(_))).cloned();
    let last = history.back();
    let mut out = J::obj([
        ("enabled", J::from(mib.as_ref().is_some_and(|m| m.num() > Some(0.0)))),
        ("budget_mib", mib.unwrap_or(J::Null)),
        ("slots", field(info, "conversation_cache_slots")),
    ]);
    extend(&mut out, parked);
    let reused = history.iter().filter(|r| r.get("reused").and_then(J::num) > Some(0.0)).count();
    out.set("requests", J::from(history.len()));
    out.set("requests_reused", J::from(reused));
    out.set("reused_tokens", J::from(totals.reused));
    out.set("prompt_tokens", J::from(totals.prompt_tokens));
    out.set("last_reused", last.map_or(J::Null, |r| field(r, "reused")));
    out.set("last_prompt", last.map_or(J::Null, |r| field(r, "prompt_tokens")));
    out
}

impl Service {
    /// The context the endpoints report: the last one the engine said while it restarts.
    fn reported_context(&self) -> usize {
        let e = &self.parts.engine;
        if e.max_context() > 0 { e.max_context() } else { e.known_context() }
    }

    fn tok_s(&self) -> f64 {
        self.state().live.iter().map(Live::tok_s).sum()
    }

    fn tok_s_mean(&self) -> f64 {
        self.state().live.iter().map(Live::tok_s_mean).sum()
    }

    fn reading(&self, slots: &[J]) -> bool {
        if slots.iter().any(|s| is(s, "reading")) {
            return true;
        }
        slots.iter().all(|s| is(s, "idle")) && self.state().live.iter().any(|l| l.first_token.is_none())
    }

    /// The server's own rates, for the telemetry's history.
    pub fn rates(&self) -> J {
        let read = if self.reading(&self.parts.engine.slots_view()) { self.parts.engine.read_rate().unwrap_or(0.0) } else { 0.0 };
        J::obj([("tok_s", J::from(self.tok_s())), ("tok_s_mean", J::from(self.tok_s_mean())), ("prefill_tok_s_mean", J::from(read))])
    }

    /// GET /metrics: what the Monitor shows.
    pub fn metrics(&self, all_requests: bool) -> J {
        let engine = &self.parts.engine;
        let (progress, log, mut slots) = (engine.progress(), engine.log(), engine.slots_view());
        let reading = self.reading(&slots);
        let mut st = self.state();
        let parked = st.cache_log.poll(log);
        let t = now();
        let newest = st.live.last();
        let state = match newest {
            Some(l) if l.first_token.is_none() => "reading",
            Some(_) => "generating",
            None if !engine.alive() => "stopped",
            None => "idle",
        };
        let generating = state == "generating";
        let sum = |f: &dyn Fn(&Live) -> f64| J::from(generating.then(|| py_round(st.live.iter().map(f).sum(), 1)));
        let (read, total) = progress.filter(|_| state == "reading").unzip();
        let mut live = J::obj([
            ("state", J::from(state)),
            ("queued", J::from(st.queued)),
            ("phase", J::from(newest.map(|l| l.phase.as_str()))),
            ("prompt_tokens", J::from(newest.map(|l| l.prompt_tokens))),
            ("prompt_read", J::from(read)),
            ("prompt_total", J::from(total)),
            ("generated", J::from(newest.map(|l| l.generated))),
            ("max_tokens", J::from(newest.map(|l| l.max_tokens))),
            ("elapsed_s", J::from(newest.map(|l| py_round(t - l.started, 1)))),
            ("tok_s", sum(&Live::tok_s)),
            ("tok_s_mean", sum(&Live::tok_s_mean)),
            ("prefill_tok_s_mean", J::from(engine.read_rate().filter(|_| reading))),
            ("tok_s_window_s", J::from(generating.then_some(RATE_WINDOW_S))),
        ]);
        if engine.batch() > 0 {
            for x in &mut slots {
                let Some(mine) = st.live.iter().find(|l| x.get("request_id").and_then(J::str) == Some(&l.id)) else { continue };
                x.set("record", J::from(mine.record.as_deref()));
                if is(x, "decoding") {
                    let mean = field(x, "tok_s");
                    x.set("tok_s_mean", mean);
                    x.set("tok_s", J::from(py_round(mine.tok_s(), 1)));
                }
            }
            let working: Vec<&J> = slots.iter().filter(|s| !is(s, "idle")).collect();
            // the newest request outside the slots is the one the page's Main chip opens
            let outside = st.live.iter().rfind(|l| !working.iter().any(|s| s.get("request_id").and_then(J::str) == Some(&l.id)));
            live.set("record", J::from(outside.and_then(|l| l.record.as_deref())));
            live.set("parallel", J::from(engine.batch()));
            live.set("running", J::from(st.live.len()));
            let out = st.live.len().saturating_sub(working.len());
            live.set("slots", J::List(slots));
            live.set("outside_slots", J::from(out));
            live.set("waiting", J::from(engine.waiting()));
            live.set("admitting", J::from(engine.admitting()));
        }
        let mut facts = J::obj([
            ("model", J::from(self.parts.model.as_str())),
            ("max_context", J::from(self.reported_context())),
            ("images", J::from(self.parts.vision.is_some())),
        ]);
        extend(&mut facts, &engine.info());
        let hardware = self.parts.telemetry.as_ref().map(|t| t.snapshot()).unwrap_or_default();
        let part = |k: &str| hardware.get(k).cloned().unwrap_or(J::Map(vec![]));
        let shown = if all_requests { usize::MAX } else { 12 };
        let cache = cache_view(&facts, &st.history, &st.totals, &parked);
        J::obj([
            ("engine", facts),
            ("live", live),
            ("requests", J::List(st.history.iter().rev().take(shown).cloned().collect())),
            ("conversation_cache", cache),
            ("last_read", last_read(&st.history)),
            ("requests_kept", J::from(st.history.len())),
            ("totals", st.totals.view()),
            ("hardware", part("now")),
            ("hardware_static", part("static")),
            ("history", part("history")),
            ("time", J::from(t)),
        ])
    }

    /// GET /api/requests: every kept record without its texts, or one whole (None: no longer kept).
    pub fn request_records(&self, id: Option<&str>) -> Option<J> {
        let mut st = self.state();
        match id {
            Some(id) => st.record(id).map(|r| r.whole()),
            None => Some(J::obj([
                ("requests", J::List(st.records.iter().rev().map(Record::row).collect())),
                ("retention", J::from(RECORDS)),
                ("persistent", J::from(false)),
                ("loaded", J::from(self.parts.engine.alive())),
            ])),
        }
    }

    /// GET /status: what the model is doing right now.
    pub fn status(&self) -> J {
        let st = self.state();
        let mut out = J::obj([("busy", J::from(!st.live.is_empty())), ("queued", J::from(st.queued))]);
        let Some(l) = st.live.last().or(st.last.as_ref()) else { return out };
        out.set("phase", J::from(l.phase.as_str()));
        out.set("prompt_tokens", J::from(l.prompt_tokens));
        out.set("generated", J::from(l.generated));
        if l.busy {
            let from = l.text.char_indices().rev().nth(TAIL_CHARS - 1).map_or(0, |(i, _)| i);
            out.set("tool", J::from(l.tool.as_deref()));
            out.set("tail", J::from(&l.text[from..]));
        }
        out.set("max_tokens", J::from(l.max_tokens));
        out.set("thinking_budget", J::from(l.thinking_budget));
        out.set("request_id", J::from(l.id.as_str()));
        out.set("record", J::from(l.record.as_deref()));
        if l.busy {
            out.set("elapsed_s", J::from(py_round(now() - l.started, 1)));
            if l.first_token.is_some() {
                out.set("tokens_per_s", J::from(py_round(st.live.iter().map(Live::tok_s).sum(), 1)));
                out.set("tokens_per_s_mean", J::from(py_round(st.live.iter().map(Live::tok_s_mean).sum(), 1)));
            }
        }
        out
    }

    /// GET /v1/status: what this server is and does, for a client that would rather ask than guess.
    pub fn v1_status(&self) -> J {
        let hardware = self.parts.telemetry.as_ref().map(|t| t.snapshot()).unwrap_or_default();
        let (hw, fixed) = (field(&hardware, "now"), field(&hardware, "static"));
        let scaled = |key: &str, unit: f64, digits: usize| J::from(hw.get(key).and_then(J::num).map(|v| py_round(v / unit, digits)));
        let engine = &self.parts.engine;
        let st = self.state();
        let (ctx, images, slots) = (self.reported_context(), self.parts.vision.is_some(), engine.batch().max(1));
        let gpu = fixed.get("gpu_name").filter(|n| n.truthy()).map(|name| {
            J::obj([
                ("name", name.clone()),
                ("used_mib", scaled("gpu_mem_used", 1048576.0, 0)),
                ("total_mib", scaled("gpu_mem_total", 1048576.0, 0)),
                ("util_pct", field(&hw, "gpu_util")),
                ("temp_c", field(&hw, "gpu_temp")),
                ("power_w", field(&hw, "gpu_power")),
            ])
        });
        let ram = hw.get("ram_total").filter(|n| n.truthy()).map(|_| {
            J::obj([("used_gib", scaled("ram_used", 1073741824.0, 1)), ("total_gib", scaled("ram_total", 1073741824.0, 1))])
        });
        let list = |l: &[&str]| J::List(l.iter().map(|s| J::from(*s)).collect());
        J::obj([
            ("service", J::from("sfnx")),
            ("model", J::from(self.parts.model.as_str())),
            ("loaded", J::from(engine.alive())),
            (
                "structured_output",
                J::obj([
                    ("formats", list(&["json_object", "json_schema"])),
                    ("method", J::from("prompt_and_validate")),
                    ("constrained_decoding", J::from(false)),
                    ("stream_buffered", J::from(true)),
                ]),
            ),
            ("engine", field(&engine.info(), "version")),
            ("started", J::Int(st.totals.since as i128)),
            ("uptime_s", J::Int((now() - st.totals.since) as i128)),
            ("cache_max_tokens", J::from(ctx)),
            ("context", J::obj([("native", J::from(ctx)), ("max_positions", J::from(ctx))])),
            ("concurrency", J::obj([("serving", J::from(slots)), ("requested", J::from(self.parts.requested_slots.max(1)))])),
            ("dialects", list(&["/v1/chat/completions", "/v1/messages", "/v1/responses"])),
            ("vision", J::obj([("enabled", J::from(images)), ("available", J::from(images)), ("error", J::Null)])),
            (
                "activity",
                J::obj([
                    ("requests", J::from(st.totals.requests + st.live.len() as u64)),
                    ("in_flight", J::from(st.live.len() + st.queued)),
                    ("last_request_at", J::from(st.last_request_at.map(|t| t as i64))),
                ]),
            ),
            ("last_timings", st.last_timings.clone()),
            ("machine", J::obj([("at", J::Int(now() as i128)), ("gpu", J::from(gpu)), ("ram", J::from(ram))])),
        ])
    }

    /// GET /props, as llama.cpp's clients read it.
    pub fn props(&self) -> J {
        let engine = &self.parts.engine;
        let shared = self.shared();
        let mut params = vec![];
        for (k, v) in self.sampling(&J::Null, true).map().unwrap_or_default() {
            let name = match k.as_str() {
                "repetition_penalty" => "repeat_penalty",
                "penalty_last_n" => "repeat_last_n",
                k @ ("temperature" | "top_p" | "top_k" | "min_p" | "seed" | "presence_penalty" | "frequency_penalty") => k,
                _ => continue,
            };
            params.push((name.to_owned(), v.clone()));
        }
        params.push(("n_predict".to_owned(), shared.get("max_tokens").cloned().unwrap_or(J::Int(-1))));
        let mut out = J::obj([
            ("default_generation_settings", J::obj([("n_ctx", J::from(self.reported_context())), ("params", J::Map(params))])),
            ("total_slots", J::from(engine.batch().max(1))),
            ("model_alias", J::from(self.parts.model.as_str())),
            ("chat_template", J::from(self.parts.template.source())),
            ("chat_template_caps", self.caps.clone()),
            ("modalities", J::obj([("vision", J::from(self.parts.vision.is_some()))])),
            ("models_autoload", J::from(engine.info().truthy())),
            ("is_sleeping", J::from(!engine.alive())),
        ]);
        if let Some(p) = engine.model_path() {
            out.set("model_path", J::from(p));
        }
        if let Some(v) = engine.info().get("version").filter(|v| v.truthy()) {
            let v = v.str().map_or_else(|| crate::json::dumps(v), str::to_owned);
            out.set("build_info", J::from(format!("sfnx {v}")));
        }
        out
    }

    /// GET /slots.
    pub fn slots(&self) -> J {
        let engine = &self.parts.engine;
        if !engine.alive() {
            return J::List(vec![]);
        }
        let row = |id: J, busy: bool, held: J| {
            J::obj([("id", id), ("n_ctx", J::from(self.reported_context())), ("is_processing", J::from(busy)), ("n_prompt_tokens", held)])
        };
        if engine.batch() > 0 {
            let held = |s: &J| ["prompt_tokens", "held_tokens"].iter().find_map(|k| s.get(k).filter(|v| v.truthy()).cloned()).unwrap_or(J::Int(0));
            return J::List(engine.slots_view().iter().map(|s| row(field(s, "slot"), !is(s, "idle"), held(s))).collect());
        }
        let st = self.state();
        // what the context holds, kept after the request ends: a client's context meter divides it by n_ctx
        let held = st.live.last().or(st.last.as_ref()).map_or(0, |l| l.prompt_tokens);
        J::List(vec![row(J::Int(0), !st.live.is_empty(), J::from(held))])
    }

    /// GET /health.
    pub fn health(&self) -> J {
        J::obj([
            ("status", J::from("ok")),
            ("max_context", J::from(self.reported_context())),
            ("model", J::from(self.parts.model.as_str())),
            ("images", J::from(self.parts.vision.is_some())),
            ("api_key", J::from(self.parts.api_key)),
            ("loaded", J::from(self.parts.engine.alive())),
            ("service", J::from("sfnx")),
        ])
    }

    /// GET /v1/models.
    pub fn models(&self) -> J {
        let kinds: &[&str] = if self.parts.vision.is_some() { &["text", "image"] } else { &["text"] };
        let list = |l: &[&str]| J::List(l.iter().map(|s| J::from(*s)).collect());
        let model = J::obj([
            ("id", J::from(self.parts.model.as_str())),
            ("object", J::from("model")),
            ("status", J::obj([("value", J::from("loaded"))])),
            // thinking_off: whether a client's enable_thinking=false turns the thinking off
            (
                "meta",
                J::obj([("n_ctx", J::from(self.reported_context())), ("thinking_off", J::from(self.parts.profile.no_thinking.is_none()))]),
            ),
            ("architecture", J::obj([("input_modalities", list(kinds)), ("output_modalities", list(&["text"]))])),
        ]);
        let data = if self.parts.engine.alive() { vec![model] } else { vec![] };
        J::obj([("object", J::from("list")), ("data", J::List(data))])
    }
}
