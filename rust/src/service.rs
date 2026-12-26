//! One request from its messages to its events: the prompt planned, the engine run, the reply read.
use crate::contract::{Cancel, Engine, Event, Flow, Vision};
use crate::convert::Chat;
use crate::error::Result;
use crate::profile::Profile;
use crate::telemetry::Telemetry;
use crate::template::Template;
use crate::tokenizer::Tokenizer;
use crate::value::J;
use std::path::PathBuf;
use std::sync::Arc;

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

/// A request ready to run. Dropping it deletes its pictures' file.
pub struct Plan {
    pub ids: Vec<u32>,
    pub thinking: bool,
    pub max_new: usize,
    pub tools: J,
    /// The request itself: its sampling fields, stop strings and thinking budget.
    pub req: J,
    /// The opening of the call the reply must make.
    pub force: Option<String>,
}

pub struct Parts {
    pub engine: Arc<dyn Engine>,
    pub vision: Option<Arc<dyn Vision>>,
    pub tok: Arc<Tokenizer>,
    pub template: Template,
    pub profile: &'static Profile,
    pub model: String,
    pub settings: Settings,
    pub requested_slots: usize,
    pub api_monitor: bool,
    /// A key is asked for: /health says so.
    pub api_key: bool,
    pub shared: J,
    pub shared_path: Option<PathBuf>,
    pub telemetry: Option<Arc<Telemetry>>,
}

pub struct Service {
    pub engine: Arc<dyn Engine>,
    pub vision: Option<Arc<dyn Vision>>,
    pub tok: Arc<Tokenizer>,
    pub template: Template,
    pub profile: &'static Profile,
    pub model: String,
    pub settings: Settings,
}

impl Service {
    pub fn new(_parts: Parts) -> std::result::Result<Arc<Service>, String> {
        todo!()
    }
    /// {"tok_s", "tok_s_mean", "prefill_tok_s_mean"}
    pub fn rates(&self) -> J {
        todo!()
    }
    /// The engine (and the picture encoder) running, started again if one had stopped. `record`: see `run`.
    pub fn load(&self, _record: Option<&str>) -> Result<()> {
        todo!()
    }
    /// The request with the shared thinking level and max tokens where it has none of its own.
    pub fn with_shared(&self, _req: J, _anthropic: bool) -> J {
        todo!()
    }
    /// Refuses a bad budget, stop string or sampling field; returns the request with llama.cpp's names resolved.
    pub fn check_request(&self, _req: J) -> Result<J> {
        todo!()
    }
    /// `max_new`: 0 or less for the rest of the context.
    pub fn prepare(&self, _chat: Chat, _req: J, _max_new: i128, _force: Option<String>, _cancel: &Cancel) -> Result<Plan> {
        todo!()
    }
    pub fn count_tokens(&self, _chat: Chat) -> Result<usize> {
        todo!()
    }
    /// Runs the plan, giving the sink events and pings, then one Out::Done unless it failed or the sink said Stop.
    /// `record`: the monitor's record of the request, if it keeps one. `declared_only`: see Profile::parser.
    pub fn run(&self, _plan: Plan, _cancel: &Cancel, _record: Option<&str>, _declared_only: bool, _sink: &mut dyn FnMut(Out) -> Flow) -> Result<()> {
        todo!()
    }
    /// The Chat settings every client gets (a J::Map), and setting them.
    pub fn shared(&self) -> J {
        todo!()
    }
    pub fn set_shared(&self, _defaults: J) {
        todo!()
    }
    /// A monitor record for the request (None: the monitor is off), its changes, and its end.
    pub fn begin_record(&self, _path: &str, _req: &J) -> Option<String> {
        todo!()
    }
    pub fn note_record(&self, _record: &str, _fields: Vec<(&str, J)>) {
        todo!()
    }
    /// Adds to the record's "output" or "reasoning" text.
    pub fn append_record(&self, _record: &str, _field: &str, _text: &str) {
        todo!()
    }
    pub fn end_record(&self, _record: &str) {
        todo!()
    }
    /// The JSON bodies of GET /metrics, /api/requests, /status, /v1/status, /props, /slots, /health, /v1/models.
    pub fn metrics(&self, _all_requests: bool) -> J {
        todo!()
    }
    pub fn request_records(&self, _id: Option<&str>) -> Option<J> {
        todo!()
    }
    pub fn status(&self) -> J {
        todo!()
    }
    pub fn v1_status(&self) -> J {
        todo!()
    }
    pub fn props(&self) -> J {
        todo!()
    }
    pub fn slots(&self) -> J {
        todo!()
    }
    pub fn health(&self) -> J {
        todo!()
    }
    pub fn models(&self) -> J {
        todo!()
    }
}
