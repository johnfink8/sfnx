//! What the parts of the server ask of each other: the engine, the reply's parser and the picture encoder.
//! Results are pushed: a producer calls its sink and stops cleanly when the sink says `Flow::Stop`.
use crate::error::{Error, Result};
use crate::files::Stored;
use crate::value::J;
use std::path::PathBuf;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, OnceLock};

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
#[must_use]
pub enum Flow {
    Go,
    Stop,
}

/// Set when the request's client hangs up; every wait on the request's behalf polls it at least twice a second.
#[derive(Clone, Default)]
pub struct Cancel(Arc<(AtomicBool, OnceLock<String>)>);

impl Cancel {
    pub fn set(&self) {
        self.0.0.store(true, Ordering::SeqCst);
    }
    pub fn is_set(&self) -> bool {
        self.0.0.load(Ordering::SeqCst)
    }
    /// The running request's name in the slots view; the first one given stays.
    pub fn name(&self, id: &str) {
        let _ = self.0.1.set(id.to_owned());
    }
    pub fn request_id(&self) -> Option<&str> {
        self.0.1.get().map(String::as_str)
    }
}

/// One pass of the engine over a prompt.
pub struct GenRequest<'a> {
    pub ids: &'a [u32],
    /// Where the prompt's closing run of late notes starts: the engine checkpoints there (`keep=N`).
    pub keep: Option<usize>,
    pub max_new: usize,
    /// The merged sampling fields, a J::Map (request over shared settings over config over model card).
    pub sampling: &'a J,
    /// The request's pictures in one file (GENI / BGENI), and each one's key.
    pub embeddings: Option<&'a std::path::Path>,
    pub image_keys: &'a [String],
}

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum Step {
    Token(u32),
    /// The engine is quiet or reading: the client gets a keep-alive.
    Beat,
}

/// A request's figures from the engine's DONE / BDONE lines, over all the legs it ran.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct Figures {
    pub generated: u64,
    pub prompt_tokens: u64,
    pub prompt_ms: f64,
    pub decode_ms: f64,
    pub finish: String,
    pub drafts_accepted: u64,
    pub drafts_offered: u64,
    pub reused: u64,
}

/// How a pass ended. The figures of a pass that failed after a DONE line are still its own.
pub struct Ended {
    pub figures: Option<Figures>,
    pub result: Result<()>,
}

pub trait Engine: Send + Sync {
    /// Runs one pass, returning only once the engine and the server are in step again (or the engine is ended, or the
    /// slot's release has moved to the background). `Flow::Stop` from the sink, or `cancel`, stops the engine.
    fn generate(&self, r: &GenRequest, cancel: &Cancel, sink: &mut dyn FnMut(Step) -> Flow) -> Ended;

    fn alive(&self) -> bool;
    /// A (re)start is under way.
    fn starting(&self) -> bool;
    /// 0 until READY.
    fn max_context(&self) -> usize;
    /// The last context the engine reported, kept over a restart.
    fn known_context(&self) -> usize;
    fn restart(&self) -> Result<()>;
    /// QUIT, then terminate, then kill; EngineStuck when it survives all three.
    fn close(&self) -> Result<()>;
    /// Without waiting: a second Ctrl+C.
    fn kill(&self);
    fn exit_code(&self) -> Option<i32>;
    /// Why the engine most likely ended.
    fn death_note(&self) -> String;
    /// The INFO line's facts, a J::Map.
    fn info(&self) -> J;
    /// The batch slots (0: one request at a time).
    fn batch(&self) -> usize;
    /// One J::Map per slot, as /metrics shows them.
    fn slots_view(&self) -> Vec<J>;
    fn waiting(&self) -> usize;
    fn admitting(&self) -> usize;
    /// (read, total) of the prompt being read, and the read's tokens a second.
    fn progress(&self) -> Option<(u64, u64)>;
    fn read_rate(&self) -> Option<f64>;
    fn model_path(&self) -> Option<String>;
    /// The engine's log and where its current run starts in it.
    fn log(&self) -> Option<(PathBuf, u64)>;
}

#[derive(Clone, Debug, PartialEq)]
pub struct ToolCall {
    pub id: String,
    pub name: String,
    /// A J::Map.
    pub arguments: J,
}

#[derive(Clone, Debug, PartialEq)]
pub enum Event {
    Reasoning(String),
    Content(String),
    /// A call streamed piece by piece: ToolStart, ToolArgs.., then its whole ToolCall under the same id.
    ToolStart { id: String, name: String },
    ToolArgs { id: String, text: String },
    ToolCall(ToolCall),
}

/// Turns the reply's text into events as it arrives.
pub trait Parser: Send {
    fn feed(&mut self, delta: &str) -> Vec<Event>;
    /// The end of the reply; `reason`: the finish word ("stop", "length", "cancel", ..).
    fn finish(&mut self, reason: Option<&str>) -> Vec<Event>;
    /// In the thinking, a call written inside it included.
    fn thinking(&self) -> bool;
    /// Exactly in the thinking / in the answer.
    fn in_reasoning(&self) -> bool;
    fn in_content(&self) -> bool;
    /// The text held back because it may be the start of a tag.
    fn held(&self) -> &str;
    /// White space or text held for another reason than a tag.
    fn has_pending(&self) -> bool;
    /// The thinking's open code span or fence.
    fn in_code(&self) -> bool;
    fn think_end(&self) -> &str;
    /// Calls inside the thinking read as calls, those kept as text, and call blocks in the answer that did not read.
    fn counts(&self) -> (u64, u64, u64);
}

/// A picture's embeddings file and its token count.
pub type Encoded = (PathBuf, usize);

pub trait Vision: Send + Sync {
    fn alive(&self) -> bool;
    fn restart(&self) -> Result<()>;
    fn unload(&self);
    fn shutdown(&self);
    /// Where the embeddings files are kept.
    fn dir(&self) -> PathBuf;
    /// The caller holds the engine's turn. ClientGone between pictures once `cancel` is set.
    fn encode_all(&self, sources: &[ImageSource], cancel: &Cancel) -> Result<Vec<Encoded>>;
}

#[derive(Clone, Debug)]
pub enum ImageSource {
    /// A data: URL or a file's path, as the request has it.
    Named(String),
    /// A URL's downloaded bytes.
    Bytes(Arc<Vec<u8>>),
    /// An uploaded file.
    Stored(Arc<Stored>),
}

/// `Err(ClientGone)` once the client has left.
pub fn still_here(cancel: &Cancel) -> Result<()> {
    if cancel.is_set() { Err(Error::ClientGone) } else { Ok(()) }
}
