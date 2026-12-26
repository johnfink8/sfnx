//! The reply's text on its way to the parser: bytes into characters, and stop strings.
use crate::error::Result;
use crate::tokenizer::Tokenizer;
use crate::value::J;

/// Holds a character split across tokens until it is whole; invalid bytes become U+FFFD as Python's decoder makes them.
#[derive(Default)]
pub struct Detokenizer {}

impl Detokenizer {
    pub fn push(&mut self, _tok: &Tokenizer, _id: u32) -> String {
        todo!()
    }
    pub fn pending(&self) -> bool {
        todo!()
    }
}

/// OpenAI's `stop` or Anthropic's `stop_sequences`, empty strings left out.
pub fn stop_strings(_req: &J) -> Result<Vec<String>> {
    todo!()
}

/// Cuts the answer at the first stop string, holding back only a tail that may be the start of one.
pub struct StopMatcher {
    pub hit: Option<String>,
}

impl StopMatcher {
    pub fn new(_stops: Vec<String>) -> StopMatcher {
        todo!()
    }
    pub fn push(&mut self, _text: &str) -> String {
        todo!()
    }
    pub fn flush(&mut self) -> String {
        todo!()
    }
}

/// Whether the text ends inside a Markdown fence or inline code span.
pub fn in_open_code(_text: &str) -> bool {
    todo!()
}
