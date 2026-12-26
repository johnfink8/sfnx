//! JSON answers: the format asked for in the prompt, and the answer checked before it is sent.
use crate::error::Result;
use crate::value::J;

pub struct Validator {}

/// The messages with the format's requirement as a late note, and what checks the answer.
pub fn prepare_format(_format: Option<&J>, _messages: Vec<J>, _with_tools: bool) -> Result<(Vec<J>, Option<Validator>)> {
    todo!()
}

impl Validator {
    /// A strict tool's own schema.
    pub fn of_schema(_schema: &J) -> Result<Validator> {
        todo!()
    }
    /// The answer's JSON in its canonical spelling; Error::Structured when it is not what was asked for.
    pub fn check(&self, _text: &str, _finish: &str) -> Result<String> {
        todo!()
    }
}
