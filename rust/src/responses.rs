//! OpenAI's Responses API, stateless, over the chat path.
use crate::convert::Chat;
use crate::error::Result;
use crate::service::Out;
use crate::structured::Validator;
use crate::value::J;

/// The request read and checked: everything before the prompt is planned.
pub struct Request {
    pub chat: Chat,
    /// The request with the shared max tokens filled in; also the sampling fields.
    pub req: J,
    pub validator: Option<Validator>,
    /// Hosted tools left out because this server cannot run them.
    pub skipped: Vec<String>,
    /// What the assembler needs from the tools: opaque to the caller.
    pub tools: ToolNames,
}

#[derive(Default)]
pub struct ToolNames {}

/// `effort`: the server's default level; `max_tokens`: the shared Chat settings' own.
pub fn read(_req: &J, _effort: Option<&str>, _max_tokens: Option<i128>) -> Result<Request> {
    todo!()
}

/// `{"error": {"message", "type", "param", "code"}}`
pub fn error_body(_message: &str, _kind: &str, _param: Option<&str>, _code: Option<&str>) -> J {
    todo!()
}

pub struct Assembler {}

impl Assembler {
    pub fn new(_r: &Request, _model: &str, _prompt_tokens: usize) -> Assembler {
        todo!()
    }
    pub fn start(&mut self) -> Vec<J> {
        todo!()
    }
    /// The keep-alive that clients count as activity.
    pub fn in_progress(&mut self) -> J {
        todo!()
    }
    /// Checks a structured answer and strict calls at Out::Done.
    pub fn push(&mut self, _out: &Out) -> Result<Vec<J>> {
        todo!()
    }
    pub fn failed(&mut self, _message: &str, _code: &str) -> J {
        todo!()
    }
}

/// The last event's response.
pub fn collect(_events: &[J]) -> J {
    todo!()
}
