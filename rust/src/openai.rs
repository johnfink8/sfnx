//! Chat completions: the chunks of a reply, and the whole answer from them.
use crate::error::Result;
use crate::service::Out;
use crate::structured::Validator;
use crate::value::J;

/// One reply's chunks. With a validator the content is held until it is checked, and only the reasoning streams.
pub struct Stream {}

impl Stream {
    pub fn new(_model: &str, _prompt_tokens: usize, _validator: Option<Validator>) -> Stream {
        todo!()
    }
    /// The chunks before anything is generated.
    pub fn start(&mut self) -> Vec<J> {
        todo!()
    }
    /// The chunks of one step (none: a keep-alive is due only for Out::Ping).
    pub fn push(&mut self, _out: &Out) -> Result<Vec<J>> {
        todo!()
    }
}

/// The non-streamed answer.
pub fn collect(_chunks: &[J]) -> J {
    todo!()
}
