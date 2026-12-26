//! Anthropic's Messages API: the events of a reply, and the whole message from them.
use crate::service::Out;
use crate::value::J;

pub struct Stream {}

impl Stream {
    pub fn new(_model: &str, _prompt_tokens: usize) -> Stream {
        todo!()
    }
    pub fn start(&mut self) -> Vec<J> {
        todo!()
    }
    /// Each event's name is its "type".
    pub fn push(&mut self, _out: &Out) -> Vec<J> {
        todo!()
    }
}

pub fn collect(_events: &[J]) -> J {
    todo!()
}
