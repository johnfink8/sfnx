//! A request's messages and tools in the template's shape.
use crate::error::Result;
use crate::value::J;

/// The message key of a note added after the conversation, which the next turn's prompt may not carry.
pub const LATE_NOTE: &str = "strata_late_note";

/// What the template renders: the messages, the flat tools (J::Null: none), and the template kwargs (a J::Map) in the
/// client's thinking levels.
#[derive(Clone, Debug)]
pub struct Chat {
    pub messages: Vec<J>,
    pub tools: J,
    pub kwargs: J,
}

pub fn openai_to_messages(_req: &J) -> Result<Chat> {
    todo!()
}

pub fn anthropic_to_messages(_req: &J, _think_unasked: bool) -> Result<Chat> {
    todo!()
}

/// A client's reasoning effort as template kwargs (a J::Map); an unknown one is refused.
pub fn effort_kwargs(_value: &J) -> Result<J> {
    todo!()
}

/// "auto", "none", "any" or "tool", and the tool's name.
pub fn tool_choice_of(_choice: Option<&J>) -> Result<(String, Option<String>)> {
    todo!()
}

/// The image sources in prompt order.
pub fn images_of(_messages: &[J]) -> Vec<String> {
    todo!()
}

/// A stable order for a conversation's tools, so a client that shuffles them keeps its cached prefix.
pub fn stable_tool_order(_tools: Vec<J>, _name_of: &dyn Fn(&J) -> String) -> Vec<J> {
    todo!()
}
