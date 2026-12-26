//! The reply's text into reasoning, content and tool calls: Qwen's format and Mistral's.
use crate::contract::{Parser, ToolCall};
use crate::value::J;

pub fn qwen(_thinking: bool, _tools: &J, _quoted_think_end: bool, _declared_only: bool) -> Box<dyn Parser> {
    todo!()
}

pub fn mistral(_thinking: bool, _tools: &J, _declared_only: bool) -> Box<dyn Parser> {
    todo!()
}

/// One call's body (`<function=..>..</function>`) with its schema, if declared.
pub fn parse_tool_call(_body: &str, _schema: Option<&J>) -> Result<ToolCall, String> {
    todo!()
}
