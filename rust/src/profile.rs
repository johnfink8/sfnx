//! What the server writes around a chat template's thinking and how it reads the model's reply: one profile per format.
use crate::contract::Parser;
use crate::error::Result;
use crate::template::Template;
use crate::value::J;

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum Output {
    Qwen,
    Mistral,
}

#[derive(Debug)]
pub struct Profile {
    pub name: &'static str,
    /// The client's level (low, medium, high, xhigh) and the template's reasoning_effort for it.
    pub levels: [(&'static str, &'static str); 4],
    pub refused: &'static str,
    pub opens: &'static str,
    pub closed: &'static str,
    /// Written to end the thinking, and when the thinking budget runs out.
    pub close: &'static str,
    pub wrap_up: &'static str,
    /// The newlines the template puts between the thinking's end and a call.
    pub call_gap: usize,
    pub quoted_think_end: bool,
    pub tool_response_wrap: bool,
    pub model_card: &'static str,
    pub output: Output,
    pub stop_tokens: &'static [&'static str],
    pub turn_token: &'static str,
    /// The engine's own numbers for those (engine_limits.ENGINE_IDS).
    pub eos_ids: &'static [u32],
    pub turn_id: u32,
    pub specials: &'static [(&'static str, &'static str)],
    pub nested_tools: bool,
    pub no_thinking: Option<&'static str>,
    pub image_pad: &'static str,
    pub image_start: Option<&'static str>,
    pub image_end: Option<&'static str>,
}

impl Profile {
    /// The profile whose levels the template takes and whose prompts it writes; the error names what it does write.
    pub fn of(_template: &Template) -> std::result::Result<&'static Profile, String> {
        todo!()
    }
    /// The template's kwargs, with the client's level in the template's spelling.
    pub fn kwargs(&self, _kwargs: &J) -> Result<Vec<(String, J)>> {
        todo!()
    }
    /// The request's flat tools as the template reads them (J::Null: none).
    pub fn tools(&self, _tools: J) -> J {
        todo!()
    }
    /// `declared_only`: a call of a tool the request did not declare stays text.
    pub fn parser(&self, _thinking: bool, _tools: &J, _declared_only: bool) -> Box<dyn Parser> {
        todo!()
    }
    /// The opening of the call a tool_choice demands; `Err` for a bad choice.
    pub fn forced_call(&self, _tool_choice: Option<&J>, _tools: &J) -> Result<Option<String>> {
        todo!()
    }
}

/// llama.cpp's capability names, probed against the template: a J::Map for /props.
pub fn capabilities(_template: &Template) -> J {
    todo!()
}
