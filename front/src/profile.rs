//! What the server writes around a chat template's thinking and how it reads the model's reply: one profile per format.
use crate::contract::Parser;
use crate::convert::{py_ascii, tool_choice_of};
use crate::error::{Error, Result};
use crate::template::Template;
use crate::value::{J, py_repr};
use crate::{json, parser};
use regex::Regex;
use std::io::Write;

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
    /// The engine's own numbers for those (tools/sfnx.cpp EOS and TURN).
    pub eos_ids: &'static [u32],
    pub turn_id: u32,
    pub specials: &'static [(&'static str, &'static str)],
    pub nested_tools: bool,
    pub no_thinking: Option<&'static str>,
    pub image_pad: &'static str,
    pub image_start: Option<&'static str>,
    pub image_end: Option<&'static str>,
}

macro_rules! wrap_up {
    ($close:literal) => {
        concat!("\n\nI have thought about this long enough; time to give my answer.", $close)
    };
}

/// Qwen3.8-Flash-Next and the 27B (data/tokenizer): high is its xhigh, its default.
pub static QWEN38: Profile = Profile {
    name: "qwen3.8",
    levels: [("low", "low"), ("medium", "medium"), ("high", "xhigh"), ("xhigh", "xhigh")],
    refused: "off",
    opens: "<|im_start|>assistant\n<think>\n",
    closed: "<|im_start|>assistant\n<think>\n\n</think>\n\n",
    close: "\n</think>\n\n",
    wrap_up: wrap_up!("\n</think>\n\n"),
    call_gap: 2,
    quoted_think_end: true,
    tool_response_wrap: true,
    model_card: "qwen4exp",
    output: Output::Qwen,
    stop_tokens: &["<|endoftext|>", "<|im_end|>"],
    turn_token: "<|im_start|>",
    eos_ids: &[248044, 248046],
    turn_id: 248045,
    specials: &[],
    nested_tools: false,
    no_thinking: None,
    image_pad: "<|image_pad|>",
    image_start: Some("<|vision_start|>"),
    image_end: None,
};

/// Qwen4-35B-A3B (data/tokenizer-35b): it has no medium; a client's medium (OpenAI's default level) is its default.
pub static QWEN4: Profile = Profile {
    name: "qwen4",
    levels: [("low", "low"), ("medium", "high"), ("high", "high"), ("xhigh", "xhigh")],
    refused: "medium",
    opens: "<|im_start|>assistant\n<think>",
    closed: "<|im_start|>assistant\n<think></think>",
    close: "</think>",
    wrap_up: wrap_up!("</think>"),
    call_gap: 0,
    quoted_think_end: false,
    tool_response_wrap: false,
    model_card: "qwen4",
    ..QWEN38
};

/// Mistral 5 Nano (data/tokenizer-nano): no generation prompt (the model opens [THINK] itself), the effort in
/// [MODEL_SETTINGS] as low, high or max, and no way to turn the thinking off.
pub static NANO: Profile = Profile {
    name: "nano",
    levels: [("low", "low"), ("medium", "high"), ("high", "high"), ("xhigh", "max")],
    refused: "medium",
    opens: "[/INST]",
    closed: "[/INST]",
    close: "[/THINK]",
    wrap_up: wrap_up!("[/THINK]"),
    call_gap: 0,
    quoted_think_end: false,
    tool_response_wrap: false,
    model_card: "nano",
    output: Output::Mistral,
    stop_tokens: &["</s>"],
    turn_token: "[INST]",
    eos_ids: &[2],
    turn_id: 3,
    specials: &[("bos_token", "<s>"), ("eos_token", "</s>")],
    nested_tools: true,
    no_thinking: Some("low"),
    image_pad: "[IMG]",
    image_start: None,
    image_end: Some("[IMG_END]"),
};

const PROFILES: [&Profile; 3] = [&QWEN38, &QWEN4, &NANO];

fn message<const N: usize>(role: &str, content: &str, more: [(&str, J); N]) -> J {
    let mut m = J::obj([("role", role.into()), ("content", content.into())]);
    more.into_iter().for_each(|(k, v)| m.set(k, v));
    m
}

impl Profile {
    /// The profile whose levels the template takes and whose prompts it writes; the error names what it does write.
    pub fn of(template: &Template) -> std::result::Result<&'static Profile, String> {
        let render = |kwargs: &[(&str, J)]| {
            let kwargs = kwargs.iter().map(|(k, v)| (k.to_string(), v.clone())).collect();
            template.render(vec![message("user", "profile_probe_user", [])], J::Null, kwargs, false)
        };
        let (thinking, off) = (render(&[]), render(&[("enable_thinking", false.into())]));
        let ends = |r: &std::result::Result<String, String>, end: &str| r.as_ref().is_ok_and(|s| s.ends_with(end));
        for p in PROFILES {
            let level = |l: &str| render(&[("reasoning_effort", l.into())]);
            if ends(&thinking, p.opens) && p.levels.iter().all(|(_, l)| ends(&level(l), p.opens)) && ends(&off, p.closed) && level(p.refused).is_err() {
                return Ok(p);
            }
        }
        let tail = |r: &std::result::Result<String, String>| match r {
            Ok(s) => py_repr(&J::from(&s[s.char_indices().rev().nth(39).map_or(0, |(i, _)| i)..])),
            Err(e) => format!("in an error ({e})"),
        };
        Err(format!(
            "the chat template is none this server knows ({}): its generation prompt ends {} thinking and {} with enable_thinking=false",
            PROFILES.map(|p| p.name).join(", "),
            tail(&thinking),
            tail(&off)
        ))
    }

    /// The template's kwargs, with the client's level in the template's spelling.
    pub fn kwargs(&self, kwargs: &J) -> Result<Vec<(String, J)>> {
        let mut out = kwargs.clone();
        let mut level = None;
        if let (Some(lowest), Some(J::Bool(false)), J::Map(m)) = (self.no_thinking, kwargs.get("enable_thinking"), &mut out) {
            m.retain(|(k, _)| k != "enable_thinking");
            level = Some(lowest);
        } else if let Some(given) = kwargs.get("reasoning_effort").filter(|l| !l.is_null()) {
            level = self.levels.iter().find(|(l, _)| given.str() == Some(l)).map(|(_, l)| *l);
            if level.is_none() {
                return Err(Error::Invalid(format!("reasoning effort {} has no level in the {} template", py_repr(given), self.name)));
            }
        }
        self.specials.iter().for_each(|(k, v)| out.set(k, (*v).into()));
        if let Some(level) = level {
            out.set("reasoning_effort", level.into());
        }
        let J::Map(out) = out else { unreachable!("set() takes only a map") };
        Ok(out)
    }

    /// The request's flat tools as the template reads them (J::Null: none).
    pub fn tools(&self, tools: J) -> J {
        match tools {
            J::List(l) if self.nested_tools => J::List(l.into_iter().map(|t| J::obj([("type", "function".into()), ("function", t)])).collect()),
            tools => tools,
        }
    }

    /// `declared_only`: a call of a tool the request did not declare stays text.
    pub fn parser(&self, thinking: bool, tools: &J, declared_only: bool) -> Box<dyn Parser> {
        match self.output {
            Output::Qwen => parser::qwen(thinking, tools, self.quoted_think_end, declared_only),
            // a template that cannot turn the thinking off may always open it
            Output::Mistral => parser::mistral(thinking || self.no_thinking.is_some(), tools, declared_only),
        }
    }

    /// The opening of the call a tool_choice demands, which the server writes itself. A choice it cannot honour (an
    /// unknown shape, a name that is no tool, any tool of none) is logged and leaves it to the model: a client's odd
    /// choice does not stop its request.
    pub fn forced_call(&self, tool_choice: Option<&J>, tools: &J) -> Result<Option<String>> {
        let (mut kind, mut name) = tool_choice_of(tool_choice)?;
        if kind == "auto" || kind == "none" {
            return Ok(None);
        }
        let names: Vec<&str> = tools.list().unwrap_or(&[]).iter().filter_map(|t| t.get("name")?.str()).collect();
        if let (true, Some(first)) = (kind == "required", names.first()) {
            if names.iter().any(|n| n != first) {
                return Ok(Some(match self.output {
                    Output::Qwen => "<tool_call>\n<function=".to_owned(),
                    Output::Mistral => "[TOOL_CALLS]".to_owned(),
                }));
            }
            (kind, name) = ("named".to_owned(), Some(first.to_string())); // one tool to call: the model cannot invent another
        }
        if let Some(name) = name.filter(|n| kind == "named" && names.contains(&n.as_str())) {
            return Ok(Some(match self.output {
                Output::Qwen => format!("<tool_call>\n<function={name}>\n"),
                Output::Mistral => format!("[TOOL_CALLS]{name}[ARGS]"),
            }));
        }
        let choice: String = py_ascii(tool_choice.unwrap_or(&J::Null)).chars().take(200).collect();
        // a journal that is gone must not end the request
        let _ = writeln!(
            std::io::stdout(),
            "[sfnx] tool_choice {choice} is not supported here (or names no tool of the request): the model decides, as with \"auto\""
        )
        .and_then(|()| std::io::stdout().flush());
        Ok(None)
    }
}

/// llama.cpp's capability names, probed against the template: a J::Map for /props. A template that refuses a role or a
/// feature, or fails on it in any way, has that feature off.
pub fn capabilities(template: &Template) -> J {
    let render = |messages: Vec<J>, tools: &J| template.render(messages, tools.clone(), vec![], false).unwrap_or_default();
    let user = || message("user", "strata_caps_user", []);
    let flat = J::List(
        (0..2)
            .map(|i| {
                let arg = J::obj([("arg", J::obj([("type", "string".into())]))]);
                J::obj([
                    ("name", format!("strata_caps_call_{i}").into()),
                    ("description", "strata_caps_description".into()),
                    ("parameters", J::obj([("type", "object".into()), ("properties", arg)])),
                ])
            })
            .collect(),
    );
    let mut tools = flat;
    let mut prompt = render(vec![user()], &tools);
    if !prompt.contains("strata_caps_call_0") {
        tools = NANO.tools(tools); // some templates read OpenAI's nested tools
        prompt = render(vec![user()], &tools);
    }
    let calls_supported = |count: usize| {
        let range = || 0..count;
        let calls: Vec<J> = range()
            .map(|i| J::obj([("name", format!("strata_caps_call_{i}").into()), ("arguments", J::obj([("arg", format!("strata_caps_arg_{i}").into())]))]))
            .collect();
        let id = |i: usize| J::from(format!("stratacp{i}")); // Mistral's call ids: nine letters and digits
        let sent = calls.iter().enumerate().map(|(i, c)| J::obj([("type", "function".into()), ("id", id(i)), ("function", c.clone())])).collect();
        let mut messages = vec![user(), message("assistant", "", [("tool_calls", J::List(sent))])];
        messages.extend(range().map(|i| message("tool", &format!("strata_caps_result_{i}"), [("tool_call_id", id(i))])));
        messages.push(user());
        let prompt = render(messages, &tools);
        let got = mistral_calls(&prompt).unwrap_or_else(|| qwen_calls(&prompt));
        got.is_some_and(|got| got == calls) && range().all(|i| prompt.contains(&format!("strata_caps_result_{i}")))
    };
    let system = render(vec![message("system", "strata_caps_system", []), user()], &J::Null);
    let history = vec![user(), message("assistant", "strata_caps_answer", [("reasoning_content", "strata_caps_reasoning".into())]), user()];
    let has = |s: &str| prompt.contains(s);
    let shown = has("strata_caps_call_0") && has("strata_caps_description");
    J::obj([
        ("supports_tools", (shown && (has("<tool_call>") && has("<function=") || has("[AVAILABLE_TOOLS]"))).into()),
        ("supports_tool_calls", calls_supported(1).into()),
        ("supports_system_role", system.contains("strata_caps_system").into()),
        ("supports_parallel_tool_calls", calls_supported(2).into()),
        ("supports_preserve_reasoning", render(history, &J::Null).contains("strata_caps_reasoning").into()),
    ])
}

/// The probe's calls in Mistral's format; None when the prompt has none, Some(None) when one's arguments are no JSON.
fn mistral_calls(prompt: &str) -> Option<Option<Vec<J>>> {
    let call = Regex::new(r"\[TOOL_CALLS\](strata_caps_call_\d+)\[ARGS\](\{[^\[]*?\})(?:\[|</s>)").expect("a fixed pattern");
    let (mut out, mut at) = (vec![], 0);
    while let Some(m) = call.captures_at(prompt, at) {
        at = m.get(2).expect("the pattern has two groups").end();
        out.push(json::loads(&m[2]).ok().map(|args| J::obj([("name", m[1].into()), ("arguments", args)])));
    }
    (!out.is_empty()).then(|| out.into_iter().collect())
}

/// The probe's calls in Qwen's format. The instructions hold example calls too: only whole ones of the probe's count.
fn qwen_calls(prompt: &str) -> Option<Vec<J>> {
    let body = Regex::new(r"(?s)<tool_call>\s*(<function=strata_caps_call_\d+>.*?</function>)\s*</tool_call>").expect("a fixed pattern");
    let read = |m: regex::Captures| parser::parse_tool_call(&m[1], None).ok().map(|c| J::obj([("name", c.name.into()), ("arguments", c.arguments)]));
    body.captures_iter(prompt).map(read).collect()
}

#[cfg(test)]
mod tests;
