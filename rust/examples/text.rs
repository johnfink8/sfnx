//! The text parts for check_text.py: one JSON request a line on stdin, one JSON answer a line on stdout.
//!   text DATA      DATA: the folder of the tokenizer packs (data/)
use sfnx_front::contract::{Event, Parser};
use sfnx_front::convert::{self, Chat};
use sfnx_front::error::Result;
use sfnx_front::json::{dumps, loads};
use sfnx_front::profile::{Output, Profile, capabilities};
use sfnx_front::reply::{Detokenizer, StopMatcher, in_open_code, stop_strings};
use sfnx_front::template::Template;
use sfnx_front::tokenizer::Tokenizer;
use sfnx_front::value::J;
use sfnx_front::parser;
use std::io::{BufRead, Write};
use std::path::PathBuf;

const PACKS: [&str; 3] = ["tokenizer", "tokenizer-35b", "tokenizer-nano"];

struct Packs {
    data: PathBuf,
    toks: Vec<Option<Tokenizer>>,
    profiles: Vec<&'static Profile>,
}

/// A call's id by its order of appearance, once its shape is checked.
fn number(ids: &mut Vec<String>, id: &str) -> J {
    let hex = id.strip_prefix("call_").expect("an id starts with call_");
    assert!(hex.len() == 24 && hex.bytes().all(|b| matches!(b, b'0'..=b'9' | b'a'..=b'f')), "{id}");
    let i = ids.iter().position(|x| x == id).unwrap_or_else(|| {
        ids.push(id.to_owned());
        ids.len() - 1
    });
    i.into()
}

fn events(evs: Vec<Event>, ids: &mut Vec<String>) -> J {
    let list = evs.into_iter().map(|e| {
        J::List(match e {
            Event::Reasoning(t) => vec!["reasoning".into(), t.into()],
            Event::Content(t) => vec!["content".into(), t.into()],
            Event::ToolStart { id, name } => vec!["tool_start".into(), number(ids, &id), name.into()],
            Event::ToolArgs { id, text } => vec!["tool_args".into(), number(ids, &id), text.into()],
            Event::ToolCall(c) => vec!["tool_call".into(), number(ids, &c.id), c.name.into(), c.arguments],
        })
    });
    J::List(list.collect())
}

fn state(p: &dyn Parser) -> J {
    let (rescued, refused, unread) = p.counts();
    let flags = [p.thinking(), p.in_reasoning(), p.in_content(), p.has_pending(), p.in_code()];
    let mut out: Vec<J> = flags.map(J::from).to_vec();
    out.extend([p.held().into(), rescued.into(), refused.into(), unread.into()]);
    J::List(out)
}

fn strings(v: &J) -> Vec<String> {
    v.list().expect("a list").iter().map(|x| x.str().expect("strings").to_owned()).collect()
}

fn answer(r: Result<J>) -> J {
    match r {
        Ok(v) => J::obj([("ok", v)]),
        Err(e) => J::obj([("error", e.to_string().into())]),
    }
}

fn run(q: &J, packs: &mut Packs) -> J {
    let get = |k: &str| q.get(k).unwrap_or(&J::Null);
    let text = |k: &str| get(k).str().expect("a string");
    let flag = |k: &str| get(k).truthy();
    match text("do") {
        "parser" => {
            let mut p = match text("format") {
                "qwen" => parser::qwen(flag("thinking"), get("tools"), flag("quoted"), flag("declared_only")),
                _ => parser::mistral(flag("thinking"), get("tools"), flag("declared_only")),
            };
            let (mut ids, mut out) = (vec![], vec![]);
            for piece in strings(get("pieces")) {
                let evs = events(p.feed(&piece), &mut ids);
                out.push(J::List(vec![evs, state(&*p)]));
            }
            let evs = events(p.finish(get("reason").str()), &mut ids);
            out.push(J::List(vec![evs, state(&*p)]));
            J::List(out)
        }
        "convert" => {
            let req = get("req");
            let anthropic = flag("anthropic");
            let chat = if anthropic { convert::anthropic_to_messages(req, flag("think_unasked")) } else { convert::openai_to_messages(req) };
            answer(chat.and_then(|Chat { messages, tools, kwargs }| {
                let budget = convert::anthropic_budget(req).filter(|_| anthropic).map(J::Int);
                let images = convert::images_of(&messages).into_iter().map(J::from).collect();
                let kind = convert::tool_choice_of(req.get("tool_choice"))?;
                let mut seen = vec![];
                for p in &packs.profiles {
                    let force = p.forced_call(req.get("tool_choice"), &tools)?;
                    seen.push(J::List(vec![p.name.into(), J::Map(p.kwargs(&kwargs)?), p.tools(tools.clone()), force.into()]));
                }
                Ok(J::List(vec![
                    J::List(messages),
                    tools,
                    kwargs,
                    budget.or_else(|| req.get("reasoning_budget_tokens").cloned()).into(),
                    J::List(images),
                    J::List(vec![kind.0.into(), kind.1.into()]),
                    J::List(seen),
                ]))
            }))
        }
        "stop" => answer(stop_strings(get("req")).map(|stops| {
            let mut m = StopMatcher::new(stops);
            let mut out: Vec<J> = strings(get("pieces")).iter().map(|p| J::List(vec![m.push(p).into(), m.hit.clone().into()])).collect();
            out.push(m.flush().into());
            J::List(out)
        })),
        "detok" => {
            let k = PACKS.iter().position(|p| *p == text("pack")).expect("a pack");
            let tok = packs.toks[k].get_or_insert_with(|| Tokenizer::load(&packs.data.join(PACKS[k])).expect("the pack loads"));
            let ids: Vec<u32> = get("ids").list().expect("ids").iter().map(|i| i.num().expect("a number") as u32).collect();
            let mut d = Detokenizer::default();
            let steps = ids.iter().map(|id| J::List(vec![d.push(tok, *id).into(), d.pending().into()])).collect();
            J::List(vec![J::List(steps), tok.decode(&ids).expect("ids of the vocabulary").into()])
        }
        "open_code" => in_open_code(text("text")).into(),
        "template" => match Template::new(text("source")) {
            Ok(t) => J::List(vec![Profile::of(&t).map(|p| p.name).unwrap_or("none").into(), capabilities(&t)]),
            Err(e) => e.into(),
        },
        "profile" => J::List(packs.profiles.iter().map(|p| profile(p)).collect()),
        other => panic!("no such check: {other}"),
    }
}

fn profile(p: &Profile) -> J {
    J::obj([
        ("name", p.name.into()),
        ("levels", J::Map(p.levels.iter().map(|(k, v)| (k.to_string(), (*v).into())).collect())),
        ("refused", p.refused.into()),
        ("opens", p.opens.into()),
        ("closed", p.closed.into()),
        ("close", p.close.into()),
        ("wrap_up", p.wrap_up.into()),
        ("call_gap", p.call_gap.into()),
        ("quoted_think_end", p.quoted_think_end.into()),
        ("tool_response_wrap", p.tool_response_wrap.into()),
        ("model_card", p.model_card.into()),
        ("output", if p.output == Output::Qwen { "qwen" } else { "mistral" }.into()),
        ("stop_tokens", J::List(p.stop_tokens.iter().map(|s| (*s).into()).collect())),
        ("turn_token", p.turn_token.into()),
        ("specials", J::List(p.specials.iter().map(|(k, v)| J::List(vec![(*k).into(), (*v).into()])).collect())),
        ("nested_tools", p.nested_tools.into()),
        ("no_thinking", p.no_thinking.into()),
        ("image_pad", p.image_pad.into()),
        ("image_start", p.image_start.into()),
        ("image_end", p.image_end.into()),
        ("engine_ids", J::List(vec![J::List(p.eos_ids.iter().map(|i| (*i).into()).collect()), p.turn_id.into()])),
    ])
}

fn main() {
    let data = PathBuf::from(std::env::args().nth(1).expect("usage: text DATA"));
    let profiles = PACKS.map(|p| {
        let source = std::fs::read_to_string(data.join(p).join("chat_template.jinja")).expect("the pack has a template");
        Profile::of(&Template::new(&source).expect("the template loads")).expect("a known template")
    });
    let mut packs = Packs { data, toks: vec![None, None, None], profiles: profiles.to_vec() };
    for line in std::io::stdin().lock().lines() {
        let q = loads(&line.expect("stdin is text")).expect("a JSON line");
        writeln!(std::io::stdout(), "{}", dumps(&run(&q, &mut packs))).expect("stdout is open");
    }
}
