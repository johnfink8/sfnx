//! The engine's pure parts over JSON lines, one answer for each, for check_engine.py.
use sfnx_front::engine::protocol::{parse_bdone, parse_done, sampling_keys};
use sfnx_front::engine::state::{Slot, Use, pick_slot};
use sfnx_front::json;
use sfnx_front::value::J;
use std::io::BufRead;
use std::time::{Duration, Instant};

fn list(j: &J, k: &str) -> Vec<J> {
    if let Some(J::List(l)) = j.get(k) { l.clone() } else { panic!("no list {k}") }
}
fn int(j: &J) -> i128 {
    if let J::Int(i) = j { *i } else { panic!("not an integer: {j:?}") }
}
fn ids(j: &J) -> Vec<u32> {
    if let J::List(l) = j { l.iter().map(|t| int(t) as u32).collect() } else { panic!("not a list: {j:?}") }
}

fn main() {
    let start = Instant::now();
    for line in std::io::stdin().lock().lines() {
        let ask = json::loads(&line.unwrap()).unwrap();
        let text = |k: &str| if let Some(J::Str(s)) = ask.get(k) { s.clone() } else { panic!("no text {k}") };
        let answer = match text("what").as_str() {
            "keys" => sampling_keys(ask.get("sampling").unwrap(), &[]).into(),
            "done" => parse_done(&text("line")).map_or_else(J::from, |f| {
                J::List(vec![
                    f.generated.into(),
                    f.prompt_tokens.into(),
                    f.prompt_ms.into(),
                    f.decode_ms.into(),
                    f.finish.into(),
                    f.drafts_accepted.into(),
                    f.drafts_offered.into(),
                    f.reused.into(),
                ])
            }),
            "bdone" => parse_bdone(&text("line")).map_or_else(J::from, |d| {
                J::List(vec![
                    d.slot.into(),
                    d.produced.into(),
                    d.finish.into(),
                    d.ms.into(),
                    d.drafts_accepted.into(),
                    d.drafts_offered.into(),
                    d.rounds.into(),
                ])
            }),
            _ => {
                let slots: Vec<Slot> = list(&ask, "slots")
                    .iter()
                    .map(|s| {
                        let used = int(s.get("used").unwrap());
                        Slot {
                            usage: if s.get("busy") == Some(&J::Bool(true)) { Use::Owned } else { Use::Free },
                            held: ids(s.get("held").unwrap()),
                            used: (used > 0).then(|| start + Duration::from_secs(used as u64)),
                            ..Slot::new()
                        }
                    })
                    .collect();
                let turn = int(ask.get("turn").unwrap()) as u32;
                pick_slot(&slots, &ids(ask.get("prompt").unwrap()), Some(turn), Instant::now()).into()
            }
        };
        println!("{}", json::dumps(&answer));
    }
}
