//! A scripted engine: every API path without a GPU.
use crate::contract::{Cancel, Ended, Engine, Flow, GenRequest, Step};
use crate::error::Result;
use crate::tokenizer::Tokenizer;
use crate::value::J;
use std::path::PathBuf;
use std::sync::Arc;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::time::{Duration, Instant};

pub struct Script {
    pub texts: Vec<String>,
    /// Ends every reply (the profile's last stop token).
    pub end: String,
    /// Repeat the texts by position instead of staying on the last one.
    pub cycle: bool,
    pub delay_s: f64,
    pub max_context: usize,
}

struct Mock {
    replies: Vec<Vec<u32>>,
    cycle: bool,
    delay: Duration,
    max_context: usize,
    turns: AtomicUsize,
}

pub fn start(tok: Arc<Tokenizer>, script: Script) -> Arc<dyn Engine> {
    let reply = |text: &String| {
        let mut ids = Vec::new();
        for part in [text, &script.end] {
            tok.encode(part, &[], &mut ids, &mut Vec::new());
        }
        ids
    };
    Arc::new(Mock {
        replies: script.texts.iter().map(reply).collect(),
        cycle: script.cycle,
        delay: Duration::try_from_secs_f64(script.delay_s).unwrap_or_default(),
        max_context: script.max_context,
        turns: AtomicUsize::new(0),
    })
}

impl Engine for Mock {
    /// The next text, one token a step; no figures, as no DONE line comes.
    fn generate(&self, r: &GenRequest, cancel: &Cancel, sink: &mut dyn FnMut(Step) -> Flow) -> Ended {
        let turn = self.turns.fetch_add(1, Ordering::SeqCst);
        let n = self.replies.len();
        let reply = if n == 0 { &[][..] } else { &self.replies[if self.cycle { turn % n } else { turn.min(n - 1) }] };
        for t in reply.iter().take(r.max_new) {
            let due = Instant::now() + self.delay;
            while !cancel.is_set() && Instant::now() < due {
                std::thread::sleep((due - Instant::now()).min(Duration::from_millis(100)));
            }
            if cancel.is_set() || sink(Step::Token(*t)) == Flow::Stop {
                break;
            }
        }
        Ended { figures: None, result: Ok(()) }
    }
    fn alive(&self) -> bool {
        true
    }
    fn starting(&self) -> bool {
        false
    }
    fn max_context(&self) -> usize {
        self.max_context
    }
    fn known_context(&self) -> usize {
        self.max_context
    }
    fn restart(&self) -> Result<()> {
        Ok(())
    }
    fn close(&self) -> Result<()> {
        Ok(())
    }
    fn kill(&self) {}
    fn exit_code(&self) -> Option<i32> {
        None
    }
    fn death_note(&self) -> String {
        String::new()
    }
    fn info(&self) -> J {
        J::Map(Vec::new())
    }
    fn batch(&self) -> usize {
        0
    }
    fn slots_view(&self) -> Vec<J> {
        Vec::new()
    }
    fn waiting(&self) -> usize {
        0
    }
    fn admitting(&self) -> usize {
        0
    }
    fn progress(&self) -> Option<(u64, u64)> {
        None
    }
    fn read_rate(&self) -> Option<f64> {
        None
    }
    fn model_path(&self) -> Option<String> {
        None
    }
    fn log(&self) -> Option<(PathBuf, u64)> {
        None
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn tok() -> Arc<Tokenizer> {
        Arc::new(Tokenizer::load(concat!(env!("CARGO_MANIFEST_DIR"), "/../data/tokenizer").as_ref()).unwrap())
    }
    fn ids(tok: &Tokenizer, text: &str) -> Vec<u32> {
        let mut ids = Vec::new();
        tok.encode(text, &[], &mut ids, &mut Vec::new());
        ids
    }
    fn reply(e: &dyn Engine, max_new: usize, most: usize, cancel: &Cancel) -> Vec<u32> {
        let r = GenRequest { ids: &[1], keep: None, max_new, sampling: &J::Map(vec![]), embeddings: None, image_keys: &[] };
        let mut out = Vec::new();
        let end = e.generate(&r, cancel, &mut |s| {
            if let Step::Token(t) = s {
                out.push(t);
            }
            if out.len() >= most { Flow::Stop } else { Flow::Go }
        });
        assert!(end.result.is_ok() && end.figures.is_none());
        out
    }

    #[test]
    fn the_texts_in_turn() {
        let tok = tok();
        let script = |cycle| Script {
            texts: vec!["one two".into(), "<think>three".into()],
            end: "<|im_end|>".into(),
            cycle,
            delay_s: 0.0,
            max_context: 4096,
        };
        let (one, two) = (ids(&tok, "one two<|im_end|>"), ids(&tok, "<think>three<|im_end|>"));
        assert_eq!(one.last(), Some(&248046));
        let c = Cancel::default();
        for (cycle, third) in [(false, &two), (true, &one)] {
            let e = start(tok.clone(), script(cycle));
            assert_eq!([&reply(&*e, 99, 99, &c), &reply(&*e, 99, 99, &c), &reply(&*e, 99, 99, &c)], [&one, &two, third]);
        }
        let e = start(tok.clone(), script(false));
        assert_eq!(reply(&*e, 1, 99, &c), one[..1]);
        assert_eq!(reply(&*e, 99, 2, &c), two[..2]);
        c.set();
        assert!(reply(&*e, 99, 99, &c).is_empty());
    }

    #[test]
    fn a_cancel_ends_a_slow_reply() {
        let e = start(tok(), Script { texts: vec!["slow".into()], end: "<|im_end|>".into(), cycle: false, delay_s: 60.0, max_context: 1 });
        let c = Cancel::default();
        let c2 = c.clone();
        let t = std::thread::spawn(move || {
            std::thread::sleep(Duration::from_millis(100));
            c2.set();
        });
        let t0 = Instant::now();
        assert!(reply(&*e, 9, 9, &c).is_empty());
        assert!(t0.elapsed() < Duration::from_millis(600));
        t.join().unwrap();
    }
}
