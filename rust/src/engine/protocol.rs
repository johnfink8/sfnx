//! The engine's line protocol (tools/sfnx.cpp): the request lines written, and the lines read back.
use crate::contract::{Figures, GenRequest};
use crate::value::{J, py_float};
use std::io::Write;
use std::os::unix::ffi::OsStrExt;

// The engine's limits, each beside the C++ it repeats (the test below reads those sources).
/// tools/sfnx.cpp refuses a prompt + max_new + this over the context.
pub const CTX_SLACK: usize = 8;
/// tools/sfnx_input.hpp MAX_SLOTS.
pub const PARALLEL_MAX: usize = 8;
/// src/engine.hpp Engine::PEN_CAP: the longest penalty window.
pub const PENALTY_LAST_N_MAX: i128 = 4096;
/// src/session.hpp Sampling::pen_last_n: the window when a request names none.
pub const PENALTY_LAST_N_DEFAULT: i128 = 64;
/// src/kernels.hpp TOPK_N: the candidates a row keeps, so the widest top_k.
pub const TOP_K_MAX: i128 = 64;
/// src/session.hpp Sampling::seed is a uint64_t.
pub const SEED_MAX: i128 = u64::MAX as i128;

/// A slot's `BDONE <slot> <produced> <finish> <ms> <drafts_accepted> <drafts_offered> <rounds>`.
#[derive(Clone, Debug, PartialEq)]
pub struct SlotDone {
    pub slot: usize,
    pub produced: u64,
    pub finish: String,
    pub ms: f64,
    pub drafts_accepted: u64,
    pub drafts_offered: u64,
    pub rounds: u64,
}

/// Python's repr of a string, for messages.
fn repr(s: &str) -> String {
    let q = if s.contains('\'') && !s.contains('"') { '"' } else { '\'' };
    let mut out = String::from(q);
    for c in s.chars() {
        match c {
            '\\' => out.push_str("\\\\"),
            '\n' => out.push_str("\\n"),
            '\r' => out.push_str("\\r"),
            '\t' => out.push_str("\\t"),
            c if c == q => out.extend(['\\', c]),
            c if c < ' ' || ('\u{7f}'..'\u{a1}').contains(&c) => out.push_str(&format!("\\x{:02x}", c as u32)),
            c => out.push(c),
        }
    }
    out.push(q);
    out
}

struct Fields<'a> {
    line: &'a str,
    words: Vec<&'a str>,
}

impl<'a> Fields<'a> {
    fn of(line: &'a str, kind: &str, n: usize) -> Result<Fields<'a>, String> {
        let words: Vec<&str> = line.split_whitespace().collect();
        if words.first() != Some(&kind) || words.len() != n + 1 {
            let had = words.len() as i64 - 1;
            return Err(format!("the engine's {kind} line has {had} fields, not {n}: {}", shown(line)));
        }
        Ok(Fields { line, words })
    }
    fn bad(&self, i: usize, name: &str) -> String {
        format!("the engine's {} line has {name}={}: {}", self.words[0], repr(self.words[i]), shown(self.line))
    }
    fn whole(&self, i: usize, name: &str) -> Result<u64, String> {
        let w = self.words[i];
        w.bytes().all(|b| b.is_ascii_digit()).then(|| w.parse().ok()).flatten().ok_or_else(|| self.bad(i, name))
    }
    fn time(&self, i: usize, name: &str) -> Result<f64, String> {
        self.words[i].parse().ok().filter(|v: &f64| v.is_finite() && *v >= 0.0).ok_or_else(|| self.bad(i, name))
    }
    fn finish(&self, i: usize) -> Result<String, String> {
        let w = self.words[i];
        if ["stop", "length", "cancel"].contains(&w) { Ok(w.to_owned()) } else { Err(self.bad(i, "finish")) }
    }
}

fn shown(line: &str) -> String {
    repr(&line.trim().chars().take(200).collect::<String>())
}

/// `DONE <generated> <prompt_tokens> <prompt_ms> <decode_ms> <finish> <drafts_accepted> <drafts_offered> <reused>`; the
/// error names the field that is not of its kind.
pub fn parse_done(line: &str) -> Result<Figures, String> {
    let f = Fields::of(line, "DONE", 8)?;
    Ok(Figures {
        generated: f.whole(1, "generated")?,
        prompt_tokens: f.whole(2, "prompt_tokens")?,
        prompt_ms: f.time(3, "prompt_ms")?,
        decode_ms: f.time(4, "decode_ms")?,
        finish: f.finish(5)?,
        drafts_accepted: f.whole(6, "drafts_accepted")?,
        drafts_offered: f.whole(7, "drafts_offered")?,
        reused: f.whole(8, "reused")?,
    })
}

pub fn parse_bdone(line: &str) -> Result<SlotDone, String> {
    let f = Fields::of(line, "BDONE", 7)?;
    Ok(SlotDone {
        slot: f.whole(1, "slot")? as usize,
        produced: f.whole(2, "produced")?,
        finish: f.finish(3)?,
        ms: f.time(4, "ms")?,
        drafts_accepted: f.whole(5, "drafts_accepted")?,
        drafts_offered: f.whole(6, "drafts_offered")?,
        rounds: f.whole(7, "rounds")?,
    })
}

/// ` name=repr(v)`
fn float(keys: &mut String, name: &str, v: f64) {
    keys.push_str(&format!(" {name}="));
    match v {
        f64::INFINITY => keys.push_str("inf"),
        f64::NEG_INFINITY => keys.push_str("-inf"),
        v if v.is_nan() => keys.push_str("nan"),
        v => py_float(v, keys),
    }
}

/// The request line's sampling keys, each with a space before it. An absent temperature keeps the engine's default,
/// greedy, which 0 means too.
pub fn sampling_keys(sampling: &J, image_keys: &[String]) -> String {
    let mut keys = String::new();
    // isinstance(x, (int, float)): a bool is a number too
    let num = |k: &str| match sampling.get(k) {
        Some(J::Bool(b)) => Some(f64::from(u8::from(*b))),
        v => v.and_then(J::num),
    };
    let whole = |k: &str| match sampling.get(k) {
        Some(J::Int(i)) => Some(*i),
        _ => None,
    };
    if let Some(t) = num("temperature").filter(|t| *t > 0.0) {
        float(&mut keys, "temperature", t);
    }
    if let Some(p) = num("top_p").filter(|p| *p < 1.0) {
        float(&mut keys, "top_p", p);
    }
    if let Some(k) = whole("top_k").filter(|k| *k >= 0) {
        // 0 ("off") and lists wider than the engine keeps get all it has
        keys.push_str(&format!(" top_k={}", if (1..=TOP_K_MAX).contains(&k) { k } else { TOP_K_MAX }));
    }
    if let Some(p) = num("min_p").filter(|p| *p > 0.0 && *p <= 1.0) {
        float(&mut keys, "min_p", p);
    }
    let mut penalised = false;
    for (field, key, off) in
        [("repetition_penalty", "penalty_repeat", 1.0), ("frequency_penalty", "penalty_freq", 0.0), ("presence_penalty", "penalty_present", 0.0)]
    {
        if let Some(p) = num(field).filter(|p| *p != off) {
            float(&mut keys, key, p);
            penalised = true;
        }
    }
    if penalised {
        // a penalty without a window counts over nothing
        let n = whole("penalty_last_n").filter(|n| *n > 0).unwrap_or(PENALTY_LAST_N_DEFAULT);
        keys.push_str(&format!(" penalty_last_n={n}"));
    }
    // a negative seed (llama.cpp's -1, "random") is none, which the engine draws
    if let Some(s) = whole("seed").filter(|s| *s >= 0) {
        keys.push_str(&format!(" seed={s}"));
    }
    // a one-shot call whose turn no later request extends: no checkpoint for it
    if sampling.get("strata_checkpoint") == Some(&J::Bool(false)) {
        keys.push_str(" ckpt=0");
    }
    // the engine matches a picture by its key; a malformed list is left out and it goes by the embeddings
    let hex = |k: &String| !k.is_empty() && k.bytes().all(|c| matches!(c, b'0'..=b'9' | b'a'..=b'f'));
    if !image_keys.is_empty() && image_keys.iter().all(hex) {
        keys.push_str(&format!(" img_keys={}", image_keys.join(",")));
    }
    keys
}

/// The keys a request sends with every leg of its pass.
pub fn request_keys(r: &GenRequest) -> String {
    let mut keys = sampling_keys(r.sampling, r.image_keys);
    if let Some(n) = r.keep {
        keys.push_str(&format!(" keep={n}"));
    }
    keys
}

/// GEN / GENI, or with a slot BGEN / BGENI, whole: `raw` sends the ids as bytes behind the line.
pub fn request_line(slot: Option<usize>, max_new: usize, keys: &str, embeddings: Option<&std::path::Path>, ids: &[u32], raw: bool) -> Vec<u8> {
    let mut out = Vec::with_capacity(ids.len() * if raw { 4 } else { 7 } + keys.len() + 256);
    if slot.is_some() {
        out.push(b'B');
    }
    out.extend_from_slice(if embeddings.is_some() { b"GENI" } else { b"GEN" });
    if let Some(b) = slot {
        write!(out, " {b}").expect("a Vec takes every write");
    }
    write!(out, " {max_new}{keys} ").expect("a Vec takes every write");
    if let Some(p) = embeddings {
        out.extend_from_slice(p.as_os_str().as_bytes());
        out.push(b' ');
    }
    if raw {
        writeln!(out, "raw={}", ids.len()).expect("a Vec takes every write");
        out.extend(ids.iter().flat_map(|t| t.to_le_bytes()));
        return out;
    }
    for (i, t) in ids.iter().enumerate() {
        if i > 0 {
            out.push(b',');
        }
        write!(out, "{t}").expect("a Vec takes every write");
    }
    out.push(b'\n');
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_engines_done_line() {
        let d = parse_done("DONE 4 20 40.0 30.5 stop 7 12 5\n").unwrap();
        let want = Figures {
            generated: 4,
            prompt_tokens: 20,
            prompt_ms: 40.0,
            decode_ms: 30.5,
            finish: "stop".into(),
            drafts_accepted: 7,
            drafts_offered: 12,
            reused: 5,
        };
        assert_eq!(d, want);
        for finish in ["stop", "length", "cancel"] {
            assert_eq!(parse_done(&format!("DONE 0 1 0 0 {finish} 0 0 0")).unwrap().finish, finish);
        }
        for (line, field) in [
            ("DONE x 20 40.0 30.0 stop 7 12 5", "generated"),
            ("DONE 4 -1 40.0 30.0 stop 7 12 5", "prompt_tokens"),
            ("DONE 4 20 nan 30.0 stop 7 12 5", "prompt_ms"),
            ("DONE 4 20 40.0 -3 stop 7 12 5", "decode_ms"),
            ("DONE 4 20 40.0 30.0 error 7 12 5", "finish"),
            ("DONE 4 20 40.0 30.0 stop 7.0 12 5", "drafts_accepted"),
            ("DONE 4 20 40.0 30.0 stop 7 inf 5", "drafts_offered"),
            ("DONE 4 20 40.0 30.0 stop 7 12 +5", "reused"),
        ] {
            assert!(parse_done(line).unwrap_err().contains(&format!("{field}=")), "{line}");
        }
        for line in ["DONE", "DONE 4 20 40.0 30.0 stop 7 12", "DONE 4 20 40.0 30.0 stop 7 12 5 6", "", "BDONE 1 2 stop 1 0 0 0"] {
            assert!(parse_done(line).unwrap_err().contains("not 8"), "{line}");
        }
    }

    #[test]
    fn the_engines_bdone_line() {
        let d = parse_bdone("BDONE 2 17 length 12.5 3 9 6").unwrap();
        assert_eq!((d.slot, d.produced, d.finish.as_str(), d.ms, d.drafts_accepted, d.drafts_offered, d.rounds), (2, 17, "length", 12.5, 3, 9, 6));
        for (line, what) in [
            ("BDONE 2 17 length 1.0", "not 7"),
            ("BDONE 2 17 length 1.0 0 0 1 x", "not 7"),
            ("BDONE x 17 length 1.0 0 0 1", "slot="),
            ("BDONE 2 -1 length 1.0 0 0 1", "produced="),
            ("BDONE 2 17 0 1.0 0 0 1", "finish="),
            ("BDONE 2 17 stop inf 0 0 1", "ms="),
            ("BDONE 2 17 stop 1.0 -1 0 1", "drafts_accepted="),
            ("BDONE 2 17 stop 1.0 0 0 x", "rounds="),
        ] {
            assert!(parse_bdone(line).unwrap_err().contains(what), "{line}");
        }
    }

    fn keys(items: &[(&str, J)]) -> Vec<String> {
        let m = J::Map(items.iter().map(|(k, v)| (k.to_string(), v.clone())).collect());
        sampling_keys(&m, &[]).split_whitespace().map(str::to_owned).collect()
    }

    #[test]
    fn the_sampling_keys() {
        let t = ("temperature", J::Float(0.7));
        for (k, want) in [(10, 10), (64, 64), (0, 64), (100, 64)] {
            assert_eq!(keys(&[t.clone(), ("top_k", J::Int(k))]), ["temperature=0.7".to_owned(), format!("top_k={want}")]);
        }
        for bad in [J::Int(-1), J::Bool(true), J::Float(2.5), J::from("20")] {
            assert_eq!(keys(&[t.clone(), ("top_k", bad)]), ["temperature=0.7"]);
        }
        assert_eq!(keys(&[("temperature", J::Int(0)), ("strata_checkpoint", J::Bool(false))]), ["ckpt=0"]);
        for v in [J::Bool(true), J::Int(0)] {
            assert!(keys(&[("strata_checkpoint", v)]).is_empty());
        }
        for s in [0, 7, SEED_MAX] {
            assert_eq!(keys(&[("seed", J::Int(s))]), [format!("seed={s}")]);
        }
        for bad in [J::Null, J::Int(-1), J::Bool(true), J::Bool(false), J::from("7")] {
            assert!(keys(&[("seed", bad)]).is_empty());
        }
        assert_eq!(keys(&[("presence_penalty", J::Float(1.5))]), ["penalty_present=1.5", "penalty_last_n=64"]);
        assert_eq!(keys(&[("repetition_penalty", J::Float(1.1)), ("penalty_last_n", J::Int(4096))]), ["penalty_repeat=1.1", "penalty_last_n=4096"]);
    }

    #[test]
    fn picture_keys_are_never_sent_malformed() {
        let k = |l: &[&str]| sampling_keys(&J::Map(vec![]), &l.iter().map(|s| s.to_string()).collect::<Vec<_>>());
        assert_eq!(k(&["fedcba9876543210", "0123456789abcdef"]), " img_keys=fedcba9876543210,0123456789abcdef");
        for bad in [&[][..], &["XYZ"], &["ab cd"], &["ab", ""]] {
            assert_eq!(k(bad), "");
        }
    }

    #[test]
    fn a_request_as_text_and_as_bytes() {
        let ids = [1, 256, 70000];
        assert_eq!(request_line(None, 40, " temperature=0.5", None, &ids, false), b"GEN 40 temperature=0.5 1,256,70000\n");
        assert_eq!(request_line(Some(3), 4, " keep=9", Some("/x/a.sve".as_ref()), &ids, false), b"BGENI 3 4 keep=9 /x/a.sve 1,256,70000\n");
        let mut want = b"GENI 40 temperature=0.5 /x/a.sve raw=3\n".to_vec();
        want.extend([1, 0, 0, 0, 0, 1, 0, 0, 0x70, 0x11, 1, 0]);
        assert_eq!(request_line(None, 40, " temperature=0.5", Some("/x/a.sve".as_ref()), &ids, true), want);
        assert_eq!(request_line(Some(0), 1, "", None, &[5], true), b"BGEN 0 1 raw=1\n\x05\0\0\0");
    }

    #[test]
    fn the_limits_are_the_engines() {
        let root = concat!(env!("CARGO_MANIFEST_DIR"), "/../");
        for (file, pattern, ours) in [
            ("tools/sfnx.cpp", r"r\.ids\.size\(\) \+ r\.max_new \+ (\d+) > a\.max_ctx", CTX_SLACK as i128),
            ("tools/sfnx_input.hpp", r"constexpr int MAX_SLOTS = (\d+);", PARALLEL_MAX as i128),
            ("src/engine.hpp", r"static constexpr int PEN_CAP = (\d+);", PENALTY_LAST_N_MAX),
            ("src/session.hpp", r"int pen_last_n = (\d+);", PENALTY_LAST_N_DEFAULT),
            ("src/kernels.hpp", r"constexpr int TOPK_N = (\d+);", TOP_K_MAX),
            ("src/session.hpp", r"std::optional<uint(\d+)_t> seed;", (SEED_MAX + 1).ilog2() as i128),
        ] {
            let text = std::fs::read_to_string(format!("{root}{file}")).unwrap();
            let found: Vec<i128> = regex::Regex::new(pattern).unwrap().captures_iter(&text).map(|c| c[1].parse().unwrap()).collect();
            assert_eq!(found, [ours], "{file}: {pattern}");
        }
    }
}
