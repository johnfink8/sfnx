//! The pack's tokenizer (front/vendor/strata_tokenizer.py): byte-level BPE behind hand-written pre-tokenizers, and the
//! kept prompts whose ids the next turn of a conversation starts with.
use aho_corasick::{AhoCorasick, MatchKind};
use rustc_hash::FxHashMap;
use std::cmp::Reverse;
use std::collections::BinaryHeap;
use std::path::Path;
use std::sync::{Arc, Mutex};
use unicode_properties::{GeneralCategory as G, UnicodeGeneralCategory};

const L: u8 = 1; // a letter
const N: u8 = 2; // a number
const M: u8 = 4; // a mark
const S: u8 = 8; // white space
const UP: u8 = 16; // Lu, Lt
const LOW: u8 = 32; // Ll
const BOTH: u8 = 64; // Lm, Lo, M: in tekken's upper and lower classes alike

fn class_of(c: char) -> u8 {
    let mut f = match c.general_category() {
        G::UppercaseLetter | G::TitlecaseLetter => L | UP,
        G::LowercaseLetter => L | LOW,
        G::ModifierLetter | G::OtherLetter => L | BOTH,
        G::NonspacingMark | G::SpacingMark | G::EnclosingMark => M | BOTH,
        G::DecimalNumber | G::LetterNumber | G::OtherNumber => N,
        _ => 0,
    };
    if c.is_whitespace() {
        f |= S;
    }
    f
}

#[derive(Clone, Copy, PartialEq)]
enum Pre {
    Qwen,
    Tekken,
}

pub struct Tokenizer {
    pre: Pre,
    ignore_merges: bool,
    classes: Vec<u8>,
    ids: FxHashMap<Vec<u8>, u32>,         // a token's bytes -> its id
    merges: FxHashMap<(u32, u32), (u32, u32)>, // a pair -> (rank, the merged token)
    byte_ids: [u32; 256],
    special: AhoCorasick,
    special_ids: Vec<u32>,
    max_special: usize,
    pub controls: Vec<String>,
    pub n_vocab: usize,
    text: Vec<u8>, // every token's bytes, one after another
    ends: Vec<usize>,
}

/// GPT-2's byte alphabet.
fn byte_chars() -> [char; 256] {
    let mut out = ['\0'; 256];
    let mut n = 0;
    for b in 0..256u32 {
        let own = (0x21..0x7F).contains(&b) || (0xA1..0xAD).contains(&b) || (0xAE..0x100).contains(&b);
        out[b as usize] = char::from_u32(if own { b } else { n += 1; 255 + n }).unwrap();
    }
    out
}

impl Tokenizer {
    pub fn load(dir: &Path) -> Result<Tokenizer, String> {
        let read = |f: &str| std::fs::read_to_string(dir.join(f)).map_err(|e| format!("{}: {e}", dir.join(f).display()));
        let json = |f: &str| -> Result<serde_json::Value, String> { serde_json::from_str(&read(f)?).map_err(|e| format!("{f}: {e}")) };
        let summary = json("tokenizer.json")?;
        let (pre, ignore_merges) = match summary["pre"].as_str() {
            Some("qwen35") => (Pre::Qwen, false),
            Some("qwen4") => (Pre::Qwen, true),
            Some("tekken-num3") => (Pre::Tekken, true),
            p => return Err(format!("pre-tokenizer {p:?} is not implemented here")),
        };
        let vocab: FxHashMap<String, u32> = serde_json::from_str(&read("vocab.json")?).map_err(|e| format!("vocab.json: {e}"))?;
        let types: Vec<u8> = serde_json::from_str(&read("token_type.json")?).map_err(|e| format!("token_type.json: {e}"))?;
        let n_vocab = vocab.len();
        let mut tokens = vec![None; n_vocab];
        for (t, i) in &vocab {
            *tokens.get_mut(*i as usize).ok_or("vocab.json: an id past the vocabulary's size")? = Some(t.as_str());
        }
        let tokens: Vec<&str> = tokens.into_iter().collect::<Option<_>>().ok_or("vocab.json: two tokens share an id")?;
        if types.len() != n_vocab {
            return Err(format!("token_type.json has {} types for {n_vocab} tokens", types.len()));
        }
        let chars = byte_chars();
        let to_byte: FxHashMap<char, u8> = chars.iter().enumerate().map(|(b, c)| (*c, b as u8)).collect();
        let mut ids = FxHashMap::default();
        let (mut text, mut ends) = (vec![], Vec::with_capacity(n_vocab));
        for (i, t) in tokens.iter().enumerate() {
            let b = t.chars().map(|c| to_byte.get(&c).copied()).collect::<Option<Vec<u8>>>();
            let b = b.ok_or_else(|| format!("token {i} contains a character outside the byte alphabet: {t:?}"))?;
            text.extend_from_slice(&b);
            ends.push(text.len());
            ids.insert(b, i as u32);
        }
        let mut byte_ids = [0; 256];
        for b in 0..=255u8 {
            byte_ids[b as usize] = *ids.get(&vec![b]).ok_or_else(|| format!("the vocabulary has no token for byte {b}"))?;
        }
        let mut merges = FxHashMap::default();
        for (rank, line) in read("merges.txt")?.split('\n').enumerate() {
            let p: Vec<&str> = line.split(' ').collect();
            let id = |t: &str| vocab.get(t).copied().ok_or_else(|| format!("merge {rank} names a token outside the vocabulary: {line:?}"));
            let [a, b] = p[..] else { return Err(format!("merge {rank} is not a pair: {line:?}")) };
            merges.insert((id(a)?, id(b)?), (rank as u32, id(&format!("{a}{b}"))?));
        }
        let special: Vec<usize> = (0..n_vocab).filter(|i| matches!(types[*i], 3 | 4)).collect();
        Ok(Tokenizer {
            pre,
            ignore_merges,
            classes: (0..0x110000).map(|c| char::from_u32(c).map_or(0, class_of)).collect(),
            ids,
            merges,
            byte_ids,
            special: AhoCorasick::builder().match_kind(MatchKind::LeftmostLongest).build(special.iter().map(|i| tokens[*i])).map_err(|e| e.to_string())?,
            max_special: special.iter().map(|i| tokens[*i].len()).max().unwrap_or(1),
            special_ids: special.iter().map(|i| *i as u32).collect(),
            controls: (0..n_vocab).filter(|i| types[*i] == 3).map(|i| tokens[i].to_owned()).collect(),
            n_vocab,
            text,
            ends,
        })
    }

    /// One token's bytes (a character can be split across tokens); None for an id outside the vocabulary.
    pub fn bytes(&self, id: u32) -> Option<&[u8]> {
        let i = id as usize;
        let end = *self.ends.get(i)?;
        Some(&self.text[if i == 0 { 0 } else { self.ends[i - 1] }..end])
    }

    /// The ids' text, U+FFFD where the bytes are no character; an id outside the vocabulary is an error.
    pub fn decode(&self, ids: &[u32]) -> Result<String, String> {
        let mut out = vec![];
        for id in ids {
            out.extend_from_slice(self.bytes(*id).ok_or_else(|| format!("token id {id} is outside the vocabulary ({})", self.n_vocab))?);
        }
        Ok(String::from_utf8_lossy(&out).into_owned())
    }

    /// The id of the token with this text, special tokens included.
    pub fn id(&self, token: &str) -> Option<u32> {
        self.ids.get(token.as_bytes()).copied()
    }

    pub fn class(&self, c: u32) -> u8 {
        self.classes[c as usize]
    }

    /// The character at byte `i` with its class and the byte after it; None at the end.
    #[inline]
    fn at(&self, s: &str, i: usize) -> Option<(char, u8, usize)> {
        let b = *s.as_bytes().get(i)?;
        if b < 0x80 {
            return Some((b as char, self.classes[b as usize], i + 1));
        }
        let c = s[i..].chars().next()?;
        Some((c, self.classes[c as usize], i + c.len_utf8()))
    }

    #[inline]
    fn run(&self, s: &str, mut i: usize, f: impl Fn(char, u8) -> bool) -> usize {
        while let Some((c, k, next)) = self.at(s, i) {
            if !f(c, k) {
                break;
            }
            i = next;
        }
        i
    }

    /// `\s*[\r\n]+|\s+(?!\S)|\s+` at a white-space character.
    fn space(&self, s: &str, i: usize) -> usize {
        let (mut end, mut last, mut line) = (i, i, None);
        while let Some((c, k, next)) = self.at(s, end) {
            if k & S == 0 {
                break;
            }
            last = end;
            end = next;
            if c == '\r' || c == '\n' {
                line = Some(next);
            }
        }
        line.unwrap_or(if end == s.len() || last == i { end } else { last })
    }

    /// ` ?[^\s\p{L}...\p{N}]+[\r\n...]*`: `word` is what the run may not hold, `tail` what may follow it.
    fn punct(&self, s: &str, i: usize, word: u8, tail: &[u8]) -> Option<usize> {
        let from = if s.as_bytes()[i] == b' ' { i + 1 } else { i };
        let mut end = self.run(s, from, |_, k| k & word == 0);
        if end == from {
            return None;
        }
        while s.as_bytes().get(end).is_some_and(|b| tail.contains(b)) {
            end += 1;
        }
        Some(end)
    }

    fn qwen(&self, s: &str, i: usize) -> usize {
        let (c, k, next) = self.at(s, i).unwrap();
        if c == '\'' {
            let b = &s.as_bytes()[i + 1..];
            let low = |n: usize| b.get(n).map(u8::to_ascii_lowercase);
            match (low(0), low(1)) {
                (Some(b's' | b't' | b'm' | b'd'), _) => return i + 2,
                (Some(b'r' | b'v'), Some(b'e')) | (Some(b'l'), Some(b'l')) => return i + 3,
                _ => {}
            }
        }
        let letters = |_: char, k: u8| k & (L | M) != 0;
        if k & (L | N) == 0 && c != '\r' && c != '\n' {
            let end = self.run(s, next, letters);
            if end > next {
                return end;
            }
        }
        if k & (L | M) != 0 {
            return self.run(s, i, letters);
        }
        if k & N != 0 {
            return next;
        }
        self.punct(s, i, S | L | M | N, b"\r\n").unwrap_or_else(|| self.space(s, i))
    }

    fn tekken(&self, s: &str, i: usize) -> usize {
        let (c, k, next) = self.at(s, i).unwrap();
        let lead = k & (L | N) == 0 && c != '\r' && c != '\n';
        // [upper]*[lower]+: when no lower-case letter follows the upper run, it gives back to its last letter of both
        let first = |from: usize| {
            let (mut up, mut both) = (from, None);
            while let Some((_, k, next)) = self.at(s, up) {
                if k & (UP | BOTH) == 0 {
                    break;
                }
                up = next;
                if k & BOTH != 0 {
                    both = Some(next);
                }
            }
            let end = self.run(s, up, |_, k| k & (LOW | BOTH) != 0);
            if end > up { Some(end) } else { both }
        };
        if let Some(end) = lead.then(|| first(next)).flatten().or_else(|| first(i)) {
            return end;
        }
        // [upper]+[lower]*, where first() found no lower-case letter: the upper run alone
        let upper = |from: usize| Some(self.run(s, from, |_, k| k & (UP | BOTH) != 0)).filter(|end| *end > from);
        if let Some(end) = lead.then(|| upper(next)).flatten().or_else(|| upper(i)) {
            return end;
        }
        if k & N != 0 {
            let mut ends = vec![];
            let mut at = i;
            while let Some((_, k, next)) = self.at(s, at) {
                if k & N == 0 {
                    break;
                }
                ends.push(next);
                at = next;
            }
            return ends[(ends.len() - 1) % 3];
        }
        self.punct(s, i, S | L | N, b"\r\n/").unwrap_or_else(|| self.space(s, i))
    }

    fn plain(&self, s: &str, out: &mut Vec<u32>) {
        let mut i = 0;
        while i < s.len() {
            let end = match self.pre {
                Pre::Qwen => self.qwen(s, i),
                Pre::Tekken => self.tekken(s, i),
            };
            self.piece(&s.as_bytes()[i..end], out);
            i = end;
        }
    }

    fn piece(&self, p: &[u8], out: &mut Vec<u32>) {
        if p.len() == 1 {
            return out.push(self.byte_ids[p[0] as usize]);
        }
        if self.ignore_merges {
            if let Some(id) = self.ids.get(p) {
                return out.push(*id);
            }
        }
        if p.len() > 64 {
            return self.merge_long(p, out);
        }
        let mut parts: Vec<u32> = p.iter().map(|b| self.byte_ids[*b as usize]).collect();
        loop {
            let mut best: Option<(u32, usize, u32)> = None;
            for i in 0..parts.len() - 1 {
                if let Some((rank, id)) = self.merges.get(&(parts[i], parts[i + 1])) {
                    if best.is_none_or(|b| *rank < b.0) {
                        best = Some((*rank, i, *id));
                    }
                }
            }
            let Some((_, i, id)) = best else { break };
            parts[i] = id;
            parts.remove(i + 1);
            if parts.len() == 1 {
                break;
            }
        }
        out.extend(parts);
    }

    /// The same merges in the same order (lowest rank, then leftmost), from a heap.
    fn merge_long(&self, p: &[u8], out: &mut Vec<u32>) {
        const GONE: u32 = u32::MAX;
        let mut parts: Vec<u32> = p.iter().map(|b| self.byte_ids[*b as usize]).collect();
        let n = parts.len();
        let mut next: Vec<usize> = (1..=n).collect();
        let mut prev: Vec<usize> = (0..n).map(|i| i.wrapping_sub(1)).collect();
        let mut heap = BinaryHeap::new();
        let push = |heap: &mut BinaryHeap<_>, i: usize, a: u32, b: u32| {
            if let Some((rank, id)) = self.merges.get(&(a, b)) {
                heap.push(Reverse((*rank, i, a, b, *id)));
            }
        };
        for i in 0..n - 1 {
            push(&mut heap, i, parts[i], parts[i + 1]);
        }
        while let Some(Reverse((_, i, a, b, id))) = heap.pop() {
            let j = next[i];
            if parts[i] != a || j >= n || parts[j] != b {
                continue;
            }
            parts[i] = id;
            parts[j] = GONE;
            next[i] = next[j];
            if next[i] < n {
                prev[next[i]] = i;
                push(&mut heap, i, id, parts[next[i]]);
            }
            if prev[i] < n {
                push(&mut heap, prev[i], parts[prev[i]], id);
            }
        }
        out.extend(parts.into_iter().filter(|t| *t != GONE));
    }

    /// encode_marked(text, parse_special=True, plain): the ids, and (end, ids so far) after every special token.
    pub fn encode(&self, text: &str, plain: &[(usize, usize)], ids: &mut Vec<u32>, marks: &mut Vec<(usize, usize)>) {
        let (base, mut pos, mut k) = (ids.len(), 0, 0);
        for m in self.special.find_iter(text) {
            while k < plain.len() && plain[k].1 <= m.start() {
                k += 1;
            }
            if k < plain.len() && plain[k].0 <= m.start() {
                continue;
            }
            self.plain(&text[pos..m.start()], ids);
            ids.push(self.special_ids[m.pattern().as_usize()]);
            pos = m.end();
            marks.push((pos, ids.len() - base));
        }
        self.plain(&text[pos..], ids);
    }
}

struct Entry {
    text: String,
    plain: Vec<(usize, usize)>,
    ids: Vec<u32>,
    marks: Vec<(usize, usize)>,
}

/// The ids of a few recent prompts (PromptEncoder): one that starts like a kept prompt is encoded from the last special
/// token both share.
#[derive(Default)]
pub struct Kept(Mutex<Vec<Arc<Entry>>>);

const KEEP: usize = 4;

fn common_prefix(a: &[u8], b: &[u8]) -> usize {
    let n = a.len().min(b.len());
    let mut i = 0;
    while i + 4096 <= n && a[i..i + 4096] == b[i..i + 4096] {
        i += 4096;
    }
    i + a[i..n].iter().zip(&b[i..n]).take_while(|(x, y)| x == y).count()
}

/// The first position below `limit` where the two texts' plain spans differ, or `limit`.
fn plain_agree(a: &[(usize, usize)], b: &[(usize, usize)], limit: usize) -> usize {
    let clip = |s: &[(usize, usize)]| s.iter().filter(|x| x.0 < limit).map(|x| (x.0, x.1.min(limit))).collect::<Vec<_>>();
    let (a, b) = (clip(a), clip(b));
    for (x, y) in a.iter().zip(&b) {
        if x != y {
            return if x.0 != y.0 { x.0.min(y.0) } else { x.1.min(y.1) };
        }
    }
    let longer = if a.len() > b.len() { &a } else { &b };
    longer.get(a.len().min(b.len())).map_or(limit, |x| x.0)
}

impl Kept {
    /// The prompt with these ids was refused: it is not kept.
    pub fn forget(&self, ids: &[u32]) {
        self.0.lock().unwrap().retain(|e| e.ids != ids);
    }

    pub fn clear(&self) {
        self.0.lock().unwrap().clear();
    }

    pub fn encode(&self, tok: &Tokenizer, text: String, plain: Vec<(usize, usize)>, store: bool) -> Vec<u32> {
        let entries = self.0.lock().unwrap().clone();
        let mut src: Option<(&Arc<Entry>, usize)> = None; // the kept prompt, and how many of its marks are shared
        for e in &entries {
            let same = plain_agree(&e.plain, &plain, common_prefix(e.text.as_bytes(), text.as_bytes()));
            let k = e.marks.partition_point(|m| m.0 + tok.max_special - 1 <= same);
            if k > 0 && src.is_none_or(|(s, n)| e.marks[k - 1].0 > s.marks[n - 1].0) {
                src = Some((e, k));
            }
        }
        let (mut ids, mut marks, mut cut) = (Vec::new(), Vec::new(), 0);
        if let Some((e, k)) = src {
            let n;
            (cut, n) = e.marks[k - 1];
            ids.reserve(e.ids.len() + 1024);
            ids.extend_from_slice(&e.ids[..n]);
            marks.extend_from_slice(&e.marks[..k]);
        }
        let rest: Vec<_> = plain.iter().filter(|x| x.1 > cut).map(|x| (x.0.saturating_sub(cut), x.1 - cut)).collect();
        let (n, had) = (ids.len(), marks.len());
        tok.encode(&text[cut..], &rest, &mut ids, &mut marks);
        for m in &mut marks[had..] {
            *m = (m.0 + cut, m.1 + n);
        }
        if store {
            let old = src.filter(|(e, _)| 2 * cut > e.text.len()).map(|(e, _)| e.clone());
            let new = Arc::new(Entry { text, plain, ids: ids.clone(), marks });
            let mut held = self.0.lock().unwrap();
            held.retain(|e| old.as_ref().is_none_or(|o| !Arc::ptr_eq(e, o)));
            held.insert(0, new);
            held.truncate(KEEP);
        }
        ids
    }
}
