//! What the server remembers for its monitor: each request's bounded input and output, the finished ones' figures, the
//! totals, the live rates and the engine's conversation cache as its log tells it.
use crate::value::J;
use regex::Regex;
use std::io::{Read, Seek, SeekFrom, Write};
use std::path::PathBuf;
use std::sync::LazyLock;
use std::time::{SystemTime, UNIX_EPOCH};

const HEAD: usize = 16384;
const TAIL: usize = 49152;
/// The most of the log's new lines read at once: the engine logs a line per arena step.
const READ_MAX: u64 = 32 << 20;

/// A journal line. A closed stdout is no reason to fail a request.
pub fn say(line: &str) {
    let mut out = std::io::stdout().lock();
    let _ = writeln!(out, "{line}").and_then(|()| out.flush());
}

/// time.time()
pub fn unix_now() -> f64 {
    SystemTime::now().duration_since(UNIX_EPOCH).map_or(0.0, |d| d.as_secs_f64())
}

/// Python's round(x, digits).
pub fn round(x: f64, digits: usize) -> f64 {
    format!("{x:.digits$}").parse().unwrap_or(x)
}

/// 12345678 as "12,345,678".
pub fn thousands(n: usize) -> String {
    let digits = n.to_string();
    let mut out = String::new();
    for (i, c) in digits.chars().enumerate() {
        if i > 0 && (digits.len() - i) % 3 == 0 {
            out.push(',');
        }
        out.push(c);
    }
    out
}

/// Text kept to its first 16384 and last 49152 characters.
#[derive(Clone)]
pub struct Bounded {
    head_max: usize,
    tail_max: usize,
    head: String,
    head_chars: usize,
    tail: String,
    tail_chars: usize,
    chars: usize,
}

impl Default for Bounded {
    fn default() -> Bounded {
        Bounded::sized(HEAD, TAIL)
    }
}

/// The byte where the character number `n` starts.
fn byte_of(s: &str, n: usize) -> usize {
    s.char_indices().nth(n).map_or(s.len(), |(i, _)| i)
}

impl Bounded {
    fn sized(head_max: usize, tail_max: usize) -> Bounded {
        Bounded { head_max, tail_max, head: String::new(), head_chars: 0, tail: String::new(), tail_chars: 0, chars: 0 }
    }

    pub fn push(&mut self, mut s: &str) {
        let mut n = s.chars().count();
        self.chars += n;
        let room = self.head_max - self.head_chars;
        if room > 0 {
            let (head, rest) = s.split_at(byte_of(s, room));
            self.head.push_str(head);
            self.head_chars += n.min(room);
            n -= n.min(room);
            s = rest;
        }
        self.tail.push_str(s);
        self.tail_chars += n;
        // cut in batches: once per tail's worth of text
        if self.tail_chars > 2 * self.tail_max {
            self.tail = self.kept().to_owned();
            self.tail_chars = self.tail_max;
        }
    }

    fn kept(&self) -> &str {
        &self.tail[byte_of(&self.tail, self.tail_chars.saturating_sub(self.tail_max))..]
    }

    /// The whole text when it fits; else its start, how much was left out, and its end.
    pub fn text(&self) -> String {
        if !self.truncated() {
            return format!("{}{}", self.head, self.tail);
        }
        let out = self.chars - self.head_max - self.tail_max;
        format!("{}\n\n[... {} of {} characters left out here ...]\n\n{}", self.head, thousands(out), thousands(self.chars), self.kept())
    }

    /// Every character pushed.
    pub fn chars(&self) -> usize {
        self.chars
    }

    pub fn truncated(&self) -> bool {
        self.chars > self.head_max + self.tail_max
    }
}

static TOTALS: LazyLock<Regex> =
    LazyLock::new(|| Regex::new(r"conversation cache: (parked|restored) (\d+) tokens.*?parked=(\d+) bytes=(\d+)").expect("a fixed pattern"));
static FIRST: LazyLock<Regex> =
    LazyLock::new(|| Regex::new(r"conversation cache: the first message \((\d+) tokens\) parked on its own").expect("a fixed pattern"));
static EVICTED: LazyLock<Regex> = LazyLock::new(|| Regex::new(r"conversation cache: evicted (\d+) tokens").expect("a fixed pattern"));

/// The engine's conversation cache, read on from its log.
///   conversation cache: parked N tokens in T ms, parked=P bytes=B       (restored: the same)
///   conversation cache: the first message (N tokens) parked on its own  (one more, no totals)
///   conversation cache: evicted N tokens                                (one fewer, no totals)
#[derive(Default)]
pub struct CacheLog {
    run: Option<(PathBuf, u64)>,
    at: u64,
    parked: i128,
    bytes: i128,
    evictions: i128,
    parks: i128,
    restores: i128,
    /// Which event, its tokens and its time.
    last: Option<(&'static str, i128, f64)>,
}

impl CacheLog {
    /// The state after the log's new lines, a J::Map.
    pub fn poll(&mut self, log: Option<(PathBuf, u64)>) -> J {
        if let Some((path, start)) = log {
            if self.run.as_ref() != Some(&(path.clone(), start)) {
                // another start of the engine: its cache starts empty
                *self = CacheLog { at: start, run: Some((path.clone(), start)), ..CacheLog::default() };
            }
            // a log that cannot be read right now: what is known stays
            if let Ok(text) = self.news(&path) {
                self.read(&text);
            }
        }
        self.state()
    }

    /// The whole new lines; the rest is read next time.
    fn news(&mut self, path: &std::path::Path) -> std::io::Result<String> {
        let mut f = std::fs::File::open(path)?;
        let size = f.metadata()?.len();
        if size < self.at {
            self.at = 0; // the log was emptied or replaced
        }
        self.at = self.at.max(size.saturating_sub(READ_MAX));
        f.seek(SeekFrom::Start(self.at))?;
        let mut data = vec![];
        f.take(size - self.at).read_to_end(&mut data)?;
        data.truncate(memchr::memrchr(b'\n', &data).map_or(0, |i| i + 1));
        self.at += data.len() as u64;
        Ok(String::from_utf8_lossy(&data).into_owned())
    }

    fn read(&mut self, text: &str) {
        let now = unix_now();
        for line in text.split(['\n', '\r']).filter(|l| l.contains("conversation cache:")) {
            let int = |s: &str| s.parse().unwrap_or(i128::MAX);
            if let Some(m) = TOTALS.captures(line) {
                (self.parked, self.bytes) = (int(&m[3]), int(&m[4]));
                let parked = &m[1] == "parked";
                *(if parked { &mut self.parks } else { &mut self.restores }) += 1;
                self.last = Some((if parked { "parked" } else { "restored" }, int(&m[2]), now));
            } else if let Some(m) = FIRST.captures(line) {
                self.parked = self.parked.saturating_add(1);
                self.parks += 1;
                self.last = Some(("parked", int(&m[1]), now));
            } else if EVICTED.is_match(line) {
                self.parked = (self.parked - 1).max(0);
                self.evictions += 1;
            }
        }
    }

    fn state(&self) -> J {
        J::obj([
            ("parked", J::Int(self.parked)),
            ("bytes", J::Int(self.bytes)),
            ("evictions", J::Int(self.evictions)),
            ("parks", J::Int(self.parks)),
            ("restores", J::Int(self.restores)),
            ("last_event", self.last.map(|l| l.0).into()),
            ("last_tokens", self.last.map_or(J::Null, |l| J::Int(l.1))),
            ("last_at", self.last.map(|l| l.2).into()),
        ])
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn short_text_is_whole() {
        let mut t = Bounded::sized(5, 4);
        t.push("hello");
        t.push(" you");
        assert_eq!((t.text().as_str(), t.chars(), t.truncated()), ("hello you", 9, false));
    }

    #[test]
    fn long_text_keeps_start_and_end_and_says_how_much_went() {
        let mut t = Bounded::sized(3, 4);
        for c in 'a'..='z' {
            t.push(&c.to_string());
        }
        assert!(t.truncated());
        assert_eq!(t.chars(), 26);
        assert_eq!(t.text(), "abc\n\n[... 19 of 26 characters left out here ...]\n\nwxyz");
    }

    #[test]
    fn one_big_push_equals_many_small_ones() {
        let text: String = (0..10000).map(|i| ['a', 'é', '日', '😀', 'z'][i % 5]).collect();
        let (mut whole, mut parts) = (Bounded::sized(100, 300), Bounded::sized(100, 300));
        whole.push(&text);
        let chars: Vec<char> = text.chars().collect();
        for piece in chars.chunks(7) {
            parts.push(&piece.iter().collect::<String>());
        }
        assert_eq!(whole.text(), parts.text());
        assert!(whole.text().starts_with(&text[..byte_of(&text, 100)]));
        assert!(whole.text().ends_with(&text[byte_of(&text, 9700)..]));
        assert!(whole.text().contains("[... 9,600 of 10,000 characters"));
    }

    #[test]
    fn exactly_full_is_not_truncated() {
        let mut t = Bounded::sized(3, 4);
        t.push("xxxxxxx");
        assert_eq!((t.text().as_str(), t.truncated()), ("xxxxxxx", false));
        let mut d = Bounded::default();
        d.push(&"y".repeat(16384 + 49152));
        assert!(!d.truncated());
        d.push("y");
        assert!(d.truncated());
    }

    const LOG: [&str; 7] = [
        "conversation cache: parked 11305 tokens in 140 ms, parked=40 bytes=55713546240",
        "fnx: arena: K/V pool 3913 -> 3977 pages (own 1021, at most 19089); slots lent 2928 / 2928 / 3416 (up to 2.93 GiB of a card's experts in RAM), in 0.6 ms",
        "conversation cache: restored 83269 tokens in 237 ms, parked=39 bytes=56315904000",
        "conversation cache: the first message (9352 tokens) parked on its own in 141 ms",
        "sfnx: slot 3 (lane 2) admitted: prompt 80366 = 78361 reused + 2005 read in 1870 ms; 3 slots decoding",
        "conversation cache: evicted 246169 tokens",
        "conversation cache: evicted 8822 tokens",
    ];

    #[test]
    fn the_engines_log() {
        let path = std::env::temp_dir().join(format!("sfnx-cachelog-{}", std::process::id()));
        std::fs::write(&path, "").unwrap();
        let add = |text: &str| std::fs::OpenOptions::new().append(true).open(&path).unwrap().write_all(text.as_bytes()).unwrap();
        let mut c = CacheLog::default();
        let mut poll = |start| {
            let s = c.poll(Some((path.clone(), start)));
            move |k: &str| s.get(k).cloned().unwrap()
        };
        add(&(LOG[..3].join("\n") + "\n"));
        let s = poll(0);
        assert_eq!([s("parked"), s("bytes"), s("parks"), s("restores")], [39, 56315904000i64, 1, 1].map(J::from));
        add(&(LOG[3..5].join("\n") + "\n"));
        let s = poll(0);
        assert_eq!([s("parked"), s("parks"), s("last_event"), s("last_tokens")], [40.into(), 2.into(), "parked".into(), 9352.into()]);
        add(&(LOG[5..].join("\n") + "\n"));
        let s = poll(0);
        assert_eq!([s("parked"), s("evictions")], [38, 2].map(J::from));
        add(LOG[0]); // half a line waits for its end
        assert_eq!(poll(0)("parked"), J::from(38));
        add("\n");
        assert_eq!(poll(0)("parked"), J::from(40));
        let size = std::fs::metadata(&path).unwrap().len();
        assert_eq!(poll(size)("parked"), J::from(0)); // the engine started again
        std::fs::write(&path, format!("{}\n", LOG[2])).unwrap(); // emptied and written again
        assert_eq!(poll(size)("parked"), J::from(39));
        std::fs::remove_file(&path).unwrap();
        assert_eq!(poll(size)("parked"), J::from(39)); // gone: what is known stays
        assert_eq!(CacheLog::default().poll(None).get("last_at"), Some(&J::Null));
    }

    #[test]
    fn rounds_and_groups_as_python() {
        assert_eq!([round(2.675, 2), round(0.5, 0), round(1.25, 1), round(12.345678, 2)], [2.67, 0.0, 1.2, 12.35]);
        assert_eq!([thousands(0), thousands(999), thousands(1000), thousands(1234567)], ["0", "999", "1,000", "1,234,567"]);
    }
}
