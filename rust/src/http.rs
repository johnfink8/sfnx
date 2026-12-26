//! HTTP/1.x as the server speaks it: one request a connection, bodies bounded, the client's hang-up noticed.
//! What is accepted and refused, and in which words, is Python's http.server.
use crate::config::py_quote;
use crate::contract::Cancel;
use crate::error::{Error, Result};
use crate::json;
use crate::monitor::{say, unix_now};
use crate::value::{J, py_space};
use std::ffi::{CStr, CString};
use std::io::{self, Read, Write};
use std::net::{Shutdown, TcpListener, TcpStream};
use std::os::fd::{AsRawFd, FromRawFd};
use std::sync::{Arc, Condvar, Mutex, PoisonError};
use std::time::{Duration, Instant};

const LINE_MAX: usize = 65536;
/// Lines of headers, the blank one included.
const HEADERS_MAX: usize = 100;
/// The longest an unread body is read and dropped.
const DRAIN: Duration = Duration::from_secs(5);
const WATCH: Duration = Duration::from_millis(500);

#[derive(Default)]
pub struct Request {
    pub method: String,
    /// As sent, the query included.
    pub target: String,
    /// In order; names as sent, values with each byte one character (Latin-1).
    pub headers: Vec<(String, String)>,
}

impl Request {
    /// The first of that name.
    pub fn header(&self, name: &str) -> Option<&str> {
        self.headers.iter().find(|(k, _)| k.eq_ignore_ascii_case(name)).map(|(_, v)| v.as_str())
    }

    /// Without the query and closing slashes.
    pub fn path(&self) -> &str {
        self.target.split('?').next().unwrap_or("").trim_end_matches('/')
    }

    /// The first value of that name that is not empty, decoded.
    pub fn query(&self, key: &str) -> Option<String> {
        let query = self.target.split('#').next()?.split_once('?')?.1;
        query.split('&').filter_map(|p| p.split_once('=')).filter(|(_, v)| !v.is_empty()).find(|(k, _)| unescape(k) == key).map(|(_, v)| unescape(v))
    }

    fn chunked(&self) -> bool {
        // by RFC 9112 it wins over a Content-Length
        let te = self.header("Transfer-Encoding").unwrap_or("");
        te.rsplit(',').next().unwrap_or("").trim_matches(py_space).eq_ignore_ascii_case("chunked")
    }
}

/// urllib.parse.unquote_plus
fn unescape(s: &str) -> String {
    let b = s.as_bytes();
    let mut out = vec![];
    let mut i = 0;
    while i < b.len() {
        let hex = |at: usize| b.get(at).and_then(|c| (*c as char).to_digit(16));
        match (b[i], hex(i + 1), hex(i + 2)) {
            (b'%', Some(h), Some(l)) => {
                out.push((h * 16 + l) as u8);
                i += 2;
            }
            (b'+', ..) => out.push(b' '),
            (c, ..) => out.push(c),
        }
        i += 1;
    }
    String::from_utf8_lossy(&out).into_owned()
}

/// Python's int(text, base) for base 10 and 16, held at the ends of 128 bits.
pub fn py_int(text: &str, base: u32) -> Option<i128> {
    let t = text.trim_matches(py_space);
    let (negative, t) = match t.strip_prefix('-') {
        Some(rest) => (true, rest),
        None => (false, t.strip_prefix('+').unwrap_or(t)),
    };
    let t = match t.strip_prefix("0x").or_else(|| t.strip_prefix("0X")).filter(|_| base == 16) {
        Some(rest) => rest.strip_prefix('_').unwrap_or(rest),
        None => t,
    };
    // Python refuses to read more decimal digits than this
    if t.is_empty() || t.starts_with('_') || t.ends_with('_') || t.contains("__") || (base == 10 && t.len() - t.matches('_').count() > 4300) {
        return None;
    }
    let n = t.chars().filter(|c| *c != '_').try_fold(0i128, |n, c| Some(n.saturating_mul(base.into()).saturating_add(c.to_digit(base)?.into())))?;
    Some(if negative { -n } else { n })
}

/// The most a request body may hold: 256 MiB, or STRATA_MAX_BODY_MIB.
fn body_limit() -> usize {
    limit_of(std::env::var("STRATA_MAX_BODY_MIB").ok().as_deref())
}

fn limit_of(mib: Option<&str>) -> usize {
    let mib = mib.and_then(|v| py_int(v, 10)).filter(|n| *n > 0).unwrap_or(256);
    usize::try_from(mib).ok().and_then(|n| n.checked_mul(1 << 20)).unwrap_or(usize::MAX)
}

/// How long a client may neither send what it announced nor take what is sent before its connection ends.
const QUIET: Duration = Duration::from_secs(300);

/// The connection's bytes, read ahead.
struct Input {
    stream: Arc<TcpStream>,
    buf: Vec<u8>,
    at: usize,
    deadline: Option<Instant>,
    /// When the first byte came.
    first: Option<Instant>,
}

impl Input {
    /// More bytes in the buffer; false at the end of the stream.
    fn fill(&mut self) -> io::Result<bool> {
        if self.at < self.buf.len() {
            return Ok(true);
        }
        if let Some(d) = self.deadline {
            let left = d.saturating_duration_since(Instant::now());
            if left.is_zero() {
                return Err(io::ErrorKind::TimedOut.into());
            }
            self.stream.set_read_timeout(Some(left))?;
        }
        self.at = 0;
        self.buf.resize(LINE_MAX, 0);
        let n = loop {
            match (&*self.stream).read(&mut self.buf) {
                Err(e) if e.kind() == io::ErrorKind::Interrupted => {}
                r => break r,
            }
        };
        self.buf.truncate(*n.as_ref().unwrap_or(&0));
        if !self.buf.is_empty() {
            self.first.get_or_insert_with(Instant::now);
        }
        Ok(n? > 0)
    }

    /// Up to and with the next newline, at most `max` bytes; shorter at the end of the stream.
    fn line(&mut self, max: usize) -> io::Result<Vec<u8>> {
        let mut out = vec![];
        while out.len() < max && self.fill()? {
            let new = &self.buf[self.at..self.buf.len().min(self.at + max - out.len())];
            let end = memchr::memchr(b'\n', new).map(|i| i + 1);
            let n = end.unwrap_or(new.len());
            out.extend_from_slice(&new[..n]);
            self.at += n;
            if end.is_some() {
                break;
            }
        }
        Ok(out)
    }

    /// Reads `n` bytes into `out`, or drops them; how many came before the stream ended.
    fn take(&mut self, n: usize, mut out: Option<&mut Vec<u8>>) -> io::Result<usize> {
        let mut got = 0;
        while got < n && self.fill()? {
            let new = &self.buf[self.at..self.buf.len().min(self.at.saturating_add(n - got))];
            if let Some(out) = &mut out {
                out.extend_from_slice(new);
            }
            got += new.len();
            self.at += new.len();
        }
        Ok(got)
    }

    /// A chunked body of at most `limit` bytes, checked before each chunk is read; not kept: read and dropped.
    fn chunks(&mut self, limit: usize, keep: bool) -> Result<Vec<u8>> {
        let bad = |m: &str| Err(Error::Body(400, m.into()));
        let (mut out, mut total) = (vec![], 0usize);
        loop {
            let line = self.line(1025).map_err(gone)?;
            if !line.ends_with(b"\n") {
                return bad("malformed chunked request body");
            }
            let size = line.split(|c| *c == b';').next().unwrap_or(b"");
            let Some(size) = size.is_ascii().then(|| py_int(&latin1(size), 16)).flatten().filter(|n| *n >= 0) else {
                return bad("malformed chunk size in the request body");
            };
            if size == 0 {
                for _ in 0..64 {
                    let trailer = self.line(8193).map_err(gone)?;
                    if trailer == b"\r\n" {
                        return Ok(out);
                    }
                    if !trailer.ends_with(b"\r\n") {
                        return bad("malformed or incomplete chunked request trailers");
                    }
                }
                return bad("too many chunked request trailers");
            }
            let size = usize::try_from(size).unwrap_or(usize::MAX);
            total = total.saturating_add(size);
            if total > limit {
                return Err(Error::Body(413, format!("the request body is larger than {} MiB", limit >> 20)));
            }
            if self.take(size, keep.then_some(&mut out)).map_err(gone)? < size {
                return bad("the chunked request body ended early");
            }
            let mut end = vec![];
            self.take(2, Some(&mut end)).map_err(gone)?;
            if end != b"\r\n" {
                return bad("malformed chunked request body");
            }
        }
    }
}

/// A read that fails leaves no client to answer.
fn gone(_: io::Error) -> Error {
    Error::ClientGone
}

fn latin1(b: &[u8]) -> String {
    b.iter().map(|c| *c as char).collect()
}

fn latin1_bytes(s: &str) -> Vec<u8> {
    s.chars().map(|c| u8::try_from(c).unwrap_or(b'?')).collect()
}

fn reason(status: u16) -> &'static str {
    match status {
        200 => "OK",
        400 => "Bad Request",
        401 => "Unauthorized",
        403 => "Forbidden",
        404 => "Not Found",
        413 => "Content Too Large",
        414 => "URI Too Long",
        415 => "Unsupported Media Type",
        431 => "Request Header Fields Too Large",
        500 => "Internal Server Error",
        501 => "Not Implemented",
        502 => "Bad Gateway",
        503 => "Service Unavailable",
        505 => "HTTP Version Not Supported",
        _ => "",
    }
}

/// "Sun, 06 Nov 1994 08:49:37 GMT"
fn http_date(unix: i64) -> String {
    let (days, s) = (unix.div_euclid(86400), unix.rem_euclid(86400));
    // the civil calendar in eras of 400 years that start on the 1st of March
    let z = days + 719468;
    let (era, doe) = (z.div_euclid(146097), z.rem_euclid(146097));
    let yoe = (doe - doe / 1460 + doe / 36524 - doe / 146096) / 365;
    let doy = doe - (365 * yoe + yoe / 4 - yoe / 100);
    let mp = (5 * doy + 2) / 153;
    let (day, month) = (doy - (153 * mp + 2) / 5 + 1, if mp < 10 { mp + 3 } else { mp - 9 });
    let year = yoe + era * 400 + i64::from(month <= 2);
    let name = |all: &'static str, i: i64| &all[i as usize * 3..i as usize * 3 + 3];
    let (week, months) = (name("SunMonTueWedThuFriSat", (days + 4).rem_euclid(7)), name("JanFebMarAprMayJunJulAugSepOctNovDec", month - 1));
    format!("{week}, {day:02} {months} {year:04} {:02}:{:02}:{:02} GMT", s / 3600, s / 60 % 60, s % 60)
}

/// What the header lines say, as Python's email parser reads them: a line that is no header ends them.
fn parse_headers(text: &str) -> Vec<(String, String)> {
    let mut out: Vec<(String, String)> = vec![];
    let mut open = false; // a continuation line belongs to the last header
    let mut rest = text;
    while !rest.is_empty() {
        let end = rest.find(['\r', '\n']).map_or(rest.len(), |i| i + if rest[i..].starts_with("\r\n") { 2 } else { 1 });
        let line = &rest[..end];
        rest = &rest[end..];
        if line.starts_with([' ', '\t']) {
            if let Some(last) = out.last_mut().filter(|_| open) {
                last.1.push_str(line);
            }
            continue;
        }
        open = false;
        if line.starts_with("From ") {
            continue;
        }
        let Some((name, value)) = line.split_once(':').filter(|(n, _)| n.bytes().all(|c| c.is_ascii_graphic())) else { break };
        if !name.is_empty() {
            out.push((name.to_owned(), value.to_owned()));
            open = true;
        }
    }
    for (_, v) in &mut out {
        *v = v.trim_start_matches([' ', '\t', '\r', '\n']).trim_end_matches(['\r', '\n']).to_owned();
    }
    out
}

/// One connection: its request, and the one answer.
pub struct Conn {
    pub request: Request,
    /// The status line has been sent.
    pub answered: bool,
    /// The client's address, without the port.
    pub peer: String,
    stream: Arc<TcpStream>,
    input: Input,
    /// HTTP/0.9: the answer is the body alone.
    simple: bool,
    parsed: bool,
    body_read: bool,
    /// Pieces of an event stream the client has not taken yet.
    late: Vec<u8>,
    /// Whether a write waits for the client: not inside an event stream.
    waits: bool,
    drain: Duration,
    /// Model output is among what was given to send and has not all left.
    output_due: bool,
    output_left: Option<Instant>,
}

impl Conn {
    /// Reads the request line and headers; None when there is no request to answer (or it was answered with a 4xx).
    pub fn accept(stream: TcpStream) -> io::Result<Option<Conn>> {
        stream.set_nodelay(true)?;
        stream.set_read_timeout(Some(QUIET))?;
        stream.set_write_timeout(Some(QUIET))?;
        let peer = stream.peer_addr()?.ip().to_string();
        let stream = Arc::new(stream);
        let input = Input { stream: stream.clone(), buf: vec![], at: 0, deadline: None, first: None };
        let mut conn = Conn {
            request: Request::default(),
            answered: false,
            peer,
            stream,
            input,
            simple: false,
            parsed: false,
            body_read: false,
            late: vec![],
            waits: true,
            drain: DRAIN,
            output_due: false,
            output_left: None,
        };
        conn.parsed = conn.parse()?;
        if conn.parsed {
            return Ok(Some(conn));
        }
        conn.finish();
        Ok(None)
    }

    /// False: nothing to answer, or refused here.
    fn parse(&mut self) -> io::Result<bool> {
        let raw = self.input.line(LINE_MAX + 1)?;
        if raw.len() > LINE_MAX {
            return self.refuse(414, "URI Too Long", "URI is too long");
        }
        let line = latin1(&raw);
        let line = line.trim_end_matches(['\r', '\n']);
        let words: Vec<&str> = line.split(py_space).filter(|w| !w.is_empty()).collect();
        let syntax = "Bad request syntax or unsupported method";
        if words.len() >= 3 {
            let version = words[words.len() - 1];
            let numbers = version.strip_prefix("HTTP/").and_then(|v| v.split_once('.'));
            let number = |n: &str| (n.len() <= 10 && !n.is_empty() && n.bytes().all(|c| c.is_ascii_digit())).then(|| n.parse::<u64>().ok()).flatten();
            let Some((major, _)) = numbers.and_then(|(a, b)| Some((number(a)?, number(b)?))) else {
                return self.refuse(400, &format!("Bad request version ({})", py_quote(version)), syntax);
            };
            if major >= 2 {
                return self.refuse(505, &format!("Invalid HTTP version ({})", &version[5..]), "Cannot fulfill request");
            }
        }
        let (method, target) = match words[..] {
            [] => return Ok(false),
            [m, t] | [m, t, _] => (m, t),
            _ => return self.refuse(400, &format!("Bad request syntax ({})", py_quote(line)), syntax),
        };
        if words.len() == 2 && method != "GET" {
            return self.refuse(400, &format!("Bad HTTP/0.9 request type ({})", py_quote(method)), syntax);
        }
        self.request.method = method.to_owned();
        self.request.target = match target.strip_prefix("//") {
            Some(rest) => format!("/{}", rest.trim_start_matches('/')),
            None => target.to_owned(),
        };
        self.simple = words.len() == 2 || words[2] == "HTTP/0.9";
        if words.len() == 2 {
            return Ok(true);
        }
        let (mut text, mut count) = (String::new(), 0);
        loop {
            let line = self.input.line(LINE_MAX + 1)?;
            if line.len() > LINE_MAX {
                return self.refuse(431, "Line too long", "got more than 65536 bytes when reading header line");
            }
            count += 1;
            if count > HEADERS_MAX {
                return self.refuse(431, "Too many headers", "got more than 100 headers");
            }
            text.push_str(&latin1(&line));
            if matches!(&line[..], b"\r\n" | b"\n" | b"") {
                break;
            }
        }
        self.request.headers = parse_headers(&text);
        Ok(true)
    }

    fn refuse(&mut self, status: u16, message: &str, explain: &str) -> io::Result<bool> {
        self.error(status, message, explain).map(|()| false)
    }

    /// http.server's error page, with the message in the status line.
    pub fn error(&mut self, status: u16, message: &str, explain: &str) -> io::Result<()> {
        let escape = |s: &str| s.replace('&', "&amp;").replace('<', "&lt;").replace('>', "&gt;");
        let body = format!(
            "<!DOCTYPE HTML>\n<html lang=\"en\">\n    <head>\n        <meta charset=\"utf-8\">\n        <style type=\"text/css\">\n            :root {{\n                color-scheme: light dark;\n            }}\n        </style>\n        <title>Error response</title>\n    </head>\n    <body>\n        <h1>Error response</h1>\n        <p>Error code: {status}</p>\n        <p>Message: {}.</p>\n        <p>Error code explanation: {status} - {}.</p>\n    </body>\n</html>\n",
            escape(message),
            escape(explain)
        );
        let headers = [("Connection", "close"), ("Content-Type", "text/html;charset=utf-8"), ("Content-Length", &body.len().to_string())];
        let mut out = self.head(status, message, &headers);
        if self.request.method != "HEAD" {
            out.extend_from_slice(body.as_bytes());
        }
        self.write(&out)
    }

    /// The status line and headers of an answer (nothing for HTTP/0.9), and from here on it has begun.
    fn head(&mut self, status: u16, message: &str, headers: &[(&str, &str)]) -> Vec<u8> {
        self.answered = true;
        if self.simple {
            return vec![];
        }
        let mut s = format!("HTTP/1.0 {status} {message}\r\nServer: sfnx\r\nDate: {}\r\n", http_date(unix_now() as i64));
        for (k, v) in headers {
            s.push_str(&format!("{k}: {v}\r\n"));
        }
        // said, or a client that pools connections puts its next request on this one before the close reaches it
        s.push_str("Connection: close\r\n\r\n");
        latin1_bytes(&s)
    }

    fn wait(&mut self, on: bool) -> io::Result<()> {
        if self.waits != on {
            self.stream.set_nonblocking(!on)?;
            self.waits = on;
        }
        Ok(())
    }

    fn write(&mut self, bytes: &[u8]) -> io::Result<()> {
        self.wait(true)?;
        let late = std::mem::take(&mut self.late);
        (&*self.stream).write_all(&late)?;
        (&*self.stream).write_all(bytes)?;
        self.note_output();
        Ok(())
    }

    /// When the request's first byte came.
    pub fn arrived(&self) -> Instant {
        self.input.first.unwrap_or_else(Instant::now)
    }

    /// The next piece or answer carries model output.
    pub fn output_next(&mut self) {
        self.output_due = true;
    }

    /// When the last of the model's output was handed to the socket whole; None while some of it waits for the client.
    pub fn output_left(&self) -> Option<Instant> {
        self.output_left.filter(|_| !self.output_due)
    }

    /// The client left without all of it, so there is no such time.
    pub fn output_lost(&mut self) {
        (self.output_due, self.output_left) = (false, None);
    }

    fn note_output(&mut self) {
        if self.output_due && self.late.is_empty() {
            (self.output_due, self.output_left) = (false, Some(Instant::now()));
        }
    }

    /// The request's body, at most `STRATA_MAX_BODY_MIB`.
    pub fn body(&mut self) -> Result<Vec<u8>> {
        self.body_within(body_limit())
    }

    fn body_within(&mut self, limit: usize) -> Result<Vec<u8>> {
        if self.request.chunked() {
            self.body_read = true;
            return self.input.chunks(limit, true);
        }
        let Some(length) = py_int(self.request.header("Content-Length").unwrap_or("0"), 10).filter(|n| *n >= 0) else {
            return Err(Error::Body(400, "invalid Content-Length".into()));
        };
        let length = usize::try_from(length).unwrap_or(usize::MAX);
        if length > limit {
            return Err(Error::Body(413, format!("the request body is larger than {} MiB (STRATA_MAX_BODY_MIB raises the limit)", limit >> 20)));
        }
        self.body_read = true;
        let mut out = vec![];
        self.input.take(length, Some(&mut out)).map_err(gone)?;
        Ok(out)
    }

    pub fn json(&mut self, status: u16, body: &J, headers: &[(&str, String)]) -> io::Result<()> {
        let mut all = vec![("Content-Type", "application/json")];
        all.extend(headers.iter().map(|(k, v)| (*k, v.as_str())));
        self.bytes(status, &all, json::dumps(body).as_bytes())
    }

    pub fn bytes(&mut self, status: u16, headers: &[(&str, &str)], body: &[u8]) -> io::Result<()> {
        let length = body.len().to_string();
        let mut out = self.head(status, reason(status), &[headers, &[("Content-Length", &length)]].concat());
        out.extend_from_slice(body);
        self.write(&out)
    }

    /// The headers of an event stream; then `send` each piece.
    pub fn start_events(&mut self) -> io::Result<()> {
        // X-Accel-Buffering: nginx and similar proxies pass each event at once
        let headers = [("Content-Type", "text/event-stream"), ("Cache-Control", "no-cache"), ("X-Accel-Buffering", "no")];
        let head = self.head(200, reason(200), &headers);
        self.write(&head)
    }

    /// Never waits for the client: what it does not take now goes with the next piece, or with `flush`. The engine runs
    /// behind this call, and a client that stopped reading must not hold it.
    pub fn send(&mut self, piece: &[u8]) -> io::Result<()> {
        self.wait(false)?;
        if !self.late.is_empty() {
            self.late.extend_from_slice(piece);
            let n = self.send_now(&self.late)?;
            self.late.drain(..n);
            self.note_output();
            return Ok(());
        }
        let n = self.send_now(piece)?;
        self.late.extend_from_slice(&piece[n..]);
        self.note_output();
        Ok(())
    }

    /// How much of it the socket took.
    fn send_now(&self, bytes: &[u8]) -> io::Result<usize> {
        let mut n = 0;
        while n < bytes.len() {
            match (&*self.stream).write(&bytes[n..]) {
                Ok(more) => n += more,
                Err(e) if e.kind() == io::ErrorKind::Interrupted => {}
                Err(e) if e.kind() == io::ErrorKind::WouldBlock => break,
                Err(e) => return Err(e),
            }
        }
        Ok(n)
    }

    /// Waits until the client has taken every piece sent.
    pub fn flush(&mut self) -> io::Result<()> {
        self.write(&[])
    }

    /// Sets `cancel` within half a second of the client closing the connection, until the guard is dropped.
    pub fn watch(&self, cancel: &Cancel) -> Watch {
        let guard = Watch { done: Arc::default() };
        let (done, cancel, stream) = (guard.done.clone(), cancel.clone(), self.stream.clone());
        let run = move || {
            let mut ended = done.0.lock().unwrap_or_else(PoisonError::into_inner);
            while !*ended && !cancel.is_set() {
                ended = done.1.wait_timeout(ended, WATCH).unwrap_or_else(PoisonError::into_inner).0;
                if !*ended && hung_up(&stream) {
                    cancel.set();
                }
            }
        };
        if let Err(e) = std::thread::Builder::new().name("client-watch".into()).stack_size(128 << 10).spawn(run) {
            say(&format!("[sfnx] a client's hang-up will not be noticed: {e}"));
        }
        guard
    }

    /// Reads and drops a body nobody read, for at most five seconds, then closes. Closing on unread bytes would reset the
    /// connection, and the client would lose the answer.
    pub fn finish(mut self) {
        let _ = self.flush();
        if self.parsed && !self.body_read {
            self.input.deadline = Some(Instant::now() + self.drain);
            if self.request.chunked() {
                let _ = self.input.chunks(body_limit(), false);
            } else if let Some(n) = py_int(self.request.header("Content-Length").unwrap_or("0"), 10).and_then(|n| usize::try_from(n).ok()) {
                let _ = self.input.take(n, None);
            }
        }
        let _ = self.stream.shutdown(Shutdown::Write);
    }
}

/// The request has been read whole, so bytes that wait are no hang-up; only the end of the stream is.
fn hung_up(stream: &TcpStream) -> bool {
    let mut b = 0u8;
    // SAFETY: one byte of room, and the stream is open while it is borrowed.
    let n = unsafe { libc::recv(stream.as_raw_fd(), (&raw mut b).cast(), 1, libc::MSG_PEEK | libc::MSG_DONTWAIT) };
    n == 0 || (n < 0 && !matches!(io::Error::last_os_error().kind(), io::ErrorKind::WouldBlock | io::ErrorKind::Interrupted))
}

pub struct Watch {
    done: Arc<(Mutex<bool>, Condvar)>,
}

impl Drop for Watch {
    fn drop(&mut self) {
        *self.done.0.lock().unwrap_or_else(PoisonError::into_inner) = true;
        self.done.1.notify_all();
    }
}

/// STRATA_HTTP_BACKLOG, at least 5; 256 without it.
fn backlog() -> i32 {
    let n = std::env::var("STRATA_HTTP_BACKLOG").ok().and_then(|v| py_int(&v, 10)).filter(|n| *n != 0).unwrap_or(256);
    n.clamp(5, i32::MAX.into()) as i32
}

/// Listens on an IPv4 address or name ("": every address). `Err`: the system's error number and words.
pub fn listen(host: &str, port: u16) -> std::result::Result<TcpListener, (i32, String)> {
    let last = || {
        let e = io::Error::last_os_error().raw_os_error().unwrap_or(0);
        // SAFETY: strerror returns a string for any number.
        (e, unsafe { CStr::from_ptr(libc::strerror(e)) }.to_string_lossy().into_owned())
    };
    let name = CString::new(if host.is_empty() { "0.0.0.0" } else { host }).map_err(|_| (libc::EINVAL, "a host name with a null byte".to_owned()))?;
    // SAFETY: plain socket calls; the resolver's list is read before it is freed, and the descriptor has one owner.
    unsafe {
        let mut hints: libc::addrinfo = std::mem::zeroed();
        hints.ai_family = libc::AF_INET;
        hints.ai_socktype = libc::SOCK_STREAM;
        let mut found = std::ptr::null_mut();
        let e = libc::getaddrinfo(name.as_ptr(), std::ptr::null(), &hints, &mut found);
        if e == libc::EAI_SYSTEM {
            return Err(last());
        }
        if e != 0 || found.is_null() {
            return Err((e, CStr::from_ptr(libc::gai_strerror(e)).to_string_lossy().into_owned()));
        }
        let mut addr = *(*found).ai_addr.cast::<libc::sockaddr_in>();
        libc::freeaddrinfo(found);
        addr.sin_port = port.to_be();
        #[cfg(target_os = "linux")]
        let fd = libc::socket(libc::AF_INET, libc::SOCK_STREAM | libc::SOCK_CLOEXEC, 0);
        #[cfg(not(target_os = "linux"))]
        let fd = libc::socket(libc::AF_INET, libc::SOCK_STREAM, 0);
        if fd < 0 {
            return Err(last());
        }
        let listener = TcpListener::from_raw_fd(fd);
        libc::fcntl(fd, libc::F_SETFD, libc::FD_CLOEXEC);
        // a restart binds the port its predecessor left in TIME_WAIT
        let on: libc::c_int = 1;
        libc::setsockopt(fd, libc::SOL_SOCKET, libc::SO_REUSEADDR, (&raw const on).cast(), size_of_val(&on) as u32);
        if libc::bind(fd, (&raw const addr).cast(), size_of_val(&addr) as u32) != 0 || libc::listen(fd, backlog()) != 0 {
            return Err(last());
        }
        Ok(listener)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::thread::spawn;

    /// The answer to `raw`, from a server whose handler is `f`.
    fn serve(raw: &[u8], close: bool, f: impl FnOnce(Conn) + Send + 'static) -> Vec<u8> {
        let l = listen("127.0.0.1", 0).unwrap();
        let mut c = TcpStream::connect(l.local_addr().unwrap()).unwrap();
        let t = spawn(move || {
            if let Some(conn) = Conn::accept(l.accept().unwrap().0).unwrap() {
                f(conn);
            }
        });
        c.write_all(raw).unwrap();
        if close {
            c.shutdown(Shutdown::Write).unwrap();
        }
        let mut out = vec![];
        c.read_to_end(&mut out).unwrap();
        t.join().unwrap();
        out
    }

    fn body_of(extra: &str, body: &[u8], limit: usize) -> std::result::Result<Vec<u8>, (u16, String)> {
        let (tx, rx) = std::sync::mpsc::channel();
        let raw = [format!("POST /x HTTP/1.1\r\n{extra}\r\n").as_bytes(), body].concat();
        serve(&raw, true, move |mut c| {
            tx.send(c.body_within(limit)).unwrap();
            c.finish();
        });
        rx.recv().unwrap().map_err(|e| match e {
            Error::Body(s, m) => (s, m),
            e => panic!("{e:?}"),
        })
    }

    fn chunked(data: &[u8], size: usize, trailers: &str) -> Vec<u8> {
        let mut out = vec![];
        for p in data.chunks(size) {
            out.extend_from_slice(format!("{:x};ext=1\r\n", p.len()).as_bytes());
            out.extend_from_slice(p);
            out.extend_from_slice(b"\r\n");
        }
        out.extend_from_slice(format!("0\r\n{trailers}\r\n").as_bytes());
        out
    }

    const TE: &str = "Transfer-Encoding: chunked\r\n";

    #[test]
    fn a_chunked_body_is_read() {
        let data = vec![b'q'; 200_000];
        assert_eq!(body_of(TE, &chunked(&data, 7000, ""), 1 << 20).unwrap(), data);
        assert_eq!(body_of("Transfer-Encoding: gzip, Chunked \r\nContent-Length: 3\r\n", &chunked(b"hello", 2, "X-T: 1\r\n"), 99).unwrap(), b"hello");
        assert_eq!(body_of(TE, &chunked(b"hello", 7, &"X-T: 1\r\n".repeat(63)), 99).unwrap(), b"hello");
        assert_eq!(body_of("Content-Length: 5\r\n", b"hello", 99).unwrap(), b"hello");
        assert_eq!(body_of("", b"hello", 99).unwrap(), b"");
        assert_eq!(body_of("Content-Length: 50\r\n", b"short", 99).unwrap(), b"short");
    }

    #[test]
    fn a_malformed_chunked_body_is_a_400() {
        let bad = |body: &[u8], word: &str| {
            let (s, m) = body_of(TE, body, 1000).unwrap_err();
            assert!(s == 400 && m.contains(word), "{s} {m}");
        };
        bad(b"zz\r\n{}\r\n0\r\n\r\n", "chunk size");
        bad(b"-1\r\n{}\r\n0\r\n\r\n", "chunk size");
        bad(b"10\r\n{}", "ended early");
        bad(b"2\r\n{}xx0\r\n\r\n", "malformed chunked");
        bad(b"", "malformed chunked");
        bad(&[b'1'; 1100], "malformed chunked");
        let whole = chunked(b"{}", 7, "");
        let start = &whole[..whole.len() - 2];
        for tail in ["", "X-T: 1", "X-T: 1\r\n", "\r", "\n", " \r\n"] {
            bad(&[start, tail.as_bytes()].concat(), "trailers");
        }
        bad(&chunked(b"{}", 7, &"X-T: 1\r\n".repeat(64)), "too many");
        bad(&chunked(b"{}", 7, &format!("X-T: {}\r\n", "x".repeat(8193))), "trailers");
    }

    #[test]
    fn a_body_past_the_limit_is_a_413_before_it_is_read() {
        assert_eq!(body_of(TE, b"FFFFFFFF\r\n", 1000).unwrap_err().0, 413);
        assert_eq!(body_of(TE, &[&b"F".repeat(900)[..], b"\r\n"].concat(), 1000).unwrap_err().0, 413);
        assert_eq!(body_of(TE, &chunked(&[b'x'; 3000], 500, ""), 1000).unwrap_err().0, 413);
        let (s, m) = body_of(&format!("Content-Length: {}\r\n", 10u64 << 40), b"", 1 << 20).unwrap_err();
        assert_eq!((s, m.as_str()), (413, "the request body is larger than 1 MiB (STRATA_MAX_BODY_MIB raises the limit)"));
        for v in ["-5", "abc", "", "5 5"] {
            assert_eq!(body_of(&format!("Content-Length: {v}\r\n"), b"", 99).unwrap_err(), (400, "invalid Content-Length".into()));
        }
        assert_eq!([None, Some("junk"), Some("0"), Some("-3"), Some(" 1 ")].map(limit_of), [256 << 20, 256 << 20, 256 << 20, 256 << 20, 1 << 20]);
    }

    #[test]
    fn whole_numbers_as_python_reads_them() {
        for (t, n) in [("5", 5), (" +5\n", 5), ("-7", -7), ("1_000", 1000), ("007", 7)] {
            assert_eq!(py_int(t, 10), Some(n), "{t}");
        }
        for t in ["", " ", "_1", "1_", "1__0", "0x10", "1.0", "²", "+-1", "- 1"] {
            assert_eq!(py_int(t, 10), None, "{t}");
        }
        assert_eq!([py_int("0x_1F", 16), py_int("fF", 16), py_int("-0", 16)], [Some(31), Some(255), Some(0)]);
        assert_eq!(py_int(&"9".repeat(60), 10), Some(i128::MAX));
        assert_eq!(py_int(&"9".repeat(4301), 10), None);
    }

    #[test]
    fn header_lines() {
        let h = parse_headers("Host: a\r\nX-Long: one\r\n  two\r\nEmpty:\r\n: no name\r\n lost\r\nHOST: b\r\nBad line\r\nLate: 1\r\n\r\n");
        let want = [("Host", "a"), ("X-Long", "one\r\n  two"), ("Empty", ""), ("HOST", "b")];
        assert_eq!(h, want.map(|(a, b)| (a.to_owned(), b.to_owned())));
        let r = Request { headers: h, ..Request::default() };
        assert_eq!((r.header("host"), r.header("EMPTY"), r.header("late")), (Some("a"), Some(""), None));
        assert!(parse_headers("Host : a\r\n").is_empty());
        assert_eq!(parse_headers("A: 1\rB: 2\r\n").len(), 2);
    }

    #[test]
    fn paths_and_queries() {
        let r = |t: &str| Request { target: t.into(), ..Request::default() };
        assert_eq!([r("/v1/messages/?beta=true").path().to_owned(), r("//").path().to_owned()], ["/v1/messages", ""]);
        let q = r("/api/requests?x&id=&id=a%20b+c%zz%C3%A9&id=2#id=3");
        assert_eq!((q.query("id").as_deref(), q.query("x"), r("/a").query("id")), (Some("a b c%zzé"), None, None));
    }

    #[test]
    fn dates() {
        assert_eq!(http_date(784111777), "Sun, 06 Nov 1994 08:49:37 GMT");
        assert_eq!(http_date(951782400), "Tue, 29 Feb 2000 00:00:00 GMT");
        assert_eq!(http_date(1798243200), "Sat, 26 Dec 2026 00:00:00 GMT");
    }

    #[test]
    fn a_stalled_reader_does_not_hold_the_sender() {
        let l = listen("127.0.0.1", 0).unwrap();
        let mut c = TcpStream::connect(l.local_addr().unwrap()).unwrap();
        c.write_all(b"GET / HTTP/1.1\r\n\r\n").unwrap();
        let mut conn = Conn::accept(l.accept().unwrap().0).unwrap().unwrap();
        conn.start_events().unwrap();
        let t = Instant::now();
        let mut want = vec![];
        let mut first = None;
        for i in 0..4000u32 {
            let piece = format!("data: {i}{}\n\n", "x".repeat(4000)).into_bytes();
            conn.output_next();
            conn.send(&piece).unwrap();
            first = first.or(conn.output_left());
            want.extend_from_slice(&piece);
        }
        assert!(t.elapsed() < Duration::from_secs(10));
        assert!(!conn.late.is_empty());
        assert!(first.is_some() && conn.output_left().is_none()); // the newest output waits behind the rest
        let reader = spawn(move || {
            let mut out = vec![];
            c.read_to_end(&mut out).unwrap();
            out
        });
        conn.flush().unwrap();
        assert!(conn.output_left() > first);
        conn.finish();
        assert!(reader.join().unwrap().ends_with(&want));
    }

    #[test]
    fn a_hang_up_is_noticed_and_waiting_bytes_are_none() {
        let l = listen("127.0.0.1", 0).unwrap();
        let mut c = TcpStream::connect(l.local_addr().unwrap()).unwrap();
        c.write_all(b"GET / HTTP/1.1\r\n\r\n").unwrap();
        let conn = Conn::accept(l.accept().unwrap().0).unwrap().unwrap();
        c.write_all(b"more").unwrap();
        let cancel = Cancel::default();
        let guard = conn.watch(&cancel);
        std::thread::sleep(Duration::from_millis(1200));
        assert!(!cancel.is_set());
        drop(guard);
        let cancel = Cancel::default();
        let mut four = [0; 4];
        (&*conn.stream).read_exact(&mut four).unwrap();
        let _guard = conn.watch(&cancel);
        drop(c);
        std::thread::sleep(Duration::from_millis(900));
        assert!(cancel.is_set());
    }

    #[test]
    fn an_unread_body_is_drained_but_not_for_ever() {
        let raw = [b"POST / HTTP/1.1\r\nContent-Length: 90000000\r\n\r\n".to_vec(), vec![b'a'; 90_000_000]].concat();
        let ok = |mut c: Conn| {
            c.json(200, &J::Map(vec![]), &[]).unwrap();
            c.finish();
        };
        assert!(serve(&raw, false, ok).ends_with(b"\r\n\r\n{}"));
        let t = Instant::now();
        let drops = |mut c: Conn| {
            c.drain = Duration::from_millis(400);
            c.json(200, &J::Map(vec![]), &[]).unwrap();
            c.finish();
        };
        assert!(serve(b"POST / HTTP/1.1\r\nTransfer-Encoding: chunked\r\n\r\nff\r\nab", false, drops).ends_with(b"{}"));
        assert!(t.elapsed() < Duration::from_secs(3));
    }

    #[test]
    fn a_taken_port_says_so() {
        let l = listen("127.0.0.1", 0).unwrap();
        let port = l.local_addr().unwrap().port();
        assert_eq!(listen("127.0.0.1", port).unwrap_err().0, libc::EADDRINUSE);
        assert_eq!(listen("192.0.2.1", 0).unwrap_err().0, libc::EADDRNOTAVAIL);
        assert!(!listen("::1", 0).unwrap_err().1.is_empty());
    }
}
