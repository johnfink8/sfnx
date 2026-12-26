//! The server's connections, on hyper: one request each, answered by a plain thread through a `Conn`.
use crate::contract::Cancel;
use crate::error::{Error, Result};
use crate::json;
use crate::monitor::say;
use crate::value::J;
use http_body_util::BodyExt;
use hyper::body::{Body, Bytes, Frame, Incoming, SizeHint};
use hyper::server::conn::http1;
use hyper::service::service_fn;
use hyper::{Response, StatusCode};
use hyper_util::rt::{TokioIo, TokioTimer};
use std::future::Future;
use std::io;
use std::net::{SocketAddr, TcpListener, ToSocketAddrs};
use std::pin::Pin;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Condvar, Mutex, MutexGuard, PoisonError};
use std::task::{Context, Poll, ready};
use std::time::{Duration, Instant};
use tokio::io::{AsyncRead, AsyncWrite, ReadBuf};
use tokio::net::TcpStream;
use tokio::runtime::Handle;
use tokio::sync::{mpsc, oneshot};
use tokio::time::{Sleep, timeout};

/// The longest an unread body is read and dropped.
const DRAIN: Duration = Duration::from_secs(5);
/// How long a client may neither send what it announced nor take what is sent before its connection ends.
const QUIET: Duration = Duration::from_secs(300);
/// The template and the schema checker recurse over a request's JSON, which may nest 128 deep.
pub const STACK: usize = 8 << 20;

#[derive(Default)]
pub struct Request {
    pub method: String,
    /// The path and the query.
    pub target: String,
    /// In order; values with each byte one character (Latin-1).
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
        let query = self.target.split_once('?')?.1;
        form_urlencoded::parse(query.as_bytes()).find(|(k, v)| k == key && !v.is_empty()).map(|(_, v)| v.into_owned())
    }
}

/// The most a request body may hold: 256 MiB, or STRATA_MAX_BODY_MIB.
fn body_limit() -> usize {
    limit_of(std::env::var("STRATA_MAX_BODY_MIB").ok().as_deref())
}

fn limit_of(mib: Option<&str>) -> usize {
    mib.and_then(|v| v.trim().parse::<usize>().ok()).filter(|n| *n > 0).unwrap_or(256).saturating_mul(1 << 20)
}

/// What the connection's thread learns of its socket.
#[derive(Default)]
struct Seen {
    /// When the request's first byte came.
    first: Option<Instant>,
    /// Model output is among what was taken to be sent and has not all left.
    output_due: bool,
    /// When the last of the model's output was handed to the socket whole.
    output_left: Option<Instant>,
    /// The connection has ended: with the whole answer sent, or without.
    ended: Option<bool>,
    /// Set when the client leaves.
    cancel: Option<Cancel>,
}

#[derive(Default)]
struct Wire(Mutex<Seen>, Condvar);

impl Wire {
    fn seen(&self) -> MutexGuard<'_, Seen> {
        self.0.lock().unwrap_or_else(PoisonError::into_inner)
    }

    fn end(&self, whole: bool) {
        let mut seen = self.seen();
        seen.ended = Some(whole);
        if let Some(cancel) = seen.cancel.as_ref().filter(|_| !whole) {
            cancel.set();
        }
        self.1.notify_all();
    }
}

/// The socket, which notes its times and ends a connection whose client takes nothing for `QUIET`.
struct Socket {
    stream: TcpStream,
    wire: Arc<Wire>,
    stalled: Option<Pin<Box<Sleep>>>,
}

impl Socket {
    fn unless_stalled(&mut self, cx: &mut Context, wrote: Poll<io::Result<usize>>) -> Poll<io::Result<usize>> {
        if wrote.is_ready() {
            self.stalled = None;
            return wrote;
        }
        ready!(self.stalled.get_or_insert_with(|| Box::pin(tokio::time::sleep(QUIET))).as_mut().poll(cx));
        Poll::Ready(Err(io::ErrorKind::TimedOut.into()))
    }
}

impl AsyncRead for Socket {
    fn poll_read(mut self: Pin<&mut Self>, cx: &mut Context, buf: &mut ReadBuf) -> Poll<io::Result<()>> {
        let had = buf.filled().len();
        let read = Pin::new(&mut self.stream).poll_read(cx, buf);
        if buf.filled().len() > had {
            self.wire.seen().first.get_or_insert_with(Instant::now);
        }
        read
    }
}

impl AsyncWrite for Socket {
    fn poll_write(mut self: Pin<&mut Self>, cx: &mut Context, b: &[u8]) -> Poll<io::Result<usize>> {
        let wrote = Pin::new(&mut self.stream).poll_write(cx, b);
        self.unless_stalled(cx, wrote)
    }

    fn poll_write_vectored(mut self: Pin<&mut Self>, cx: &mut Context, b: &[io::IoSlice]) -> Poll<io::Result<usize>> {
        let wrote = Pin::new(&mut self.stream).poll_write_vectored(cx, b);
        self.unless_stalled(cx, wrote)
    }

    fn is_write_vectored(&self) -> bool {
        self.stream.is_write_vectored()
    }

    /// hyper calls it once the socket has taken all it had.
    fn poll_flush(mut self: Pin<&mut Self>, cx: &mut Context) -> Poll<io::Result<()>> {
        let mut seen = self.wire.seen();
        if std::mem::take(&mut seen.output_due) {
            seen.output_left = Some(Instant::now());
        }
        drop(seen);
        Pin::new(&mut self.stream).poll_flush(cx)
    }

    fn poll_shutdown(mut self: Pin<&mut Self>, cx: &mut Context) -> Poll<io::Result<()>> {
        Pin::new(&mut self.stream).poll_shutdown(cx)
    }
}

struct Piece {
    bytes: Bytes,
    /// It carries model output.
    output: bool,
}

/// An answer's body as the thread sends it.
struct Pieces {
    from: mpsc::UnboundedReceiver<io::Result<Piece>>,
    /// Of an answer that is sent whole.
    length: Option<u64>,
    /// Why it was cut short: told once what came before it has been sent.
    broken: Option<io::Error>,
    wire: Arc<Wire>,
}

impl Body for Pieces {
    type Data = Bytes;
    type Error = io::Error;

    fn poll_frame(mut self: Pin<&mut Self>, cx: &mut Context) -> Poll<Option<io::Result<Frame<Bytes>>>> {
        if let Some(e) = self.broken.take() {
            return Poll::Ready(Some(Err(e)));
        }
        match ready!(self.from.poll_recv(cx)) {
            Some(Ok(p)) => {
                if p.output {
                    self.wire.seen().output_due = true;
                }
                Poll::Ready(Some(Ok(Frame::data(p.bytes))))
            }
            Some(Err(e)) => {
                self.broken = Some(e);
                cx.waker().wake_by_ref();
                Poll::Pending // hyper flushes when there is nothing to add
            }
            None => Poll::Ready(None),
        }
    }

    fn size_hint(&self) -> SizeHint {
        self.length.map_or_else(SizeHint::default, SizeHint::with_exact)
    }
}

/// One connection: its request, and the one answer.
pub struct Conn {
    pub request: Request,
    /// The answer has begun.
    pub answered: bool,
    /// The client's address, without the port.
    pub peer: String,
    body: Option<Incoming>,
    answer: Option<oneshot::Sender<Response<Pieces>>>,
    pieces: Option<mpsc::UnboundedSender<io::Result<Piece>>>,
    wire: Arc<Wire>,
    runtime: Handle,
    drain: Duration,
    output_next: bool,
}

/// An event stream nobody ended was cut short, and the client must not take it for whole.
impl Drop for Conn {
    fn drop(&mut self) {
        if let Some(pieces) = &self.pieces {
            let _ = pieces.send(Err(io::Error::other("the answer was cut short")));
        }
    }
}

impl Conn {
    /// When the request's first byte came.
    pub fn arrived(&self) -> Instant {
        self.wire.seen().first.unwrap_or_else(Instant::now)
    }

    /// The next piece or answer carries model output.
    pub fn output_next(&mut self) {
        self.output_next = true;
    }

    /// When the last of the model's output was handed to the socket whole; None while some of it waits for the client.
    pub fn output_left(&self) -> Option<Instant> {
        let seen = self.wire.seen();
        seen.output_left.filter(|_| seen.ended == Some(true))
    }

    /// The request's body, at most `STRATA_MAX_BODY_MIB`.
    pub fn body(&mut self) -> Result<Vec<u8>> {
        self.body_within(body_limit())
    }

    fn body_within(&mut self, limit: usize) -> Result<Vec<u8>> {
        let too_large = || Error::Body(413, format!("the request body is larger than {} MiB (STRATA_MAX_BODY_MIB raises the limit)", limit >> 20));
        let Some(body) = &mut self.body else { return Ok(vec![]) };
        if body.size_hint().lower() > limit as u64 {
            return Err(too_large());
        }
        let mut out = vec![];
        self.runtime.block_on(async {
            while let Some(frame) = timeout(QUIET, body.frame()).await.map_err(|_| Error::ClientGone)? {
                match frame {
                    Ok(f) => {
                        let Ok(data) = f.into_data() else { continue };
                        if out.len() + data.len() > limit {
                            return Err(too_large());
                        }
                        out.extend_from_slice(&data);
                    }
                    Err(e) if e.is_parse() || e.is_body_write_aborted() => return Err(Error::Body(400, format!("the request body could not be read: {e}"))),
                    Err(_) => return Err(Error::ClientGone),
                }
            }
            Ok(())
        })?;
        self.body = None;
        Ok(out)
    }

    fn begin(&mut self, status: u16, headers: &[(&str, &str)], length: Option<u64>) -> io::Result<()> {
        self.answered = true;
        let (to, from) = mpsc::unbounded_channel();
        let mut answer = Response::builder().status(StatusCode::from_u16(status).expect("a status of ours"));
        for (k, v) in headers {
            answer = answer.header(*k, *v);
        }
        let answer = answer.body(Pieces { from, length, broken: None, wire: self.wire.clone() }).expect("headers of ours");
        self.pieces = Some(to);
        self.answer.take().and_then(|a| a.send(answer).ok()).ok_or_else(gone)
    }

    pub fn json(&mut self, status: u16, body: &J, headers: &[(&str, String)]) -> io::Result<()> {
        let mut all = vec![("Content-Type", "application/json")];
        all.extend(headers.iter().map(|(k, v)| (*k, v.as_str())));
        self.bytes(status, &all, json::dumps(body))
    }

    pub fn bytes(&mut self, status: u16, headers: &[(&str, &str)], body: impl Into<Bytes>) -> io::Result<()> {
        let body = body.into();
        self.begin(status, headers, Some(body.len() as u64))?;
        self.send(body)?;
        self.end()
    }

    /// The headers of an event stream; then `send` each piece, and `end` it.
    pub fn start_events(&mut self) -> io::Result<()> {
        // X-Accel-Buffering: nginx and similar proxies pass each event at once
        self.begin(200, &[("Content-Type", "text/event-stream"), ("Cache-Control", "no-cache"), ("X-Accel-Buffering", "no")], None)
    }

    /// Never waits for the client. The engine runs behind this call, and a client that stopped reading must not hold it.
    pub fn send(&mut self, piece: impl Into<Bytes>) -> io::Result<()> {
        let piece = Piece { bytes: piece.into(), output: std::mem::take(&mut self.output_next) };
        self.pieces.as_ref().and_then(|p| p.send(Ok(piece)).ok()).ok_or_else(gone)
    }

    /// Nothing more comes; waits until the client has taken it all.
    pub fn end(&mut self) -> io::Result<()> {
        self.pieces = None;
        // Closing on unread bytes would reset the connection, and the client would lose the answer. One that asked first
        // (Expect: 100-continue) has not sent them.
        if let Some(mut body) = self.body.take()
            && self.request.header("Expect").is_none()
        {
            let _ = self.runtime.block_on(async { timeout(self.drain, async { while let Some(Ok(_)) = body.frame().await {} }).await });
        }
        let mut seen = self.wire.seen();
        loop {
            match seen.ended {
                Some(true) => return Ok(()),
                Some(false) => return Err(gone()),
                None => seen = self.wire.1.wait(seen).unwrap_or_else(PoisonError::into_inner),
            }
        }
    }

    /// Sets `cancel` when the client closes the connection before it has the whole answer.
    pub fn watch(&self, cancel: &Cancel) {
        let mut seen = self.wire.seen();
        if seen.ended == Some(false) {
            cancel.set();
        }
        seen.cancel = Some(cancel.clone());
    }
}

fn gone() -> io::Error {
    io::ErrorKind::BrokenPipe.into()
}

static STOPPING: AtomicBool = AtomicBool::new(false);

/// New connections are closed unanswered from here on: the process is about to end.
pub fn stop_accepting() {
    STOPPING.store(true, Ordering::SeqCst);
}

pub type Handler = Arc<dyn Fn(Conn) + Send + Sync>;

/// Serves connections until the process ends, each request on a thread of its own.
pub fn serve(listener: TcpListener, handler: Handler) -> io::Result<std::convert::Infallible> {
    listener.set_nonblocking(true)?;
    tokio::runtime::Builder::new_multi_thread().worker_threads(2).thread_name("http").enable_all().build()?.block_on(async {
        let listener = tokio::net::TcpListener::from_std(listener)?;
        loop {
            match listener.accept().await {
                Ok(_) if STOPPING.load(Ordering::SeqCst) => {}
                Ok((stream, peer)) => drop(tokio::spawn(connection(stream, peer, handler.clone()))),
                // a client that left before it was accepted needs no line; no descriptors left does, and a pause
                Err(e) if matches!(e.kind(), io::ErrorKind::ConnectionAborted | io::ErrorKind::ConnectionReset) => {}
                Err(e) => {
                    say(&format!("[sfnx] could not accept a connection: {e}"));
                    tokio::time::sleep(Duration::from_millis(100)).await;
                }
            }
        }
    })
}

/// One connection from its first byte to its close; it ends early when the client leaves.
async fn connection(stream: TcpStream, peer: SocketAddr, handler: Handler) {
    if let Err(e) = stream.set_nodelay(true) {
        return say(&format!("[sfnx] a connection was lost as it began: {e}"));
    }
    let wire = Arc::new(Wire::default());
    let socket = Socket { stream, wire: wire.clone(), stalled: None };
    let service = service_fn(|request: hyper::Request<Incoming>| {
        let (answer, answered) = oneshot::channel();
        let (head, body) = request.into_parts();
        let latin1 = |v: &[u8]| v.iter().map(|c| *c as char).collect::<String>();
        let conn = Conn {
            request: Request {
                method: head.method.as_str().to_owned(),
                target: head.uri.path_and_query().map_or("", |t| t.as_str()).to_owned(),
                headers: head.headers.iter().map(|(k, v)| (k.as_str().to_owned(), latin1(v.as_bytes()))).collect(),
            },
            answered: false,
            peer: peer.ip().to_string(),
            body: Some(body).filter(|b| !b.is_end_stream()),
            answer: Some(answer),
            pieces: None,
            wire: wire.clone(),
            runtime: Handle::current(),
            drain: DRAIN,
            output_next: false,
        };
        let handler = handler.clone();
        if let Err(e) = std::thread::Builder::new().name("request".into()).stack_size(STACK).spawn(move || handler(conn)) {
            say(&format!("[sfnx] no thread for a request, its connection is closed: {e}"));
        }
        answered // dropped unanswered: hyper closes the connection
    });
    let served = http1::Builder::new()
        .keep_alive(false)
        .timer(TokioTimer::new())
        .header_read_timeout(QUIET)
        .serve_connection(TokioIo::new(socket), service)
        .await;
    wire.end(served.is_ok());
}

/// STRATA_HTTP_BACKLOG, at least 5; 256 without it.
fn backlog() -> i32 {
    std::env::var("STRATA_HTTP_BACKLOG").ok().and_then(|v| v.trim().parse().ok()).filter(|n| *n != 0).unwrap_or(256).max(5)
}

/// Listens on an IPv4 address or name ("": every address).
pub fn listen(host: &str, port: u16) -> io::Result<TcpListener> {
    let host = if host.is_empty() { "0.0.0.0" } else { host };
    let addr = (host, port).to_socket_addrs()?.find(SocketAddr::is_ipv4).ok_or_else(|| io::Error::other("it has no IPv4 address"))?;
    let socket = socket2::Socket::new(socket2::Domain::IPV4, socket2::Type::STREAM, None)?;
    // a restart binds the port its predecessor left in TIME_WAIT
    socket.set_reuse_address(true)?;
    socket.bind(&addr.into())?;
    socket.listen(backlog())?;
    Ok(socket.into())
}

#[cfg(test)]
pub mod tests {
    use super::*;
    use std::io::{Read, Write};
    use std::net::{Shutdown, TcpStream};
    use std::sync::mpsc::{Receiver, channel};

    /// A server's port, and the requests it takes.
    pub fn conns() -> (u16, Receiver<Conn>) {
        let l = listen("127.0.0.1", 0).unwrap();
        let port = l.local_addr().unwrap().port();
        let (tx, rx) = channel();
        let tx = Mutex::new(tx);
        std::thread::spawn(move || {
            serve(l, Arc::new(move |c| {
                let _ = tx.lock().unwrap().send(c);
            }))
        });
        (port, rx)
    }

    fn client(port: u16, raw: &[u8]) -> TcpStream {
        let mut c = TcpStream::connect(("127.0.0.1", port)).unwrap();
        c.write_all(raw).unwrap();
        c
    }

    fn rest(mut c: TcpStream) -> Vec<u8> {
        let mut out = vec![];
        c.read_to_end(&mut out).unwrap();
        out
    }

    fn body_of(extra: &str, body: &[u8], limit: usize) -> std::result::Result<Vec<u8>, u16> {
        let (port, conns) = conns();
        let c = client(port, &[format!("POST /x HTTP/1.1\r\n{extra}\r\n").as_bytes(), body].concat());
        c.shutdown(Shutdown::Write).unwrap();
        conns.recv().unwrap().body_within(limit).map_err(|e| match e {
            Error::Body(s, _) => s,
            _ => 0,
        })
    }

    const TE: &str = "Transfer-Encoding: chunked\r\n";

    #[test]
    fn a_body_is_read_whole_and_within_the_limit() {
        assert_eq!(body_of(TE, b"3;ext=1\r\nhel\r\n2\r\nlo\r\n0\r\nX-T: 1\r\n\r\n", 5).unwrap(), b"hello");
        assert_eq!(body_of(TE, b"3\r\nhel\r\n2\r\nlo\r\n0\r\n\r\n", 4), Err(413));
        assert_eq!(body_of("Content-Length: 5\r\n", b"hello", 5).unwrap(), b"hello");
        assert_eq!(body_of("Content-Length: 5\r\n", b"hello", 4), Err(413));
        assert_eq!(body_of("Content-Length: 9000000000\r\n", b"", 1 << 20), Err(413));
        assert_eq!(body_of("", b"", 99).unwrap(), b"");
        // one the client did not finish is no body
        assert!(body_of("Content-Length: 50\r\n", b"short", 99).is_err() && body_of(TE, b"10\r\n{}", 99).is_err() && body_of(TE, b"zz\r\n{}\r\n", 99).is_err());
        assert_eq!([None, Some("junk"), Some("0"), Some("-3"), Some(" 1 ")].map(limit_of), [256 << 20, 256 << 20, 256 << 20, 256 << 20, 1 << 20]);
    }

    #[test]
    fn paths_queries_and_headers() {
        let r = |t: &str| Request { target: t.into(), headers: vec![("host".into(), "a".into()), ("host".into(), "b".into())], ..Request::default() };
        assert_eq!([r("/v1/messages/?beta=true").path(), r("/").path()], ["/v1/messages", ""]);
        let q = r("/api/requests?x&id=&id=a%20b+c%zz%C3%A9&id=2");
        assert_eq!((q.query("id").as_deref(), q.query("x"), r("/a").query("id")), (Some("a b c%zzé"), None, None));
        assert_eq!((q.header("Host"), q.header("late")), (Some("a"), None));
    }

    #[test]
    fn a_stalled_reader_does_not_hold_the_sender() {
        let (port, conns) = conns();
        let c = client(port, b"GET / HTTP/1.1\r\n\r\n");
        let mut conn = conns.recv().unwrap();
        conn.start_events().unwrap();
        let t = Instant::now();
        for i in 0..4000 {
            conn.output_next();
            conn.send(format!("data: {i}{}\n\n", "x".repeat(4000))).unwrap();
        }
        assert!(t.elapsed() < Duration::from_secs(10) && conn.output_left().is_none());
        let reader = std::thread::spawn(move || {
            std::thread::sleep(Duration::from_millis(300));
            rest(c)
        });
        conn.end().unwrap();
        assert!(conn.output_left().unwrap() - t > Duration::from_millis(300));
        let got = reader.join().unwrap();
        assert!(got.len() > 16_000_000 && got.ends_with(b"xx\n\n\r\n0\r\n\r\n"));
    }

    #[test]
    fn the_output_has_left_before_what_follows_it() {
        let (port, conns) = conns();
        let c = client(port, b"GET / HTTP/1.1\r\n\r\n");
        let mut conn = conns.recv().unwrap();
        conn.start_events().unwrap();
        conn.output_next();
        conn.send("data: 1\n\n").unwrap();
        std::thread::sleep(Duration::from_millis(300));
        conn.send("data: [DONE]\n\n").unwrap();
        conn.end().unwrap();
        assert!(conn.output_left().unwrap().elapsed() > Duration::from_millis(250));
        assert!(rest(c).ends_with(b"\r\n0\r\n\r\n"));
    }

    #[test]
    fn a_hang_up_is_noticed_and_more_bytes_are_none() {
        for (raw, more) in [(&b"GET / HTTP/1.1\r\n\r\n"[..], &b""[..]), (b"POST / HTTP/1.1\r\nContent-Length: 2\r\n\r\n{}", b""), (b"GET / HTTP/1.1\r\n\r\n", b"more")] {
            for streamed in [false, true] {
                let (port, conns) = conns();
                let mut c = client(port, raw);
                let mut conn = conns.recv().unwrap();
                conn.body().unwrap();
                let cancel = Cancel::default();
                conn.watch(&cancel);
                if streamed {
                    conn.start_events().unwrap();
                    conn.send("data: 1\n\n").unwrap();
                }
                c.write_all(more).unwrap();
                std::thread::sleep(Duration::from_millis(200));
                assert!(!cancel.is_set());
                if more.is_empty() {
                    drop(c);
                    std::thread::sleep(Duration::from_millis(300));
                    assert!(cancel.is_set() && conn.output_left().is_none(), "{streamed}");
                    let late = Cancel::default();
                    conn.watch(&late);
                    assert!(late.is_set());
                }
            }
        }
    }

    #[test]
    fn a_stream_cut_short_does_not_look_whole() {
        let (port, conns) = conns();
        for _ in 0..200 {
            let c = client(port, b"GET / HTTP/1.1\r\n\r\n");
            let mut conn = conns.recv().unwrap();
            conn.start_events().unwrap();
            conn.send("data: 1\n\n").unwrap();
            drop(conn);
            let got = rest(c);
            assert!(got.ends_with(b"data: 1\n\n\r\n"), "{}", String::from_utf8_lossy(&got));
        }
    }

    #[test]
    fn an_unread_body_is_drained_but_not_for_ever() {
        let (port, conns) = conns();
        let raw = [b"POST / HTTP/1.1\r\nContent-Length: 90000000\r\n\r\n".to_vec(), vec![b'a'; 90_000_000]].concat();
        let c = std::thread::spawn(move || rest(client(port, &raw)));
        conns.recv().unwrap().json(401, &J::Map(vec![]), &[]).unwrap();
        assert!(c.join().unwrap().ends_with(b"\r\n\r\n{}"));

        for (head, wait) in [("Content-Length: 900\r\nX-A: 1", 400), ("Content-Length: 900\r\nExpect: 100-continue", 0)] {
            let mut c = client(port, format!("POST / HTTP/1.1\r\n{head}\r\n\r\n").as_bytes());
            let mut conn = conns.recv().unwrap();
            conn.drain = Duration::from_millis(400);
            let t = Instant::now();
            let _ = conn.json(401, &J::Map(vec![]), &[]);
            assert!((wait..wait + 300).contains(&t.elapsed().as_millis()), "{head}: {:?}", t.elapsed());
            let mut got = [0; 300];
            let n = c.read(&mut got).unwrap();
            assert!(got[..n].starts_with(b"HTTP/1.1 401"), "{}", String::from_utf8_lossy(&got[..n]));
        }
    }

    #[test]
    fn a_taken_port_says_so() {
        let l = listen("127.0.0.1", 0).unwrap();
        let port = l.local_addr().unwrap().port();
        assert_eq!(listen("127.0.0.1", port).unwrap_err().kind(), io::ErrorKind::AddrInUse);
        assert_eq!(listen("192.0.2.1", 0).unwrap_err().kind(), io::ErrorKind::AddrNotAvailable);
        assert!(listen("::1", 0).is_err() && listen("no-such-host.invalid", 0).is_err());
    }
}
