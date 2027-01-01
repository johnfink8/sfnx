//! The server's connections, on hyper: one request each, answered by a plain thread through a `Conn`.
use crate::contract::Cancel;
use crate::error::{Error, Result};
use crate::json;
use crate::monitor::say;
use crate::upstreams::Upstream;
use crate::value::J;
use http_body_util::BodyExt;
use hyper::body::{Body, Bytes, Frame, Incoming, SizeHint};
use hyper::client::conn::http1 as client;
use hyper::header::{self, HeaderMap, HeaderName, HeaderValue};
use hyper::server::conn::http1;
use hyper::service::service_fn;
use hyper::{Response, StatusCode};
use hyper_util::rt::{TokioIo, TokioTimer};
use std::future::Future;
use std::io;
use std::net::{Shutdown, SocketAddr, TcpListener, ToSocketAddrs};
use std::pin::{Pin, pin};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Condvar, Mutex, MutexGuard, PoisonError};
use std::task::{Context, Poll, ready};
use std::time::{Duration, Instant};
use tokio::io::{AsyncRead, AsyncWrite, ReadBuf};
use tokio::net::TcpStream;
use tokio::runtime::Handle;
use tokio::sync::{Notify, mpsc, oneshot};
use tokio::time::{Sleep, timeout};

/// The longest an unread body is read and dropped.
const DRAIN: Duration = Duration::from_secs(5);
/// How long a client may neither send what it announced nor take what is sent before its connection ends.
const QUIET: Duration = Duration::from_secs(300);
/// How many pieces of another server's answer may wait for the client before no more is read.
const AHEAD: usize = 64;
/// How long another model's server may take to accept a connection.
const REACH: Duration = Duration::from_secs(5);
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
    mib.and_then(|v| v.trim().parse::<usize>().ok()).unwrap_or(256).saturating_mul(1 << 20)
}

/// What the connection's thread learns of its socket.
#[derive(Default)]
struct Seen {
    /// When the request's first byte came.
    first: Option<Instant>,
    /// How many pieces of the answer were taken to be sent, and how many of them the socket has whole.
    taken: usize,
    flushed: usize,
    /// Model output is among those that the socket does not have whole.
    output_due: bool,
    /// When the last of the model's output was handed to the socket whole.
    output_left: Option<Instant>,
    /// The connection has ended: with the whole answer sent, or without.
    ended: Option<bool>,
    /// Set when the client leaves.
    cancel: Option<Cancel>,
}

#[derive(Default)]
struct Wire {
    seen: Mutex<Seen>,
    ended: Condvar,
    /// Told when a hang-up is to be watched for.
    watched: Notify,
    /// Told when the socket has taken all it was given.
    flushed: Notify,
    /// Told when the connection has ended.
    left: Notify,
}

impl Wire {
    fn seen(&self) -> MutexGuard<'_, Seen> {
        self.seen.lock().unwrap_or_else(PoisonError::into_inner)
    }
}

/// Tells the request's thread that its connection has ended, also when the connection's task is dropped or panics.
struct Ending {
    wire: Arc<Wire>,
    whole: bool,
}

impl Drop for Ending {
    fn drop(&mut self) {
        let mut seen = self.wire.seen();
        seen.ended = Some(self.whole);
        if let Some(cancel) = seen.cancel.as_ref().filter(|_| !self.whole) {
            cancel.set();
        }
        self.wire.ended.notify_all();
        self.wire.left.notify_one();
    }
}

/// Comes back when a client that is watched has closed its side.
async fn hung_up(stream: &TcpStream, wire: &Wire) {
    wire.watched.notified().await;
    while stream.peek(&mut [0]).await.is_ok_and(|n| n > 0) {
        tokio::time::sleep(Duration::from_millis(500)).await; // bytes nobody asked for
    }
}

/// The socket, which notes its times and ends a connection whose client takes nothing for `QUIET`.
struct Socket {
    stream: Arc<TcpStream>,
    wire: Arc<Wire>,
    stalled: Option<Pin<Box<Sleep>>>,
}

impl Socket {
    fn write(&self, cx: &mut Context, with: impl Fn(&TcpStream) -> io::Result<usize>) -> Poll<io::Result<usize>> {
        loop {
            ready!(self.stream.poll_write_ready(cx))?;
            match with(&self.stream) {
                Err(e) if e.kind() == io::ErrorKind::WouldBlock => {}
                wrote => return Poll::Ready(wrote),
            }
        }
    }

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
    fn poll_read(self: Pin<&mut Self>, cx: &mut Context, buf: &mut ReadBuf) -> Poll<io::Result<()>> {
        loop {
            ready!(self.stream.poll_read_ready(cx))?;
            match self.stream.try_read(buf.initialize_unfilled()) {
                Err(e) if e.kind() == io::ErrorKind::WouldBlock => {}
                read => {
                    let n = read?;
                    buf.advance(n);
                    if n > 0 {
                        self.wire.seen().first.get_or_insert_with(Instant::now);
                    }
                    return Poll::Ready(Ok(()));
                }
            }
        }
    }
}

impl AsyncWrite for Socket {
    fn poll_write(mut self: Pin<&mut Self>, cx: &mut Context, b: &[u8]) -> Poll<io::Result<usize>> {
        let wrote = self.write(cx, |s| s.try_write(b));
        self.unless_stalled(cx, wrote)
    }

    fn poll_write_vectored(mut self: Pin<&mut Self>, cx: &mut Context, b: &[io::IoSlice]) -> Poll<io::Result<usize>> {
        let wrote = self.write(cx, |s| s.try_write_vectored(b));
        self.unless_stalled(cx, wrote)
    }

    fn is_write_vectored(&self) -> bool {
        true
    }

    /// hyper calls it once the socket has taken all it had.
    fn poll_flush(self: Pin<&mut Self>, _: &mut Context) -> Poll<io::Result<()>> {
        let mut seen = self.wire.seen();
        seen.flushed = seen.taken;
        if std::mem::take(&mut seen.output_due) {
            seen.output_left = Some(Instant::now());
        }
        drop(seen);
        self.wire.flushed.notify_one();
        Poll::Ready(Ok(()))
    }

    fn poll_shutdown(self: Pin<&mut Self>, _: &mut Context) -> Poll<io::Result<()>> {
        Poll::Ready(match socket2::SockRef::from(&*self.stream).shutdown(Shutdown::Write) {
            Err(e) if e.kind() == io::ErrorKind::NotConnected => Ok(()), // the client, who has it all, closed first
            done => done,
        })
    }
}

/// A field of a form.
pub struct Field {
    pub name: String,
    pub file_name: Option<String>,
    pub value: Bytes,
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
                let mut seen = self.wire.seen();
                seen.taken += 1;
                seen.output_due |= p.output;
                drop(seen);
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
    /// Pieces of the answer so far.
    sent: usize,
    /// The client was sent the whole answer.
    delivered: bool,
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

    /// When the last of the model's output was handed to the socket whole; None unless the whole answer was.
    pub fn output_left(&self) -> Option<Instant> {
        self.wire.seen().output_left.filter(|_| self.delivered)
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
                    Err(e) => return Err(unread(&e)),
                }
            }
            Ok(())
        })?;
        self.body = None;
        Ok(out)
    }

    /// The body's fields, sent as multipart/form-data.
    pub fn form(&mut self) -> Result<Vec<Field>> {
        self.boundary()?;
        let body = self.body()?;
        self.fields(body.into())
    }

    fn boundary(&self) -> Result<String> {
        let boundary = multer::parse_boundary(self.request.header("Content-Type").unwrap_or(""));
        boundary.map_err(|e| Error::Body(415, format!("send the file as multipart/form-data: {e}")))
    }

    /// The fields of `body`, which came as multipart/form-data.
    pub fn fields(&self, body: Bytes) -> Result<Vec<Field>> {
        let boundary = self.boundary()?;
        let bad = |e: multer::Error| Error::Body(400, format!("the form could not be read: {e}"));
        let body = http_body_util::Full::new(body).into_data_stream();
        self.runtime.block_on(async {
            let (mut form, mut fields) = (multer::Multipart::new(body, boundary), vec![]);
            while let Some(f) = form.next_field().await.map_err(bad)? {
                let (name, file_name) = (f.name().unwrap_or("").to_owned(), f.file_name().map(str::to_owned));
                fields.push(Field { name, file_name, value: f.bytes().await.map_err(bad)? });
            }
            Ok(fields)
        })
    }

    fn begin(&mut self, status: u16, headers: &[(&str, &str)], length: Option<u64>) -> io::Result<()> {
        let own = headers.iter().map(|(k, v)| {
            let name = HeaderName::from_bytes(k.as_bytes()).expect("a header of ours");
            (name, HeaderValue::from_str(v).expect("a header of ours"))
        });
        self.begin_with(StatusCode::from_u16(status).expect("a status of ours"), own.collect(), length)
    }

    fn begin_with(&mut self, status: StatusCode, headers: HeaderMap, length: Option<u64>) -> io::Result<()> {
        self.answered = true;
        let (to, from) = mpsc::unbounded_channel();
        let mut answer = Response::new(Pieces { from, length, broken: None, wire: self.wire.clone() });
        *answer.status_mut() = status;
        *answer.headers_mut() = headers;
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
        self.pieces.as_ref().and_then(|p| p.send(Ok(piece)).ok()).ok_or_else(gone)?;
        self.sent += 1;
        Ok(())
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
        let seen = self.wire.ended.wait_while(self.wire.seen(), |seen| seen.ended.is_none()).unwrap_or_else(PoisonError::into_inner);
        // a client may close on the last event, before the mark that ends the stream
        self.delivered = seen.ended == Some(true) || (self.sent > 0 && seen.flushed == self.sent);
        if self.delivered { Ok(()) } else { Err(gone()) }
    }

    /// Sends the request, whose body was read, to another server and its answer back as it comes. A client that leaves
    /// ends the connection there too, which stops the work.
    pub fn relay(&mut self, to: &Upstream, target: &str, body: Bytes) -> Result<()> {
        let (runtime, wire) = (self.runtime.clone(), self.wire.clone());
        wire.watched.notify_one();
        runtime.block_on(async {
            tokio::select! {
                done = self.pass(to, target, body) => done,
                () = wire.left.notified() => Err(Error::ClientGone),
            }
        })?;
        self.end().map_err(|_| Error::ClientGone)
    }

    async fn pass(&mut self, to: &Upstream, target: &str, body: Bytes) -> Result<()> {
        let told = |what: &str| format!("the server of {:?} (http://{}) {what}", to.model, to.address());
        let fail = |status, what: &str, e: &dyn std::error::Error| Error::Upstream(status, format!("{}: {}", told(what), causes(e)));
        let wire = self.wire.clone();
        let request = self.request_to(to, target, body)?;
        let stream = timeout(REACH, TcpStream::connect((to.host.as_str(), to.port))).await;
        let stream = stream.unwrap_or_else(|_| Err(io::ErrorKind::TimedOut.into())).map_err(|e| fail(503, "cannot be reached", &e))?;
        // an answer may take minutes, so no limit on it; a machine that vanished is noticed
        let alive = socket2::TcpKeepalive::new().with_time(Duration::from_secs(60));
        stream.set_nodelay(true).and_then(|()| socket2::SockRef::from(&stream).set_tcp_keepalive(&alive)).map_err(|e| fail(503, "cannot be reached", &e))?;
        let (mut send, line) = client::handshake(TokioIo::new(stream)).await.map_err(|e| fail(502, "gave no answer", &e))?;
        let talk = async {
            let answer = send.send_request(request).await.map_err(|e| fail(502, "gave no answer", &e))?;
            let (head, mut body) = answer.into_parts();
            // the client's own key has passed here: only the config can put this right
            if head.status == StatusCode::UNAUTHORIZED {
                return Err(Error::Upstream(502, told("refused this server's key (401): check its \"api_key\" in the upstreams")));
            }
            if head.status == StatusCode::FORBIDDEN {
                say(&format!("[sfnx] {}", told("answered 403")));
            }
            self.begin_with(head.status, kept(&head.headers, &OWN_ANSWER), body.size_hint().exact()).map_err(|_| Error::ClientGone)?;
            while let Some(frame) = body.frame().await {
                if let Ok(data) = frame.map_err(|e| fail(502, "broke off its answer", &e))?.into_data() {
                    self.send(data).map_err(|_| Error::ClientGone)?;
                }
                while self.sent - wire.seen().flushed >= AHEAD {
                    wire.flushed.notified().await;
                }
            }
            Ok(())
        };
        let (mut talk, mut line) = (pin!(talk), pin!(line));
        let mut over = false;
        // the connection's own failure reaches `talk` as the request's or the body's
        std::future::poll_fn(|cx| {
            over = over || line.as_mut().poll(cx).is_ready();
            talk.as_mut().poll(cx)
        })
        .await
    }

    fn request_to(&self, to: &Upstream, target: &str, body: Bytes) -> Result<hyper::Request<http_body_util::Full<Bytes>>> {
        let bad = |e: &dyn std::fmt::Display| Error::invalid(format!("the request cannot be passed on: {e}"));
        let mut headers = HeaderMap::new();
        for (k, v) in &self.request.headers {
            let v: Vec<u8> = v.chars().map(|c| c as u8).collect(); // each was one byte
            headers.append(HeaderName::from_bytes(k.as_bytes()).map_err(|e| bad(&e))?, HeaderValue::from_bytes(&v).map_err(|e| bad(&e))?);
        }
        let mut headers = kept(&headers, &OWN_REQUEST);
        headers.insert(header::HOST, HeaderValue::from_str(&to.address()).map_err(|e| bad(&e))?);
        if let Some(b) = &to.bearer {
            headers.insert(header::AUTHORIZATION, b.clone());
        }
        let mut request = hyper::Request::new(http_body_util::Full::new(body));
        *request.method_mut() = self.request.method.parse().map_err(|e| bad(&e))?;
        *request.uri_mut() = target.parse().map_err(|e| bad(&e))?;
        *request.headers_mut() = headers;
        Ok(request)
    }

    /// Sets `cancel` when the client closes the connection, or its side of it, before it has the whole answer.
    pub fn watch(&self, cancel: &Cancel) {
        let mut seen = self.wire.seen();
        if seen.ended == Some(false) {
            cancel.set();
        }
        seen.cancel = Some(cancel.clone());
        self.wire.watched.notify_one();
    }
}

/// An error with what caused it: hyper's own words leave that out.
fn causes(e: &dyn std::error::Error) -> String {
    std::iter::successors(Some(e), |e| e.source()).map(ToString::to_string).collect::<Vec<_>>().join(": ")
}

/// What is between the client and this server only: its key, its page's origin.
const OWN_REQUEST: [&str; 6] = ["host", "authorization", "x-api-key", "cookie", "origin", "expect"];
/// Which pages may read an answer is this server's to say.
const OWN_ANSWER: [&str; 2] = ["set-cookie", "access-control-*"];
/// Of one connection, not of what it carries (RFC 9110, 7.6.1); the length is set anew.
const HOP: [&str; 9] =
    ["connection", "keep-alive", "proxy-*", "te", "trailer", "transfer-encoding", "upgrade", "content-length", "http2-settings"];

/// The headers that go on to the other side.
fn kept(headers: &HeaderMap, own: &[&str]) -> HeaderMap {
    let named: Vec<String> = headers.get_all(header::CONNECTION).iter().filter_map(|v| v.to_str().ok()).flat_map(|v| v.split(',')).map(|n| n.trim().to_lowercase()).collect();
    let is = |name: &str, of: &str| of.strip_suffix('*').map_or(name == of, |start| name.starts_with(start));
    let dropped = |name: &str| HOP.iter().chain(own).any(|of| is(name, of)) || named.iter().any(|n| n == name);
    headers.iter().filter(|(k, _)| !dropped(k.as_str())).map(|(k, v)| (k.clone(), v.clone())).collect()
}

/// Why a body did not come whole.
fn unread(e: &hyper::Error) -> Error {
    use io::ErrorKind as K;
    let cause = std::error::Error::source(e);
    if cause.and_then(|c| c.downcast_ref::<io::Error>()).is_some_and(|e| matches!(e.kind(), K::ConnectionReset | K::ConnectionAborted | K::BrokenPipe | K::TimedOut)) {
        return Error::ClientGone;
    }
    Error::Body(400, format!("the request body could not be read: {}", cause.map_or_else(|| e.to_string(), ToString::to_string)))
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
    let (stream, wire) = (Arc::new(stream), Arc::new(Wire::default()));
    let mut ending = Ending { wire: wire.clone(), whole: false };
    let socket = Socket { stream: stream.clone(), wire: wire.clone(), stalled: None };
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
            sent: 0,
            delivered: false,
        };
        let handler = handler.clone();
        if let Err(e) = std::thread::Builder::new().name("request".into()).stack_size(STACK).spawn(move || handler(conn)) {
            say(&format!("[sfnx] no thread for a request, its connection is closed: {e}"));
        }
        answered // dropped unanswered: hyper closes the connection
    });
    // hyper is told to take a client's closed side for no hang-up: `hung_up` tells, for the requests that are watched
    let served = http1::Builder::new()
        .keep_alive(false)
        .half_close(true)
        .timer(TokioTimer::new())
        .header_read_timeout(QUIET)
        .serve_connection(TokioIo::new(socket), service);
    let (mut served, mut left) = (pin!(served), pin!(hung_up(&stream, &wire)));
    ending.whole = std::future::poll_fn(|cx| match served.as_mut().poll(cx) {
        Poll::Ready(done) => Poll::Ready(done.is_ok()),
        Poll::Pending => left.as_mut().poll(cx).map(|()| false),
    })
    .await;
}

/// STRATA_HTTP_BACKLOG, at least 5; 256 without it.
fn backlog() -> i32 {
    std::env::var("STRATA_HTTP_BACKLOG").ok().and_then(|v| v.trim().parse::<usize>().ok()).map_or(256, |n| n.clamp(5, i32::MAX as usize) as i32)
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
        // one the client did not finish, or spelled wrong, is no body
        for (head, body) in [("Content-Length: 50\r\n", &b"short"[..]), (TE, b"10\r\n{}"), (TE, b"zz\r\n{}\r\n"), (TE, b"2\r\n{}zz0\r\n\r\n")] {
            assert_eq!(body_of(head, body, 99), Err(400), "{}", String::from_utf8_lossy(body));
        }
        assert_eq!([None, Some(""), Some(" 1 ")].map(limit_of), [256 << 20, 256 << 20, 1 << 20]);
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
    fn a_client_that_closes_its_side_still_gets_its_answer() {
        let (port, conns) = conns();
        for raw in [&b"GET /health HTTP/1.1\r\n\r\n"[..], b"POST / HTTP/1.1\r\nContent-Length: 2\r\n\r\n{}"] {
            for _ in 0..50 {
                let c = client(port, raw);
                c.shutdown(Shutdown::Write).unwrap();
                let mut conn = conns.recv().unwrap();
                std::thread::sleep(Duration::from_millis(2));
                conn.body().unwrap();
                conn.json(200, &J::Map(vec![]), &[]).unwrap();
                assert!(rest(c).ends_with(b"\r\n\r\n{}"));
            }
        }
    }

    #[test]
    fn a_client_that_leaves_on_the_last_event_had_it_all() {
        let (port, conns) = conns();
        for watched in [false, true] {
            let mut c = client(port, b"GET / HTTP/1.1\r\n\r\n");
            let mut conn = conns.recv().unwrap();
            if watched {
                conn.watch(&Cancel::default());
            }
            conn.start_events().unwrap();
            conn.output_next();
            conn.send("data: last\n\n").unwrap();
            let (mut got, mut b) = (vec![], [0; 500]);
            while !got.ends_with(b"last\n\n\r\n") {
                let n = c.read(&mut b).unwrap();
                got.extend(&b[..n]);
            }
            drop(c);
            std::thread::sleep(Duration::from_millis(100));
            conn.end().unwrap();
            assert!(conn.output_left().is_some());
        }
    }

    #[test]
    fn a_connection_whose_task_is_dropped_frees_its_request() {
        let runtime = tokio::runtime::Builder::new_multi_thread().worker_threads(1).enable_all().build().unwrap();
        let l = listen("127.0.0.1", 0).unwrap();
        let c = client(l.local_addr().unwrap().port(), b"GET / HTTP/1.1\r\n\r\n");
        let (stream, peer) = l.accept().unwrap();
        stream.set_nonblocking(true).unwrap();
        let (tx, rx) = channel();
        let tx = Mutex::new(tx);
        let handler: Handler = Arc::new(move |c| tx.lock().unwrap().send(c).unwrap());
        let task = runtime.spawn(async move { connection(tokio::net::TcpStream::from_std(stream).unwrap(), peer, handler).await });
        let mut conn = rx.recv().unwrap();
        let cancel = Cancel::default();
        conn.watch(&cancel);
        conn.start_events().unwrap();
        task.abort();
        assert!(runtime.block_on(task).unwrap_err().is_cancelled());
        assert!(conn.end().is_err() && cancel.is_set() && conn.output_left().is_none());
        drop(c);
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
