//! The endpoints: who may call them, which part answers, and how each failure is told.
use crate::config::{clean_shared, pairs};
use crate::contract::{Cancel, Flow};
use crate::convert::{Calls, Chat, Choice, OWN_BUDGETS, anthropic_budget, anthropic_choice, anthropic_to_messages, chat_choice, images_of, openai_to_messages, responses_choice, token_limit};
use crate::convert::Picture;
use crate::error::{Error, Result, error_body};
use crate::fields::{flag, given, missing, object, refuse, unsupported};
use crate::files::{Files, Stored};
use crate::http::{self, Conn, Field, Request};
use crate::json;
use crate::monitor::say;
use crate::service::{Done, NO_UPLOADS, Out, Plan, Service};
use crate::structured::prepare_format;
use crate::upstreams::{Models, Upstream};
use crate::value::J;
use crate::{anthropic, openai, responses};
use hyper::body::Bytes;
use std::any::Any;
use std::collections::{BTreeSet, HashSet};
use std::convert::Infallible;
use std::io;
use std::net::{Ipv6Addr, TcpListener, ToSocketAddrs, UdpSocket};
use std::panic::{AssertUnwindSafe, catch_unwind, resume_unwind};
use std::sync::{Arc, Mutex, PoisonError};
use std::time::{Duration, Instant};
use unicode_properties::{GeneralCategoryGroup, UnicodeGeneralCategory};

/// Codex's idle timeout counts events, not comments: during a long prompt it gets one this often.
const IN_PROGRESS: Duration = Duration::from_secs(15);

const LOOPBACK: [&str; 3] = ["localhost", "127.0.0.1", "::1"];

pub struct Access {
    /// Empty: no key is asked for.
    pub keys: Vec<String>,
    /// The config's allowed_hosts ("*": any).
    pub allowed_hosts: Vec<String>,
    /// Every name this server answers to.
    pub names: Vec<String>,
    /// /api-monitor and /api/requests.
    pub monitor: bool,
    pub models: Arc<Models>,
}

// ---------------------------------------------------------------------------------------------- who may call

/// This machine's IPv4 addresses on its networks, the default route's first; no loopback or link-local ones.
pub fn lan_addresses() -> Vec<String> {
    // the address of the default route; a UDP connect sends nothing
    let first = UdpSocket::bind("0.0.0.0:0").and_then(|s| s.connect("10.255.255.255:1").and_then(|()| s.local_addr()));
    let mine = (hostname().as_str(), 0).to_socket_addrs().map(|a| a.filter(|a| a.is_ipv4()).map(|a| a.ip().to_string()).collect());
    let ok = |ip: &String| !["127.", "169.254.", "0."].iter().any(|p| ip.starts_with(p));
    let first = first.ok().map(|a| a.ip().to_string()).filter(ok);
    let rest: BTreeSet<String> = mine.unwrap_or_default();
    let rest = rest.into_iter().filter(|ip| ok(ip) && Some(ip) != first.as_ref());
    first.iter().cloned().chain(rest).collect()
}

fn hostname() -> String {
    let mut buf = [0u8; 256];
    // SAFETY: the buffer is as long as said, and its last byte stays 0.
    unsafe { libc::gethostname(buf.as_mut_ptr().cast(), buf.len() - 1) };
    let end = buf.iter().position(|b| *b == 0).unwrap_or(0);
    String::from_utf8_lossy(&buf[..end]).into_owned()
}

/// The name in a Host header or an origin's host[:port]: "Example.com:8080" is "example.com", "[::1]:8095" is "::1"; ""
/// when it is malformed.
pub fn host_name(value: &str) -> String {
    let v = value.trim().to_lowercase();
    let digits = |s: &str| !s.is_empty() && s.chars().all(|c| c.is_ascii_digit() || c.general_category_group() == GeneralCategoryGroup::Number);
    if let Some(rest) = v.strip_prefix('[') {
        return match rest.split_once(']') {
            Some((name, "")) => name.to_owned(),
            Some((name, port)) if port.strip_prefix(':').is_some_and(digits) => name.to_owned(),
            _ => String::new(),
        };
    }
    let name = match v.matches(':').count() {
        0 => v.as_str(),
        1 => match v.split_once(':') {
            Some((name, port)) if digits(port) => name,
            _ => return String::new(),
        },
        _ => return v, // a bare IPv6 address
    };
    let name = name.trim_end_matches('.');
    let letter = |c: char| matches!(c.general_category_group(), GeneralCategoryGroup::Letter | GeneralCategoryGroup::Number);
    if name.chars().all(|c| "-._".contains(c) || letter(c)) { name.to_owned() } else { String::new() }
}

fn is_ip(name: &str) -> bool {
    let (address, scope) = name.split_once('%').map_or((name, None), |(a, s)| (a, Some(s)));
    match scope {
        None => name.parse::<std::net::IpAddr>().is_ok(),
        Some(s) => !s.is_empty() && !s.contains(['%', '/']) && address.parse::<Ipv6Addr>().is_ok(),
    }
}

/// `name` is one of `names`, or below an entry that starts with a dot (".example.com").
fn name_in(name: &str, names: &[String]) -> bool {
    names.iter().any(|n| n == name || (n.starts_with('.') && (name.ends_with(n) || name == &n[1..])))
}

/// Every name a server listening on `bind` answers to besides an IP address.
pub fn host_names(bind: &str, allowed: &[String]) -> Vec<String> {
    names_of(bind, allowed, lan_addresses)
}

fn names_of(bind: &str, allowed: &[String], lan: impl Fn() -> Vec<String>) -> Vec<String> {
    let mut names: Vec<String> = LOOPBACK.map(str::to_owned).into();
    let bind = host_name(bind);
    if !["", "0.0.0.0", "::"].contains(&bind.as_str()) {
        names.push(bind.clone());
    }
    if !LOOPBACK.contains(&bind.as_str()) {
        // it listens beyond this machine: other devices reach it by its name and LAN addresses
        let pc = hostname().to_lowercase();
        names.extend([format!("{pc}.local"), pc, "host.docker.internal".into()]);
        names.extend(lan());
    }
    names.extend(allowed.iter().filter(|x| *x != "*").cloned());
    names.sort();
    names.dedup();
    names
}

/// DNS rebinding: a web page of another site whose name its DNS points at this machine reaches this server as the same
/// origin, so the browser lets it read every answer. Its requests carry that site's name in Host, so only the names this
/// server answers to pass. An IP address passes (rebinding needs a name), as does "*.localhost" (browsers never ask DNS
/// for it) and a request without a Host header (browsers always send one).
pub fn host_allowed(host: Option<&str>, names: &[String], any: bool) -> bool {
    let Some(host) = host.filter(|h| !any && !h.trim().is_empty()) else { return true };
    let name = host_name(host);
    !name.is_empty() && (is_ip(&name) || name == "localhost" || name.ends_with(".localhost") || name_in(&name, names))
}

/// A browser page that may use the model without an API key: this server's own page or one on a name this server answers
/// to, on any port. No IP passes on trust, nor does "null", which any site can send. Another scheme (a browser extension's,
/// a desktop app's) does: no web site can send one.
pub fn origin_allowed(origin: &str, host: Option<&str>, names: &[String]) -> bool {
    let origin = origin.trim().trim_end_matches('/').to_lowercase();
    let Some((scheme, rest)) = origin.split_once("://").filter(|(s, _)| !s.is_empty()) else { return false };
    if scheme != "http" && scheme != "https" {
        return true;
    }
    if host.is_some_and(|h| !h.is_empty() && rest == h.trim().to_lowercase()) {
        return true;
    }
    let name = host_name(rest);
    !name.is_empty() && (LOOPBACK.contains(&name.as_str()) || name.ends_with(".localhost") || name_in(&name, names))
}

/// Whether a header's value (each byte one character) is one of the keys, as UTF-8 or as Latin-1; every key is compared
/// whatever the outcome.
pub fn key_matches(given: &str, keys: &[String]) -> bool {
    let given: Vec<u8> = given.chars().map(|c| u8::try_from(c).unwrap_or(b'?')).collect();
    let same = |key: &[u8]| {
        let differ = key.iter().zip(&given).fold(key.len() ^ given.len(), |d, (a, b)| std::hint::black_box(d | usize::from(a ^ b)));
        differ == 0
    };
    keys.iter().fold(false, |ok, k| {
        let latin: Option<Vec<u8>> = k.chars().map(|c| u8::try_from(c).ok()).collect();
        ok | same(k.as_bytes()) | latin.is_some_and(|l| same(&l))
    })
}

/// A web page of another origin sent this: an Origin that is not this server's own address. Headers a proxy adds prove
/// nothing about the page, so they open nothing.
fn foreign_origin(r: &Request) -> bool {
    let origin = r.header("Origin").unwrap_or("").trim_end_matches('/');
    !origin.is_empty() && origin.split_once("://").map_or(origin, |(_, rest)| rest) != r.header("Host").unwrap_or("")
}

fn sends_json(r: &Request) -> bool {
    r.header("Content-Type").is_some_and(|t| t.starts_with("application/json"))
}

fn sends_form(r: &Request) -> bool {
    r.header("Content-Type").is_some_and(|t| t.get(..19).is_some_and(|t| t.eq_ignore_ascii_case("multipart/form-data")))
}

// ---------------------------------------------------------------------------------------------- the front door

/// A request that passed every check here.
pub enum Call {
    Get(&'static str),
    /// POST /settings: the checked defaults.
    Settings(J),
    Post(&'static str, J),
    Files(FileCall),
}

/// What is asked of /v1/files.
pub enum FileCall {
    Add(Vec<Field>),
    List,
    One(String),
    Delete(String),
}

/// The part that has the model.
pub type Part = Arc<dyn Fn(&mut Conn, Call) -> io::Result<()> + Send + Sync>;
type Answer<'a> = &'a dyn Fn(&mut Conn, Call) -> io::Result<()>;

const HTML: &str = "text/html; charset=utf-8";
const CSS: &str = "text/css; charset=utf-8";
const JS: &str = "text/javascript; charset=utf-8";
const SVG: &str = "image/svg+xml";
const DAY: &str = "max-age=86400";

macro_rules! web {
    ($f:literal) => {
        include_bytes!(concat!("../web/", $f))
    };
}

/// The web app's own files: path, type, Cache-Control, bytes.
static FILES: [(&str, &str, &str, &[u8]); 10] = [
    ("/web/app.css", CSS, "no-cache", web!("app.css")),
    ("/web/app.js", JS, "no-cache", web!("app.js")),
    ("/web/components.css", CSS, "no-cache", web!("components.css")),
    ("/web/favicon.svg", SVG, "no-cache", web!("favicon.svg")),
    ("/web/monitor.js", JS, "no-cache", web!("monitor.js")),
    ("/web/sphynx.svg", SVG, "no-cache", web!("sphynx.svg")),
    ("/web/sprite.svg", SVG, "no-cache", web!("sprite.svg")),
    ("/web/tokens.css", CSS, "no-cache", web!("tokens.css")),
    ("/fonts/outfit-latin-ext-wght.woff2", "font/woff2", DAY, web!("fonts/outfit-latin-ext-wght.woff2")),
    ("/fonts/outfit-latin-wght.woff2", "font/woff2", DAY, web!("fonts/outfit-latin-wght.woff2")),
];

/// The GET endpoints that need the key; /health does not.
const KEYED: [&str; 9] = ["/metrics", "/settings", "/status", "/v1/models", "/models", "/props", "/slots", "/v1/status", "/api/requests"];
const OPEN: [&str; 2] = ["/health", "/api/health"];

/// Anthropic clients add /v1/messages to their base URL themselves, also to one that already ends in /v1.
const MESSAGES: [(&str, &str); 4] = [
    ("/v1/messages", "/v1/messages"),
    ("/v1/v1/messages", "/v1/messages"),
    ("/v1/messages/count_tokens", "/v1/messages/count_tokens"),
    ("/v1/v1/messages/count_tokens", "/v1/messages/count_tokens"),
];
const CHAT: &str = "/v1/chat/completions";
const RESPONSES: &str = "/v1/responses";

/// What follows /v1/files in a path that is there or below it: "" or an id. Doubled as in MESSAGES.
fn below_files(path: &str) -> Option<&str> {
    let rest = path.strip_prefix("/v1/v1/files").or_else(|| path.strip_prefix("/v1/files"))?;
    if rest.is_empty() { Some("") } else { rest.strip_prefix('/') }
}

/// OpenAI and Anthropic both have a /v1/files, and only Anthropic's clients say which version of its API they mean.
fn anthropic_files(r: &Request) -> bool {
    below_files(r.path()).is_some() && r.header("anthropic-version").is_some()
}

/// The path that says in which API's words the request's failures are told.
fn voice(r: &Request) -> &str {
    if anthropic_files(r) { "/v1/messages" } else { r.path() }
}

/// Serves connections until the process ends.
pub fn serve(listener: TcpListener, svc: Arc<Service>, access: Access) -> io::Result<Infallible> {
    let front = Front { svc, noted: Noted::default(), models: access.models.clone() };
    serve_with(listener, access, Arc::new(move |conn, call| front.answer(conn, call)))
}

/// The same with another part behind the checks.
pub fn serve_with(listener: TcpListener, access: Access, part: Part) -> io::Result<Infallible> {
    http::serve(listener, Arc::new(move |conn| request(conn, &access, &*part)))
}

/// A client that hangs up needs no line; a failure of the server's own is a 500, or the end of an answer that had begun.
fn request(mut conn: Conn, access: &Access, answer: Answer) {
    let done = catch_unwind(AssertUnwindSafe(|| dispatch(&mut conn, access, answer)));
    if let Err(panic) = done {
        let r = &conn.request;
        say(&format!("[sfnx] 500 the server failed on {:?} {:?}: {}", r.method, r.target, panic_text(&*panic)));
        if !conn.answered {
            let _ = conn.json(500, &told(voice(&conn.request), "server_error", "the server failed on this request; its journal says why", None, None), &[]);
        }
    }
}

fn panic_text(p: &(dyn Any + Send)) -> String {
    let text = p.downcast_ref::<String>().map(String::as_str).or_else(|| p.downcast_ref::<&str>().copied());
    text.unwrap_or("no message").replace('\n', " ")
}

fn message(text: &str) -> J {
    J::obj([("error", J::obj([("message", text.into())]))])
}

fn not_found(conn: &mut Conn) -> io::Result<()> {
    conn.json(404, &message("not found"), &[])
}

fn dispatch(conn: &mut Conn, access: &Access, answer: Answer) -> io::Result<()> {
    // with a key a rebinding page cannot authenticate, and tunnels and proxies that pass their own name on keep working
    let host = conn.request.header("Host").map(str::to_owned);
    if access.keys.is_empty() && !host_allowed(host.as_deref(), &access.names, access.allowed_hosts.iter().any(|h| h == "*")) {
        let host = format!("{:?}", host.unwrap_or_default());
        say(&format!(
            "[sfnx] refused a request for Host {host} from {}: not a name this server answers to (add it to \"allowed_hosts\" in the config or STRATA_ALLOWED_HOSTS, or set an API key)",
            conn.peer
        ));
        let why = format!(
            "Host {host} is not allowed (DNS rebinding protection). Reaching sFNX under this name on purpose? Add it to \"allowed_hosts\" in the config (serve/sfnx.json) or to the STRATA_ALLOWED_HOSTS environment variable, or set an API key (\"api_key\"), which turns this check off"
        );
        return conn.json(403, &told(voice(&conn.request), "forbidden", &why, None, None), &[]);
    }
    match conn.request.method.as_str() {
        "GET" => get(conn, access, answer),
        "POST" => post(conn, access, answer),
        "DELETE" if below_files(conn.request.path()).is_some_and(|id| !id.is_empty()) => delete(conn, access, answer),
        _ => {
            let (allow, text) = match below_files(conn.request.path()) {
                Some(id) if !id.is_empty() => ("GET, DELETE", "send GET or DELETE"),
                _ => ("GET, POST", "send GET or POST"),
            };
            conn.json(405, &message(text), &[("Allow", allow.into())])
        }
    }
}

fn authorized(conn: &mut Conn, access: &Access) -> io::Result<bool> {
    if access.keys.is_empty() {
        return Ok(true);
    }
    let auth = conn.request.header("Authorization").unwrap_or("");
    let bearer = auth.get(..7).is_some_and(|b| b.eq_ignore_ascii_case("bearer "));
    let given = if bearer { auth[7..].trim_matches(char::is_whitespace) } else { conn.request.header("x-api-key").unwrap_or("") };
    if key_matches(given, &access.keys) {
        return Ok(true);
    }
    conn.json(401, &told(voice(&conn.request), "authentication_error", "missing or wrong API key", None, None), &[])?;
    Ok(false)
}

fn get(conn: &mut Conn, access: &Access, answer: Answer) -> io::Result<()> {
    let path = conn.request.path().to_owned();
    if let Some((_, kind, cache, body)) = FILES.iter().find(|f| f.0 == path) {
        return conn.bytes(200, &[("Content-Type", kind), ("Cache-Control", cache)], *body);
    }
    match path.as_str() {
        "" => return conn.bytes(200, &[("Content-Type", HTML)], &web!("index.html")[..]),
        "/api-monitor" if access.monitor => return conn.bytes(200, &[("Content-Type", HTML)], &web!("monitor.html")[..]),
        _ => {}
    }
    if let Some(p) = OPEN.iter().find(|p| **p == path) {
        return answer(conn, Call::Get(p));
    }
    if let Some(id) = below_files(&path) {
        let call = if id.is_empty() { FileCall::List } else { FileCall::One(id.to_owned()) };
        return if authorized(conn, access)? { answer(conn, Call::Files(call)) } else { Ok(()) };
    }
    match KEYED.iter().find(|p| **p == path && (**p != "/api/requests" || access.monitor)) {
        Some(p) if authorized(conn, access)? => answer(conn, Call::Get(p)),
        Some(_) => Ok(()),
        None => not_found(conn),
    }
}

/// Without a key, any site's page could make the model work: a page's Origin must be allowed, and its body be JSON (an
/// upload's is a form). A request without an Origin (curl, the SDKs) may send any type.
fn foreign_page(conn: &mut Conn, access: &Access) -> io::Result<bool> {
    let Some(origin) = conn.request.header("Origin").filter(|o| access.keys.is_empty() && !o.is_empty()) else { return Ok(false) };
    if !origin_allowed(origin, conn.request.header("Host"), &access.names) {
        say(&format!("[sfnx] refused an API request from the web page {:?} (no API key; add its host to \"allowed_hosts\" in the config)", origin));
        let why = format!(
            "web pages of {origin} may not use this server without an API key; set \"api_key\", or add the page's host to \"allowed_hosts\" in the config"
        );
        conn.json(403, &told(voice(&conn.request), "forbidden", &why, None, None), &[])?;
        return Ok(true);
    }
    let form = below_files(conn.request.path()).is_some() || (!access.models.others.is_empty() && sends_form(&conn.request));
    if conn.request.method == "POST" && !form && !sends_json(&conn.request) {
        conn.json(415, &told(voice(&conn.request), "invalid_request_error", "send application/json", None, None), &[])?;
        return Ok(true);
    }
    Ok(false)
}

fn post(conn: &mut Conn, access: &Access, answer: Answer) -> io::Result<()> {
    if !authorized(conn, access)? {
        return Ok(());
    }
    let path = conn.request.path().to_owned();
    if path.starts_with("/v1/") && foreign_page(conn, access)? {
        return Ok(());
    }
    if below_files(&path) == Some("") {
        return match conn.form() {
            Ok(fields) => answer(conn, Call::Files(FileCall::Add(fields))),
            Err(e) => {
                let path = voice(&conn.request).to_owned();
                refused(conn, &path, e)
            }
        };
    }
    let read = conn.body();
    if path == "/settings" {
        return match read {
            Ok(body) => settings(conn, &body, answer),
            Err(e) => refused(conn, "", e),
        };
    }
    let body = match read {
        Ok(body) => Bytes::from(body),
        Err(e) => return refused(conn, &path, e),
    };
    // another model's request may be a form (a recording to transcribe), which names its model in a field
    if path.starts_with("/v1/") && !access.models.others.is_empty() && sends_form(&conn.request) {
        let to = conn.fields(body.clone()).and_then(|fields| {
            let named = fields.iter().find(|f| f.name == "model").map(|f| String::from_utf8_lossy(&f.value).into_owned().into());
            access.models.of(named.as_ref())
        });
        return match to {
            Ok(Some(to)) => pass_on(conn, &path, to, body),
            Ok(None) => refused(conn, &path, Error::Body(415, format!("{:?} takes no forms: send application/json", access.models.own))),
            Err(e) => refused(conn, &path, e),
        };
    }
    let req = match body_of(&body) {
        Ok(req) => req,
        Err(e) => return refused(conn, &path, e),
    };
    let to = if path.starts_with("/v1/") { access.models.of(req.get("model")) } else { Ok(None) };
    if let Ok(Some(to)) = to {
        return pass_on(conn, &path, to, body);
    }
    if path.starts_with("/v1/responses/") {
        // retrieve, delete, cancel, compact: nothing is stored
        let why = "this server keeps no responses (stateless); send the whole conversation to POST /v1/responses";
        return conn.json(404, &responses_error(why, None, Some("not_found")), &[]);
    }
    if let Err(e) = to {
        return refused(conn, &path, e);
    }
    let known = MESSAGES.iter().chain(&[(CHAT, CHAT), (RESPONSES, RESPONSES)]).find(|(p, _)| *p == path);
    match known {
        Some((_, path)) => answer(conn, Call::Post(path, req)),
        None => not_found(conn),
    }
}

/// The request goes to the server of the model it names, and that server's answer back.
fn pass_on(conn: &mut Conn, path: &str, to: &Upstream, body: Bytes) -> io::Result<()> {
    let target = conn.request.target.clone();
    // a doubled /v1 is this server's own leniency
    let target = if is_messages(path) { target.strip_prefix("/v1").filter(|t| t.starts_with("/v1/")).unwrap_or(&target) } else { &target };
    match conn.relay(to, target, body) {
        Err(e @ Error::Upstream(..)) => {
            say(&format!("[sfnx] {e}"));
            if conn.answered { Err(io::Error::other(e)) } else { refused(conn, path, e) }
        }
        Err(e) => refused(conn, path, e),
        Ok(()) => Ok(()),
    }
}

fn delete(conn: &mut Conn, access: &Access, answer: Answer) -> io::Result<()> {
    if !authorized(conn, access)? || foreign_page(conn, access)? {
        return Ok(());
    }
    let id = below_files(conn.request.path()).unwrap_or("").to_owned();
    answer(conn, Call::Files(FileCall::Delete(id)))
}

/// The body as a JSON object; an empty one is {}.
fn body_of(body: &[u8]) -> Result<J> {
    let text = decode(body).map_err(Error::Invalid)?;
    let req = json::loads_unique(if body.is_empty() { "{}" } else { text }).map_err(Error::Invalid)?;
    if req.map().is_none() {
        return Err(Error::invalid("send a JSON object"));
    }
    Ok(req)
}

/// A JSON body: UTF-8, as RFC 8259 has it.
fn decode(b: &[u8]) -> std::result::Result<&str, String> {
    std::str::from_utf8(b.strip_prefix(b"\xef\xbb\xbf").unwrap_or(b)).map_err(|e| format!("the request body is not UTF-8 text: {e}"))
}

/// They change what every client gets, so only the app's own page may set them: JSON, which no form or "simple" cross-site
/// request can send without a preflight this server never grants, and no foreign Origin.
fn settings(conn: &mut Conn, body: &[u8], answer: Answer) -> io::Result<()> {
    if !sends_json(&conn.request) {
        return conn.json(415, &message("send application/json"), &[]);
    }
    if foreign_origin(&conn.request) {
        return conn.json(403, &message("settings can be changed only from this server's own page"), &[]);
    }
    let bad = |e: &str| error_body("invalid_request_error", e);
    let text = match decode(body).and_then(|t| if body.is_empty() { Ok(J::Null) } else { json::loads(t) }) {
        Ok(t) => t,
        Err(e) => return conn.json(400, &bad(&e), &[]),
    };
    let Some(defaults) = text.get("defaults") else {
        return conn.json(400, &bad("the body must be {\"defaults\": {...}} to set them, or {\"defaults\": null} to clear them"), &[]);
    };
    match clean_shared(defaults) {
        Ok(d) => answer(conn, Call::Settings(d)),
        Err(e) => conn.json(400, &bad(&e), &[]),
    }
}

// ---------------------------------------------------------------------------------------------- how failures are told

fn responses_error(message: &str, param: Option<&str>, code: Option<&str>) -> J {
    responses::error_body(message, "invalid_request_error", param, code)
}

fn is_messages(path: &str) -> bool {
    MESSAGES.iter().any(|(p, _)| *p == path)
}

/// An error's body in the shape of the path's API. `kind`: OpenAI's word for it.
fn told(path: &str, kind: &str, text: &str, param: Option<&str>, code: Option<&str>) -> J {
    if !is_messages(path) {
        return responses::error_body(text, kind, param, code);
    }
    let kind = match kind {
        "server_error" => "api_error",
        "forbidden" => "permission_error",
        kind => kind,
    };
    let mut body = error_body(kind, text);
    if let J::Map(m) = &mut body {
        m.insert(0, ("type".to_owned(), "error".into()));
    }
    body
}

/// The status and body of a failure before the answer began, and the Retry-After. None: there is no client to tell.
fn failure(path: &str, e: &Error) -> Option<(u16, J, Option<u32>)> {
    let text = if is_messages(path) { e.named() } else { e.to_string() };
    let bad = |param: Option<&str>, code: Option<&str>| told(path, "invalid_request_error", &text, param, code);
    let server = |m: &str| told(path, "server_error", m, None, None);
    Some(match e {
        Error::Param { param, code, .. } => (400, bad(param.as_deref(), code.as_deref()), None),
        Error::Invalid(_) | Error::EngineRefused(_) => (400, bad(None, None), None),
        Error::NoModel(_) if is_messages(path) => (404, told(path, "not_found_error", &text, None, None), None),
        Error::NoModel(_) => (404, bad(Some("model"), Some("model_not_found")), None),
        Error::Upstream(status, _) => (*status, server(&text), None),
        Error::Body(status, _) => (*status, bad(None, None), None),
        Error::NoFile { .. } if is_messages(path) => (404, told(path, "not_found_error", &text, None, None), None),
        Error::NoFile { at, .. } => {
            // in a request for an answer it is a field that is wrong, not the address
            let status = if path == CHAT || path == RESPONSES { 400 } else { 404 };
            (status, bad(at.as_deref(), Some("file_not_found")), None)
        }
        Error::Structured(_) => {
            const KIND: &str = "structured_output_failed";
            (502, told(path, KIND, &text, None, Some(KIND)), None)
        }
        Error::Busy(_, after) if is_messages(path) => (503, told(path, "overloaded_error", &text, None, None), after.filter(|s| *s > 0)),
        Error::Busy(_, after) => (503, server(&text), after.filter(|s| *s > 0)),
        Error::EngineStarting(_) | Error::EngineStuck(_) => (503, server(&text), None),
        Error::EngineDied(_) => (503, server(&format!("{text}; the next request restarts it")), None),
        Error::SlotLost(_) => (500, server(&text), None),
        Error::ClientGone => return None,
    })
}

fn refused(conn: &mut Conn, path: &str, e: Error) -> io::Result<()> {
    let Some((status, body, after)) = failure(path, &e) else { return Ok(()) };
    if matches!(e, Error::Invalid(_) | Error::Param { .. } | Error::NoFile { .. } | Error::NoModel(_) | Error::EngineRefused(_)) {
        say(&format!("[sfnx] {status} invalid request: {}", e.named()));
    }
    let retry: Vec<(&str, String)> = after.iter().map(|s| ("Retry-After", s.to_string())).collect();
    conn.json(status, &body, &retry)
}

#[derive(Clone, Copy, PartialEq, Debug)]
enum Api {
    OpenAi,
    Anthropic,
    Responses,
}

impl Api {
    /// One event of the stream, as it goes out.
    fn frame(self, e: &J) -> String {
        match self {
            Api::OpenAi => format!("data: {}\n\n", json::dumps(e)),
            _ => format!("event: {}\ndata: {}\n\n", e.get("type").and_then(J::str).unwrap_or(""), json::dumps(e)),
        }
    }

    /// What the monitor keeps of an event: the output, the reasoning, the usage and the timings.
    fn seen(self, e: &J) -> (&str, &str, Option<&J>, Option<&J>) {
        fn text<'a>(v: Option<&'a J>, key: &str) -> &'a str {
            v.and_then(|v| v.get(key)).and_then(J::str).unwrap_or("")
        }
        match self {
            Api::OpenAi => {
                let delta = e.get("choices").and_then(J::list).and_then(|c| c.first()?.get("delta"));
                (text(delta, "content"), text(delta, "reasoning_content"), e.get("usage"), e.get("timings"))
            }
            Api::Anthropic => (text(e.get("delta"), "text"), text(e.get("delta"), "thinking"), e.get("usage"), None),
            Api::Responses => {
                let of = |kind: &str| if text(Some(e), "type") == kind { text(Some(e), "delta") } else { "" };
                let usage = e.get("response").and_then(|r| r.get("usage"));
                (of("response.output_text.delta"), of("response.reasoning_text.delta"), usage, None)
            }
        }
    }

    /// How a failure ends a stream that has begun: the monitor's error and the last piece. None: the client has left.
    fn broken(self, e: &Error) -> Option<(J, String)> {
        let text = match e {
            Error::EngineDied(m) => format!("{m}; the next request restarts it"),
            Error::ClientGone => return None,
            e => e.to_string(),
        };
        let err = match (self, e) {
            (Api::Anthropic, _) => error_body("api_error", &text),
            (_, Error::Structured(_)) => failure(CHAT, e)?.1,
            _ => told(CHAT, "server_error", &text, None, None),
        };
        let noted = err.get("error").cloned().unwrap_or_default();
        let piece = if self == Api::Anthropic {
            format!("event: error\ndata: {}\n\n", json::dumps(&J::obj([("type", "error".into()), ("error", noted.clone())])))
        } else {
            format!("data: {}\n\ndata: [DONE]\n\n", json::dumps(&err))
        };
        Some((noted, piece))
    }
}

/// Why a generation request has no whole answer.
#[derive(Debug)]
enum Stop {
    Failed(Error),
    /// The client left.
    Gone,
}

impl From<Error> for Stop {
    fn from(e: Error) -> Stop {
        if matches!(e, Error::ClientGone) { Stop::Gone } else { Stop::Failed(e) }
    }
}

impl From<io::Error> for Stop {
    fn from(_: io::Error) -> Stop {
        Stop::Gone
    }
}

type Sink<'a> = &'a mut dyn FnMut(Out) -> Flow;

/// Every item of a reply in order: the ones before it starts, then each step's; None for a keep-alive, which is what a
/// ping without news gives, and a J::Null among the news. With each, whether an event of the model's made it.
fn items(
    start: Vec<J>,
    push: &mut dyn FnMut(&Out) -> Result<Vec<J>>,
    run: impl FnOnce(Sink) -> Result<()>,
    item: &mut dyn FnMut(Option<J>, bool) -> Flow,
) -> Result<()> {
    for j in start {
        if item(Some(j), false) == Flow::Stop {
            return Ok(());
        }
    }
    let mut failed = None;
    let ran = run(&mut |out| match push(&out) {
        Ok(new) if new.is_empty() && matches!(out, Out::Ping) => item(None, false),
        Ok(new) => {
            for j in new {
                if item(Some(j).filter(|j| !j.is_null()), matches!(out, Out::Event(_))) == Flow::Stop {
                    return Flow::Stop;
                }
            }
            Flow::Go
        }
        Err(e) => {
            failed = Some(e);
            Flow::Stop
        }
    });
    failed.map_or(ran, Err)
}

/// Sends a reply's items as they come. A write that fails cancels the request and ends in Stop::Gone.
fn stream(
    conn: &mut Conn,
    api: Api,
    cancel: &Cancel,
    start: Vec<J>,
    push: &mut dyn FnMut(&Out) -> Result<Vec<J>>,
    run: impl FnOnce(Sink) -> Result<()>,
    seen: &dyn Fn(&J),
) -> std::result::Result<(), Stop> {
    conn.start_events()?;
    let mut lost = false;
    let ran = items(start, push, run, &mut |item, event| {
        let piece = match &item {
            Some(j) => {
                seen(j);
                // a checked answer is held back and goes out with the end
                let (output, reasoning, ..) = api.seen(j);
                if event || !output.is_empty() || !reasoning.is_empty() {
                    conn.output_next();
                }
                api.frame(j)
            }
            None => ": keep-alive\n\n".to_owned(), // a comment: clients ignore it
        };
        if conn.send(piece).is_ok() {
            return Flow::Go;
        }
        lost = true;
        cancel.set();
        Flow::Stop
    });
    if lost {
        return Err(Stop::Gone);
    }
    Ok(ran?)
}

// ---------------------------------------------------------------------------------------------- the model's part

struct Front {
    svc: Arc<Service>,
    noted: Noted,
    models: Arc<Models>,
}

/// The hosted tools already said to be left out: once per tool, not per request.
#[derive(Default)]
struct Noted(Mutex<HashSet<String>>);

impl Noted {
    fn skipped(&self, path: &str, tools: &[String]) {
        let mut noted = self.0.lock().unwrap_or_else(PoisonError::into_inner);
        let new: BTreeSet<&str> = tools.iter().filter(|t| noted.insert((*t).clone())).map(String::as_str).collect();
        if !new.is_empty() {
            say(&format!("[sfnx] {path}: left out the hosted tools {} (this server cannot run them)", new.into_iter().collect::<Vec<_>>().join(", ")));
        }
    }
}

/// An Anthropic request with its thinking.budget_tokens under the name every API's budget has.
fn with_budget(mut req: J) -> Result<J> {
    if let Some(n) = anthropic_budget(&req)?.filter(|_| OWN_BUDGETS.iter().all(|k| given(&req, k).is_none())) {
        req.set("reasoning_budget_tokens", J::Int(n));
    }
    Ok(req)
}

/// A page of another origin must not have a file on this machine read as a picture: data: and http(s) ones are its own to
/// send.
fn no_local_images(r: &Request, messages: &[J], field: &str) -> Result<()> {
    let own = |p: &Picture| match p {
        Picture::Source(src) => ["data:", "http://", "https://"].iter().any(|p| src.starts_with(p)),
        Picture::Uploaded { .. } => true,
    };
    if foreign_origin(r) && !images_of(messages).iter().all(own) {
        return Err(refuse(field, "a web page of another origin cannot have a file on this machine read as an image: send it as a data: URL"));
    }
    Ok(())
}

/// A failure to read the prompt, as one of the field that holds the conversation.
fn about(e: Error, field: &str) -> Error {
    match e {
        Error::Invalid(message) => refuse(field, message),
        Error::Param { message, param: None, code } => Error::Param { message, param: Some(field.to_owned()), code },
        e => e,
    }
}

/// STRATA_DEBUG: a line per request.
struct Debug(Option<(String, String)>);

impl Debug {
    fn new(api: &str, req: &J, messages: &[J], tools: &J) -> Debug {
        if std::env::var_os("STRATA_DEBUG").is_none_or(|v| v.is_empty()) {
            return Debug(None);
        }
        let get = |k: &str| json::dumps(req.get(k).unwrap_or(&J::Null));
        let last = messages.last();
        let body = match last.and_then(|m| m.get("content")) {
            Some(J::Str(s)) => s.clone(),
            Some(J::List(l)) => l.iter().filter(|p| p.map().is_some()).map(|p| p.get("text").and_then(J::str).unwrap_or("")).collect::<Vec<_>>().join(" "),
            _ => String::new(),
        };
        let preview = body.chars().take(80).collect::<String>().replace('\n', " ");
        Debug(Some((
            format!(
                "[sfnx] req {api}: msgs={} tools={} max_tokens_raw={}/{}",
                messages.len(),
                tools.list().map_or(0, <[J]>::len),
                get("max_tokens"),
                get("max_completion_tokens")
            ),
            format!(
                "stream={} prompt_tokens=",
                req.get("stream").is_some_and(J::truthy)
            ) + "{}" + &format!(" last={}:{preview:?}", last.and_then(|m| m.get("role")).and_then(J::str).unwrap_or("")),
        )))
    }

    fn say(self, plan: &Plan) {
        if let Some((head, tail)) = self.0 {
            let tail = tail.replacen("{}", &plan.ids.len().to_string(), 1);
            say(&format!("{head} max_new={} thinking={} {tail}", plan.max_new, plan.thinking));
        }
    }
}

/// A request's connection and its monitor record.
struct Asked<'a> {
    conn: &'a mut Conn,
    svc: &'a Service,
    record: Option<&'a str>,
}

impl Asked<'_> {
    fn note(&self, fields: Vec<(&str, J)>) {
        if let Some(r) = self.record {
            self.svc.note_record(r, fields);
        }
    }

    fn note_body(&self, status: u16, body: &J) {
        if self.record.is_none() {
            return;
        }
        let mut fields = vec![("http_status", J::from(status)), ("response", body.clone())];
        fields.extend(["error", "usage", "timings"].iter().filter_map(|k| Some((*k, body.get(k)?.clone()))));
        self.note(fields);
    }

    fn json(&mut self, status: u16, body: &J) -> std::result::Result<(), Stop> {
        self.note_body(status, body);
        Ok(self.conn.json(status, body, &[])?)
    }

    /// Keeps what the monitor shows of an event.
    fn seen(svc: &Service, record: Option<&str>, api: Api, e: &J) {
        let Some(r) = record else { return };
        let (output, reasoning, usage, timings) = api.seen(e);
        for (field, text) in [("output", output), ("reasoning", reasoning)] {
            if !text.is_empty() {
                svc.append_record(r, field, text);
            }
        }
        let fields = [("usage", usage), ("timings", timings)].into_iter().filter_map(|(k, v)| Some((k, v.filter(|v| v.truthy())?.clone())));
        let fields: Vec<_> = fields.collect();
        if !fields.is_empty() {
            svc.note_record(r, fields);
        }
    }

    /// Runs a plan and sends the reply, whole or as a stream.
    fn reply(
        &mut self,
        api: Api,
        streamed: bool,
        plan: Plan,
        cancel: &Cancel,
        start: Vec<J>,
        push: &mut dyn FnMut(&Out) -> Result<Vec<J>>,
        collect: fn(&[J]) -> J,
    ) -> std::result::Result<(), Stop> {
        let (svc, record) = (self.svc, self.record);
        let run = |sink: Sink| svc.run(plan, cancel, record, api != Api::Responses, sink);
        let seen = |e: &J| Asked::seen(svc, record, api, e);
        if streamed {
            self.note(vec![("http_status", 200.into())]);
            return stream(self.conn, api, cancel, start, push, run, &seen);
        }
        let mut all = vec![];
        items(start, push, run, &mut |item, _| {
            if let Some(j) = item {
                seen(&j);
                all.push(j);
            }
            Flow::Go
        })?;
        self.conn.output_next();
        self.json(200, &collect(&all))
    }

    /// The end of a chat or messages stream: its last piece, or how it failed.
    fn close(&mut self, api: Api, ran: std::result::Result<(), Stop>) -> std::result::Result<(), Stop> {
        let last = match ran {
            Ok(()) if api == Api::OpenAi => "data: [DONE]\n\n".to_owned(),
            Ok(()) => String::new(),
            Err(Stop::Failed(e)) => {
                let Some((err, piece)) = api.broken(&e) else { return Err(e.into()) };
                self.note(vec![("error", err)]);
                piece
            }
            Err(gone) => return Err(gone),
        };
        if !last.is_empty() {
            self.conn.send(last)?;
        }
        Ok(self.conn.end()?)
    }

    /// What the choice asks of the reply; one of "none" takes the tools away.
    fn calls(&self, chat: &mut Chat, choice: &Choice, single: bool) -> Result<Calls> {
        if *choice == Choice::None {
            chat.without_tools();
        }
        Ok(Calls { force: self.svc.parts.profile.forced_call(choice, &chat.callable())?, single })
    }

    fn chat(&mut self, req: J) -> std::result::Result<(), Stop> {
        let (svc, record) = (self.svc, self.record);
        let req = svc.with_shared(req, false);
        let mut chat = openai_to_messages(&req)?;
        no_local_images(&self.conn.request, &chat.messages, "messages")?;
        let calls = self.calls(&mut chat, &chat_choice(&req)?, flag(&req, "parallel_tool_calls", "")? == Some(false))?;
        let (messages, validator) = prepare_format(req.get("response_format"), std::mem::take(&mut chat.messages), false).map_err(|e| about(e, "response_format"))?;
        chat.messages = messages;
        if validator.is_some() && chat.tools.truthy() {
            return Err(refuse("response_format", "structured response_format with tools is not supported").into());
        }
        let max_new = token_limit(&req, &["max_completion_tokens", "max_tokens"])?;
        let streamed = flag(&req, "stream", "")? == Some(true);
        let options = object(&req, "stream_options", "")?;
        let tell_usage = options.map(|o| flag(o, "include_usage", "stream_options")).transpose()?.flatten() == Some(true);
        let req = svc.check_request(req)?;
        svc.load(self.record)?;
        let cancel = Cancel::default();
        self.conn.watch(&cancel);
        let debug = Debug::new("openai", &req, &chat.messages, &chat.tools);
        let plan = svc.prepare(chat, req, max_new, calls, &cancel).map_err(|e| about(e, "messages"))?;
        debug.say(&plan);
        let mut out = openai::Stream::new(&svc.parts.model, plan.ids.len(), validator, tell_usage || !streamed);
        let start = out.start();
        let mut push = |o: &Out| {
            let new = out.push(o);
            if let (Out::Done(Done { timings, .. }), Some(r)) = (o, record) {
                svc.note_record(r, vec![("usage", out.usage().clone()), ("timings", timings.clone())]);
            }
            new.map(|new| if new.is_empty() && out.keep_alive_due() { vec![J::Null] } else { new })
        };
        let ran = self.reply(Api::OpenAi, streamed, plan, &cancel, start, &mut push, openai::collect);
        if streamed { self.close(Api::OpenAi, ran) } else { ran }
    }

    /// An Anthropic request read and checked, as both of its endpoints take it.
    fn anthropic(&self, req: J) -> Result<(J, Chat, Calls)> {
        let req = self.svc.with_shared(req, true);
        let mut chat = anthropic_to_messages(&req, self.svc.parts.settings.anthropic_think_unasked)?;
        no_local_images(&self.conn.request, &chat.messages, "messages")?;
        let (choice, single) = anthropic_choice(&req)?;
        let calls = self.calls(&mut chat, &choice, single)?;
        Ok((self.svc.check_request(with_budget(req)?)?, chat, calls))
    }

    fn messages(&mut self, req: J, noted: &Noted) -> std::result::Result<(), Stop> {
        let svc = self.svc;
        let (req, chat, calls) = self.anthropic(req)?;
        noted.skipped("/v1/messages", &chat.skipped);
        let max_new = token_limit(&req, &["max_tokens"])?;
        let streamed = flag(&req, "stream", "")? == Some(true);
        svc.load(self.record)?;
        let cancel = Cancel::default();
        self.conn.watch(&cancel);
        let debug = Debug::new("anthropic", &req, &chat.messages, &chat.tools);
        let plan = svc.prepare(chat, req, max_new, calls, &cancel).map_err(|e| about(e, "messages"))?;
        debug.say(&plan);
        let mut out = anthropic::Stream::new(&svc.parts.model, plan.ids.len());
        let start = out.start();
        let ran = self.reply(Api::Anthropic, streamed, plan, &cancel, start, &mut |o| Ok(out.push(o)), anthropic::collect);
        if streamed { self.close(Api::Anthropic, ran) } else { ran }
    }

    fn count_tokens(&mut self, req: J) -> std::result::Result<(), Stop> {
        let (_, chat, _) = self.anthropic(req)?;
        let cancel = Cancel::default();
        if !images_of(&chat.messages).is_empty() {
            // a picture's size in tokens is the encoder's to say
            self.svc.load(None)?;
            self.conn.watch(&cancel);
        }
        let n = self.svc.count_tokens(chat, &cancel).map_err(|e| about(e, "messages"))?;
        self.json(200, &J::obj([("input_tokens", n.into())]))
    }

    /// The request read, its prompt planned, and what turns the reply into events.
    fn plan_response(&mut self, req: &J, cancel: &Cancel, noted: &Noted) -> Result<(Plan, responses::Assembler)> {
        let svc = self.svc;
        let shared = svc.shared();
        let effort = shared.get("reasoning_effort").and_then(J::str).or(svc.parts.settings.reasoning_effort.as_deref());
        let max_tokens = shared.get("max_tokens").and_then(|n| if let J::Int(n) = n { Some(*n) } else { None });
        let mut r = responses::read(req, effort, max_tokens)?;
        no_local_images(&self.conn.request, &r.chat.messages, "input")?;
        noted.skipped("/v1/responses", &r.chat.skipped);
        let calls = self.calls(&mut r.chat, &responses_choice(req)?, flag(req, "parallel_tool_calls", "")? == Some(false))?;
        r.req = svc.check_request(std::mem::take(&mut r.req))?;
        let max_new = token_limit(&r.req, &["max_output_tokens"])?;
        svc.load(self.record)?;
        let debug = Debug::new("responses", &r.req, &r.chat.messages, &r.chat.tools);
        let plan = svc.prepare(r.chat.clone(), r.req.clone(), max_new, calls, cancel).map_err(|e| about(e, "input"))?;
        debug.say(&plan);
        let events = responses::Assembler::new(&r, &svc.parts.model, plan.ids.len());
        Ok((plan, events))
    }

    fn responses(&mut self, req: J, noted: &Noted) -> std::result::Result<(), Stop> {
        let streamed = flag(&req, "stream", "")? == Some(true);
        let cancel = Cancel::default();
        self.conn.watch(&cancel);
        let server = |m: &str, code: &str| responses::error_body(m, "server_error", None, Some(code));
        let (plan, mut asm) = match self.plan_response(&req, &cancel, noted) {
            Ok(p) => p,
            Err(e @ (Error::Busy(..) | Error::EngineStarting(_) | Error::EngineStuck(_) | Error::EngineDied(_))) => {
                return self.json(503, &server(&e.to_string(), "server_error"));
            }
            Err(e) => return Err(e.into()),
        };
        let start = asm.start();
        let mut last = Instant::now();
        let mut push = |out: &Out| {
            let new = match out {
                Out::Ping if last.elapsed() >= IN_PROGRESS => vec![asm.in_progress()],
                Out::Done(d) if d.finish == "cancel" || cancel.is_set() => return Err(Error::ClientGone),
                out => asm.push(out)?,
            };
            if !new.is_empty() {
                last = Instant::now();
            }
            Ok(new)
        };
        let ran = self.reply(Api::Responses, streamed, plan, &cancel, start, &mut push, responses::collect);
        let (text, code, status) = match &ran {
            Err(Stop::Failed(e)) => match e {
                Error::Busy(..) | Error::EngineStarting(_) | Error::EngineStuck(_) if !streamed => return ran,
                Error::EngineDied(m) => (format!("{m}; the next request restarts it"), "server_error", 503),
                Error::Structured(m) => (m.clone(), "structured_output_failed", 502),
                e => (e.to_string(), "server_error", 500),
            },
            Ok(()) if streamed => return Ok(self.conn.end()?),
            _ => return ran,
        };
        if !streamed {
            return self.json(status, &server(&text, code));
        }
        let e = asm.failed(&text, code);
        self.note(vec![("error", e.get("response").and_then(|r| r.get("error")).cloned().unwrap_or_default())]);
        self.conn.send(Api::Responses.frame(&e))?;
        Ok(self.conn.end()?)
    }
}

impl Front {
    fn answer(&self, conn: &mut Conn, call: Call) -> io::Result<()> {
        match call {
            Call::Get(path) => self.get(conn, path),
            Call::Settings(shared) => {
                let on = shared.truthy();
                self.svc.set_shared(shared.clone());
                say(&if on { format!("[sfnx] other apps now use the Chat settings: {}", pairs(&shared)) } else { "[sfnx] other apps use their own settings again".into() });
                conn.json(200, &shared_body(shared), &[])
            }
            Call::Post(path, req) => self.post(conn, path, req),
            Call::Files(call) => answer_files(conn, self.svc.parts.files.as_ref(), call),
        }
    }

    fn get(&self, conn: &mut Conn, path: &str) -> io::Result<()> {
        let svc = &self.svc;
        let body = match path {
            "/health" | "/api/health" => svc.health(),
            "/metrics" => svc.metrics(conn.request.target.contains("requests=all")),
            "/settings" => shared_body(svc.shared()),
            "/status" => svc.status(),
            "/v1/models" | "/models" => listed(svc.models(), &self.models),
            "/slots" => svc.slots(),
            "/v1/status" => svc.v1_status(),
            "/api/requests" => match svc.request_records(conn.request.query("id").as_deref().filter(|id| !id.is_empty())) {
                Some(records) => records,
                None => return conn.json(404, &message("request no longer retained"), &[]),
            },
            "/props" => {
                if conn.request.query("model").is_some_and(|m| m != svc.parts.model) {
                    return conn.json(404, &message("model not found"), &[]);
                }
                if !svc.parts.engine.alive() {
                    return conn.json(503, &message("the engine is not running"), &[]);
                }
                svc.props()
            }
            _ => return not_found(conn),
        };
        conn.json(200, &body, &[])
    }

    fn post(&self, conn: &mut Conn, path: &str, req: J) -> io::Result<()> {
        let record = if path == "/v1/messages/count_tokens" { None } else { self.svc.begin_record(path, &req, conn.arrived()) };
        let mut asked = Asked { conn, svc: &self.svc, record: record.as_deref() };
        let ran = catch_unwind(AssertUnwindSafe(|| {
            let done = match path {
                CHAT => asked.chat(req),
                RESPONSES => asked.responses(req, &self.noted),
                "/v1/messages" => asked.messages(req, &self.noted),
                _ => asked.count_tokens(req),
            };
            match done {
                Ok(()) => {}
                Err(Stop::Gone) => asked.note(vec![("outcome", "disconnected".into())]),
                Err(Stop::Failed(e)) => {
                    if let Some((status, body, _)) = failure(path, &e) {
                        asked.note_body(status, &body);
                    }
                    let _ = refused(asked.conn, path, e);
                }
            }
        }));
        if ran.is_err() {
            asked.note(vec![("error", J::obj([("type", "server_error".into()), ("message", "the server failed on this request".into())]))]);
        }
        if let Some(r) = &record {
            self.svc.end_record(r, asked.conn.output_left());
        }
        // the connection's own handler tells the client
        ran.or_else(|panic| resume_unwind(panic))
    }
}

/// GET /v1/models with the other servers' models after the engine's own.
fn listed(mut own: J, models: &Models) -> J {
    let others = models.others.iter().map(|u| J::obj([("id", u.model.as_str().into()), ("object", "model".into())]));
    let data = own.get("data").and_then(J::list).unwrap_or_default().iter().cloned().chain(others).collect();
    own.set("data", J::List(data));
    own
}

/// An uploaded file as the API of the request describes it.
fn described(f: &Stored, anthropic: bool) -> J {
    if anthropic {
        return J::obj([
            ("id", f.id.as_str().into()),
            ("type", "file".into()),
            ("filename", f.name.as_str().into()),
            ("mime_type", f.mime.as_str().into()),
            ("size_bytes", f.bytes.into()),
            ("created_at", utc(f.created / 1000).into()),
            ("downloadable", false.into()),
            ("expires_at", utc(f.expires()).into()),
        ]);
    }
    J::obj([
        ("id", f.id.as_str().into()),
        ("object", "file".into()),
        ("bytes", f.bytes.into()),
        ("created_at", (f.created / 1000).into()),
        ("expires_at", f.expires().into()),
        ("filename", f.name.as_str().into()),
        ("purpose", f.purpose.as_str().into()),
        ("status", "processed".into()),
    ])
}

/// Seconds since 1970 as RFC 3339 has them.
fn utc(t: u64) -> String {
    // the civil calendar in years that start in March, 400 of them at a time
    let (days, s) = (t / 86400 + 719_468, t % 86400);
    let (era, day) = (days / 146_097, days % 146_097);
    let year = (day - day / 1460 + day / 36_524 - day / 146_096) / 365;
    let of_year = day - (365 * year + year / 4 - year / 100);
    let m = (5 * of_year + 2) / 153;
    let (d, month) = (of_year - (153 * m + 2) / 5 + 1, if m < 10 { m + 3 } else { m - 9 });
    let year = year + era * 400 + u64::from(month <= 2);
    format!("{year:04}-{month:02}-{d:02}T{:02}:{:02}:{:02}Z", s / 3600, s / 60 % 60, s % 60)
}

fn answer_files(conn: &mut Conn, files: Option<&Files>, call: FileCall) -> io::Result<()> {
    let files = files.ok_or_else(|| Error::Body(404, NO_UPLOADS.into()));
    match files.and_then(|files| about_files(files, &conn.request, call)) {
        Ok(body) => conn.json(200, &body, &[]),
        Err(e) => {
            let path = voice(&conn.request).to_owned();
            refused(conn, &path, e)
        }
    }
}

fn about_files(files: &Files, r: &Request, call: FileCall) -> Result<J> {
    let anthropic = anthropic_files(r);
    let none = |id: String| Error::NoFile { id, at: None };
    match call {
        FileCall::Add(fields) => {
            let up = Upload::read(fields, anthropic)?;
            Ok(described(&*files.add(&up.name, &up.purpose, &up.data, up.lasts)?, anthropic))
        }
        FileCall::List => list_files(files, r, anthropic),
        FileCall::One(path) => match path.strip_suffix("/content") {
            Some(id) if files.get(id).is_some() => Err(Error::invalid("uploaded files cannot be downloaded")),
            id => {
                let id = id.unwrap_or(&path);
                files.get(id).map(|f| described(&f, anthropic)).ok_or_else(|| none(id.to_owned()))
            }
        },
        FileCall::Delete(id) => {
            if !files.delete(&id)? {
                return Err(none(id));
            }
            Ok(if anthropic {
                J::obj([("id", id.into()), ("type", "file_deleted".into())])
            } else {
                J::obj([("id", id.into()), ("object", "file".into()), ("deleted", true.into())])
            })
        }
    }
}

/// A page of the files, newest first, with the cursors of both APIs: OpenAI's `after`, Anthropic's `page` and the
/// `after_id` of its SDKs' beta.files.
fn list_files(files: &Files, r: &Request, anthropic: bool) -> Result<J> {
    let beta = r.query("after_id").is_some();
    let (usual, most, cursor) = match anthropic {
        true => (20, 1000, if beta { "after_id" } else { "page" }),
        false => (10_000, 10_000, "after"),
    };
    for key in ["ids[]", "before_id", "after_id", "page", "scope_id"] {
        if key != cursor && r.query(key).is_some() {
            return Err(unsupported(key, format!("{key} is not supported: limit and {cursor} are")));
        }
    }
    let limit = match r.query("limit") {
        None => usual,
        Some(n) => n.parse().ok().filter(|n| (1..=most).contains(n)).ok_or_else(|| refuse("limit", format!("limit must be 1 to {most}, not {n:?}")))?,
    };
    let mut all = files.list();
    if !anthropic {
        match r.query("order").as_deref() {
            None | Some("desc") => {}
            Some("asc") => all.reverse(),
            Some(o) => return Err(refuse("order", format!("order must be asc or desc, not {o:?}"))),
        }
        if let Some(p) = r.query("purpose") {
            all.retain(|f| f.purpose == p);
        }
    }
    if let Some(after) = r.query(cursor) {
        let id = if cursor == "page" { after.strip_prefix("page_").unwrap_or("") } else { &after };
        let at = all.iter().position(|f| f.id == id).ok_or_else(|| refuse(cursor, format!("{cursor} {after:?} names no file that is still here: start the list again")))?;
        all.drain(..=at);
    }
    let more = all.len() > limit;
    all.truncate(limit);
    let id = |f: Option<&Arc<Stored>>| J::from(f.map(|f| f.id.clone()));
    let data = J::List(all.iter().map(|f| described(f, anthropic)).collect());
    let ends = [("first_id", id(all.first())), ("last_id", id(all.last())), ("has_more", more.into())];
    let mut out = if anthropic {
        J::obj([("data", data), ("next_page", all.last().filter(|_| more).map(|f| format!("page_{}", f.id)).into())])
    } else {
        J::obj([("object", "list".into()), ("data", data)])
    };
    ends.into_iter().for_each(|(k, v)| out.set(k, v));
    Ok(out)
}

/// The fields of an upload.
struct Upload {
    name: String,
    data: hyper::body::Bytes,
    purpose: String,
    /// The seconds it may last at most.
    lasts: Option<u64>,
}

impl Upload {
    fn read(fields: Vec<Field>, anthropic: bool) -> Result<Upload> {
        let (seconds, most) = if anthropic { ("expires_in_seconds", 7_776_000) } else { ("expires_after[seconds]", 2_592_000) };
        let (mut file, mut purpose, mut lasts, mut anchor) = (None, None, None, None);
        let mut seen = HashSet::new();
        for f in fields {
            if !seen.insert(f.name.clone()) {
                return Err(refuse(&f.name, format!("the form has {:?} more than once", f.name)));
            }
            let text = || std::str::from_utf8(&f.value).map(str::to_owned).map_err(|_| refuse(&f.name, format!("{} is not UTF-8 text", f.name)));
            match f.name.as_str() {
                "file" => file = Some((f.file_name.unwrap_or_default(), f.value)),
                "purpose" if !anthropic => purpose = Some(text()?),
                "expires_after[anchor]" if !anthropic => anchor = Some(text()?),
                name if name == seconds => {
                    let n = text()?.parse().ok().filter(|n| (3600..=most).contains(n));
                    lasts = Some(n.ok_or_else(|| refuse(name, format!("{name} must be a whole number from 3600 to {most}")))?);
                }
                name if name.starts_with("expires_") => return Err(refuse(name, format!("{name} is not in this API: {seconds} is"))),
                _ => {}
            }
        }
        let (name, data) = file.ok_or_else(|| missing("file"))?;
        if anchor.as_deref().is_some_and(|a| a != "created_at") || (anchor.is_none() && lasts.is_some() && !anthropic) {
            return Err(refuse("expires_after[anchor]", "expires_after[anchor] must be created_at"));
        }
        if anchor.is_some() && lasts.is_none() {
            return Err(missing(seconds));
        }
        let purpose = match purpose {
            None if anthropic => "user_data".to_owned(),
            None => return Err(missing("purpose")),
            Some(p) if ["vision", "user_data"].contains(&p.as_str()) => p,
            Some(p) => return Err(refuse("purpose", format!("purpose must be vision or user_data, not {p:?}: this server keeps files only as pictures for the model"))),
        };
        Ok(Upload { name, data, purpose, lasts })
    }
}

fn shared_body(shared: J) -> J {
    J::obj([("shared", shared.truthy().into()), ("defaults", shared)])
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::http::{STACK, listen, tests::conns};
    use crate::service::Done;
    use std::io::{Read, Write};
    use std::net::TcpStream;

    fn access(keys: &[&str], allowed: &[&str]) -> Access {
        let own = |l: &[&str]| l.iter().map(|s| s.to_string()).collect::<Vec<_>>();
        Access { keys: own(keys), names: names_of("127.0.0.1", &own(allowed), Vec::new), allowed_hosts: own(allowed), monitor: true, models: Arc::default() }
    }

    /// A server that says which call came through, or fails as the request asks.
    fn start(access: Access) -> u16 {
        let l = listen("127.0.0.1", 0).unwrap();
        let port = l.local_addr().unwrap().port();
        let part: Part = Arc::new(|conn, call| match call {
            Call::Get(p) => conn.json(200, &J::obj([("get", p.into())]), &[]),
            Call::Settings(d) => conn.json(200, &shared_body(d), &[]),
            Call::Files(call) => answer_files(conn, None, call),
            Call::Post(p, req) => match req.get("fail").and_then(J::str) {
                Some("panic") => panic!("on\npurpose"),
                Some("late panic") => {
                    conn.start_events()?;
                    conn.send("data: 1\n\n")?;
                    panic!("after the start")
                }
                Some("busy") => refused(conn, p, Error::Busy("full".into(), Some(3))),
                _ => conn.json(200, &J::obj([("post", p.into()), ("req", req)]), &[]),
            },
        });
        std::thread::spawn(move || serve_with(l, access, part));
        port
    }

    /// The whole answer to one request.
    fn raw(port: u16, bytes: &[u8]) -> String {
        let mut c = TcpStream::connect(("127.0.0.1", port)).unwrap();
        c.write_all(bytes).unwrap();
        let mut out = vec![];
        c.read_to_end(&mut out).unwrap();
        String::from_utf8(out).unwrap()
    }

    fn ask(port: u16, method: &str, path: &str, headers: &[(&str, &str)], body: &str) -> (u16, J) {
        let mut h = String::new();
        if !headers.iter().any(|(k, _)| *k == "Host") {
            h = format!("Host: 127.0.0.1:{port}\r\n");
        }
        for (k, v) in headers {
            h += &format!("{k}: {v}\r\n");
        }
        let text = raw(port, format!("{method} {path} HTTP/1.1\r\n{h}Content-Length: {}\r\n\r\n{body}", body.len()).as_bytes());
        let (head, body) = text.split_once("\r\n\r\n").unwrap();
        (head.split(' ').nth(1).unwrap().parse().unwrap(), json::loads(body).unwrap_or(J::Str(body.into())))
    }

    const JSON: (&str, &str) = ("Content-Type", "application/json");
    const FORM: (&str, &str) = ("Content-Type", "multipart/form-data; boundary=XX");
    const CLAUDE: (&str, &str) = ("anthropic-version", "2026-10-21");

    /// A server with a folder for uploads, which goes with the guard.
    fn start_files(access: Access) -> (u16, impl Drop) {
        struct Folder(std::path::PathBuf);
        impl Drop for Folder {
            fn drop(&mut self) {
                let _ = std::fs::remove_dir_all(&self.0);
            }
        }
        let folder = Folder(std::env::temp_dir().join(format!("sfnx-upload-{}", crate::service::hex_id(12))));
        let files = Files::open(crate::files::Settings { dir: folder.0.clone(), max_bytes: 1 << 20, idle_s: 7200 }).unwrap();
        let l = listen("127.0.0.1", 0).unwrap();
        let port = l.local_addr().unwrap().port();
        let part: Part = Arc::new(move |conn, call| match call {
            Call::Files(call) => answer_files(conn, Some(&files), call),
            _ => conn.json(200, &J::Map(vec![]), &[]),
        });
        std::thread::spawn(move || serve_with(l, access, part));
        (port, folder)
    }

    fn form(fields: &[(&str, &str)]) -> String {
        let one = |(name, value): &(&str, &str)| {
            let file = if *name == "file" { "; filename=\"a \u{e9}.gif\"\r\nContent-Type: image/gif" } else { "" };
            format!("--XX\r\nContent-Disposition: form-data; name=\"{name}\"{file}\r\n\r\n{value}\r\n")
        };
        fields.iter().map(one).collect::<String>() + "--XX--\r\n"
    }

    const PICTURE: (&str, &str) = ("file", "GIF89a\r\n--X\r\n");

    #[test]
    fn times_are_told_as_rfc_3339() {
        for (t, want) in [(0, "1970-01-01T00:00:00Z"), (951_782_399, "2000-02-28T23:59:59Z"), (951_782_400, "2000-02-29T00:00:00Z"), (1_709_251_199, "2024-02-29T23:59:59Z"), (1_798_416_000, "2026-12-28T00:00:00Z"), (4_107_542_400, "2100-03-01T00:00:00Z")] {
            assert_eq!(utc(t), want);
        }
    }

    #[test]
    fn an_upload_in_openais_words() {
        let (port, _folder) = start_files(access(&[], &[]));
        let add = |more: &[(&str, &str)]| ask(port, "POST", "/v1/files", &[FORM], &form(&[&[PICTURE], more].concat()));
        let (code, f) = add(&[("purpose", "vision"), ("expires_after[anchor]", "created_at"), ("expires_after[seconds]", "3600")]);
        let get = |f: &J, k: &str| f.get(k).cloned().unwrap_or_else(|| panic!("no {k} in {}", json::dumps(f)));
        let number = |v: J| v.num().unwrap();
        assert_eq!((code, get(&f, "object"), get(&f, "bytes"), get(&f, "filename"), get(&f, "purpose"), get(&f, "status")), (200, "file".into(), J::Int(13), "a \u{e9}.gif".into(), "vision".into(), "processed".into()));
        assert_eq!(number(get(&f, "expires_at")) - number(get(&f, "created_at")), 3600.0);
        let id = get(&f, "id").str().unwrap().to_owned();
        assert_eq!(ask(port, "GET", &format!("/v1/files/{id}"), &[], ""), (200, f));
        assert_eq!(ask(port, "GET", &format!("/v1/files/{id}/content"), &[], "").0, 400);
        std::thread::sleep(Duration::from_millis(5));
        let last = get(&add(&[("purpose", "user_data"), ("extra", "is ignored")]).1, "id");
        let list = |query: &str| {
            let (code, l) = ask(port, "GET", &format!("/v1/files{query}"), &[], "");
            let ids: Vec<J> = l.get("data").and_then(J::list).unwrap_or(&[]).iter().map(|f| get(f, "id")).collect();
            (code, ids, l.get("has_more").cloned())
        };
        let (a, b) = (J::from(id.as_str()), last.clone());
        assert_eq!(list(""), (200, vec![b.clone(), a.clone()], Some(false.into())));
        assert_eq!(list("?limit=1"), (200, vec![b.clone()], Some(true.into())));
        assert_eq!(list(&format!("?after={}", last.str().unwrap())), (200, vec![a.clone()], Some(false.into())));
        assert_eq!(list("?order=asc&purpose=vision"), (200, vec![a], Some(false.into())));
        for bad in ["?limit=0", "?limit=x", "?order=up", "?after=file-1"] {
            assert_eq!(list(bad).0, 400, "{bad}");
        }
        assert_eq!(ask(port, "DELETE", &format!("/v1/files/{id}"), &[], "").1, json::loads(&format!(r#"{{"id": "{id}", "object": "file", "deleted": true}}"#)).unwrap());
        for (method, path) in [("DELETE", format!("/v1/files/{id}")), ("GET", format!("/v1/files/{id}")), ("GET", "/v1/files/..%2f.lock".into()), ("GET", "/v1/files/.lock".into())] {
            let (code, e) = ask(port, method, &path, &[], "");
            assert_eq!((code, get(&get(&e, "error"), "code")), (404, "file_not_found".into()), "{method} {path}");
        }
        for (more, param) in [
            (&[][..], "purpose"),
            (&[("purpose", "batch")], "purpose"),
            (&[("purpose", "vision"), ("purpose", "vision")], "purpose"),
            (&[("purpose", "vision"), ("expires_after[anchor]", "created_at"), ("expires_after[seconds]", "60")], "expires_after[seconds]"),
            (&[("purpose", "vision"), ("expires_after[anchor]", "created_at")], "expires_after[seconds]"),
            (&[("purpose", "vision"), ("expires_after[seconds]", "3600")], "expires_after[anchor]"),
            (&[("purpose", "vision"), ("expires_in_seconds", "3600")], "expires_in_seconds"),
        ] {
            let (code, e) = add(more);
            assert_eq!((code, get(&get(&e, "error"), "param")), (400, param.into()), "{more:?}");
        }
        let post = |kind: &str, body: &str| ask(port, "POST", "/v1/files", &[("Content-Type", kind)], body);
        assert_eq!(post(FORM.1, &form(&[("purpose", "vision")])).0, 400);
        assert_eq!(post(FORM.1, &form(&[("file", "%PDF-1.7"), ("purpose", "vision")])).0, 400);
        assert_eq!(post(FORM.1, form(&[PICTURE, ("purpose", "vision")]).trim_end_matches("--XX--\r\n")).0, 400);
        assert_eq!(post("application/json", "{}").0, 415);
        assert_eq!(ask(port, "DELETE", "/v1/files", &[], "").0, 405);
        assert_eq!(ask(port, "POST", &format!("/v1/files/{id}"), &[JSON], "{}").0, 404);
    }

    #[test]
    fn an_upload_in_anthropics_words() {
        let (port, _folder) = start_files(access(&[], &[]));
        let (code, f) = ask(port, "POST", "/v1/v1/files", &[FORM, CLAUDE], &form(&[PICTURE]));
        let id = f.get("id").and_then(J::str).unwrap().to_owned();
        let of = |k: &str| f.get(k).cloned();
        assert_eq!((code, of("type"), of("mime_type"), of("size_bytes")), (200, Some("file".into()), Some("image/gif".into()), Some(J::Int(13))));
        std::thread::sleep(Duration::from_millis(5));
        let (_, second) = ask(port, "POST", "/v1/files", &[FORM, CLAUDE], &form(&[PICTURE, ("expires_in_seconds", "7776000")]));
        // the longer life it asks for is not promised: it goes when it is not named
        for f in [&f, &second] {
            let at = f.get("expires_at").and_then(J::str).unwrap();
            let now = crate::monitor::unix_now() as u64;
            assert!((now + 7100..=now + 7200).any(|t| utc(t) == at), "{at}");
        }
        let (_, page) = ask(port, "GET", "/v1/files?limit=1", &[CLAUDE], "");
        assert_eq!(page.get("data"), Some(&J::List(vec![second])));
        let next = page.get("next_page").and_then(J::str).unwrap();
        let (_, page) = ask(port, "GET", &format!("/v1/files?page={next}"), &[CLAUDE], "");
        assert_eq!((page.get("data"), page.get("next_page")), (Some(&J::List(vec![f.clone()])), Some(&J::Null)));
        let last = next.trim_start_matches("page_");
        assert_eq!(ask(port, "GET", &format!("/v1/files?after_id={last}"), &[CLAUDE], "").1.get("data"), Some(&J::List(vec![f.clone()])));
        for bad in [format!("page={last}"), format!("page={next}&after_id={last}"), format!("before_id={last}"), format!("ids%5B%5D={last}")] {
            assert_eq!(ask(port, "GET", &format!("/v1/files?{bad}"), &[CLAUDE], "").0, 400, "{bad}");
        }
        assert_eq!(ask(port, "DELETE", &format!("/v1/files/{id}"), &[CLAUDE], "").1, json::loads(&format!(r#"{{"id": "{id}", "type": "file_deleted"}}"#)).unwrap());
        let (code, e) = ask(port, "GET", &format!("/v1/files/{id}"), &[CLAUDE], "");
        assert_eq!((code, e.get("type"), e.get("error").and_then(|e| e.get("type"))), (404, Some(&"error".into()), Some(&"not_found_error".into())));
    }

    #[test]
    fn uploads_are_behind_the_same_door() {
        let (port, _folder) = start_files(access(&["s3cret"], &[]));
        for (method, path) in [("POST", "/v1/files"), ("GET", "/v1/files"), ("GET", "/v1/files/x"), ("DELETE", "/v1/files/x")] {
            assert_eq!(ask(port, method, path, &[FORM], &form(&[PICTURE, ("purpose", "vision")])).0, 401, "{method} {path}");
        }
        let (port, _folder) = start_files(access(&[], &[]));
        let from = |origin, method, path| ask(port, method, path, &[FORM, ("Origin", origin)], &form(&[PICTURE, ("purpose", "vision")])).0;
        assert_eq!([from("http://evil.example.com", "POST", "/v1/files"), from("http://evil.example.com", "DELETE", "/v1/files/x")], [403, 403]);
        assert_eq!([from("http://localhost:3000", "POST", "/v1/files"), from("http://localhost:3000", "DELETE", "/v1/files/x")], [200, 404]);
        let (code, e) = ask(start(access(&[], &[])), "POST", "/v1/files", &[FORM], &form(&[PICTURE, ("purpose", "vision")]));
        assert!(code == 404 && json::dumps(&e).contains("keeps no uploaded files"));
    }

    #[test]
    fn host_names_are_read() {
        for (v, want) in [
            ("Example.COM:8080", "example.com"),
            ("localhost", "localhost"),
            ("[::1]:8095", "::1"),
            ("[::1]", "::1"),
            ("strata.example.com.", "strata.example.com"),
            ("::1", "::1"),
            (" é_1-x ", "é_1-x"),
        ] {
            assert_eq!(host_name(v), want);
        }
        for bad in ["", "a:b", "a:", "[::1", "[::1]x", "[::1]:", "a b", "evil.com/x"] {
            assert_eq!(host_name(bad), "", "{bad}");
        }
    }

    #[test]
    fn names_from_the_bind_address() {
        let of = |bind: &str, allowed: &[&str]| names_of(bind, &allowed.iter().map(|s| s.to_string()).collect::<Vec<_>>(), || vec!["192.168.1.20".into()]);
        let local = ["127.0.0.1", "::1", "localhost"];
        assert_eq!(of("127.0.0.1", &[]), local);
        assert_eq!(of("localhost", &[]), local);
        let names = of("0.0.0.0", &[]);
        let pc = hostname().to_lowercase();
        for n in [&pc, &format!("{pc}.local"), "192.168.1.20", "host.docker.internal"] {
            assert!(names.iter().any(|x| x == n), "{n}");
        }
        assert!(of("10.0.0.7", &[]).contains(&"10.0.0.7".to_owned()));
        let names = of("127.0.0.1", &["sfnx.example.com", "*"]);
        assert!(names.contains(&"sfnx.example.com".to_owned()) && !names.contains(&"*".to_owned()));
        assert!(lan_addresses().iter().all(|a| !a.starts_with("127.")));
    }

    fn some_names(more: &[&str]) -> Vec<String> {
        LOOPBACK.iter().chain(more).map(|s| s.to_string()).collect()
    }

    #[test]
    fn hosts() {
        let names = some_names(&["box", ".example.org"]);
        for host in ["localhost:8095", "LOCALHOST", "127.0.0.1:1", "[::1]:8095", "192.168.1.20:8095", "[fe80::1]", "[fe80::1%en0]", "app.localhost:8095", "", "box:8095", "a.example.org", "example.org:443"] {
            assert!(host_allowed(Some(host), &names, false), "{host}");
        }
        assert!(host_allowed(None, &names, false));
        // a rebinding page sends its own name; lookalikes of allowed names stay out
        for host in ["evil.example.com", "evil.example.com:8095", "localhost.evil.com", "127.0.0.1.nip.io", "box.evil.com", "xexample.org", "bad host", "a:b:c:d:e:f:g:h:i", "fe80::1%x/y"] {
            assert!(!host_allowed(Some(host), &names, false), "{host}");
        }
        assert!(host_allowed(Some("evil.example.com"), &names, true));
    }

    #[test]
    fn origins() {
        let names = some_names(&["box"]);
        let ok = |o: &str, h: &str| origin_allowed(o, Some(h), &names);
        for (o, h) in [
            ("http://127.0.0.1:8095", "127.0.0.1:8095"),
            ("http://192.168.1.20:8095", "192.168.1.20:8095"),
            ("http://localhost:3000", "127.0.0.1:8095"),
            ("http://[::1]:3000/", "127.0.0.1:8095"),
            ("https://box", "127.0.0.1:8095"),
            ("chrome-extension://abcdef", "127.0.0.1:8095"),
            ("app://.", "127.0.0.1:8095"),
        ] {
            assert!(ok(o, h), "{o}");
        }
        for o in ["http://evil.example.com", "http://1.2.3.4", "http://192.168.1.99:8095", "null", "", "http://localhost.evil.com", "https://box.evil.com", "://x"] {
            assert!(!ok(o, "127.0.0.1:8095"), "{o}");
        }
    }

    #[test]
    fn keys_match_as_utf8_and_as_latin1() {
        let own = |l: &[&str]| l.iter().map(|s| s.to_string()).collect::<Vec<_>>();
        let read = |b: &[u8]| b.iter().map(|c| *c as char).collect::<String>();
        let two = own(&["sk-aaa", "sk-bbb"]);
        assert!(key_matches("sk-aaa", &two) && key_matches("sk-bbb", &two));
        for bad in ["sk-aaa,sk-bbb", "sk-ccc", "", "sk-aaa ", "sk-aa"] {
            assert!(!key_matches(bad, &two), "{bad}");
        }
        assert!(key_matches(&read("clé".as_bytes()), &own(&["clé"])));
        assert!(key_matches("clé", &own(&["clé"]))); // Latin-1: é is one byte
        assert!(key_matches(&read("ключ".as_bytes()), &own(&["ключ"])));
        assert!(!key_matches(&read("ключ".as_bytes()), &own(&["ключx"])));
        assert!(key_matches("a,b", &own(&["a,b", "c"])) && !key_matches("a", &own(&["a,b", "c"])));
    }

    #[test]
    fn a_rebinding_name_is_refused_everywhere() {
        let port = start(access(&[], &[]));
        for (m, p) in [("GET", "/status"), ("GET", "/"), ("GET", "/health"), ("POST", "/settings"), ("POST", CHAT), ("OPTIONS", "/v1/models")] {
            let (code, body) = ask(port, m, p, &[JSON, ("Host", "evil.example.com")], "{}");
            assert_eq!(code, 403, "{p}");
            let text = json::dumps(&body);
            assert!(text.contains("allowed_hosts") && text.contains("api_key"));
        }
        for host in ["127.0.0.1", "localhost:1", "[::1]:80", "192.168.1.20:8095"] {
            assert_eq!(ask(port, "GET", "/status", &[("Host", host)], "").0, 200, "{host}");
        }
        assert!(raw(port, b"GET /health HTTP/1.0\r\n\r\n").starts_with("HTTP/1.0 200 OK\r\n"));
        assert_eq!(ask(port, "OPTIONS", "/v1/models", &[], "").0, 405);
        let port = start(access(&[], &["strata.example.com", ".home.arpa"]));
        for (host, code) in [("strata.example.com", 200), ("nas.home.arpa:8095", 200), ("evil.example.com", 403)] {
            assert_eq!(ask(port, "GET", "/status", &[("Host", host)], "").0, code);
        }
        assert_eq!(ask(start(access(&[], &["*"])), "GET", "/status", &[("Host", "evil.example.com")], "").0, 200);
    }

    #[test]
    fn with_a_key_the_key_decides() {
        let port = start(access(&["s3cret"], &[]));
        let host = ("Host", "random-words.trycloudflare.com");
        for path in KEYED {
            assert_eq!(ask(port, "GET", path, &[host], "").0, 401, "{path}");
            assert_eq!(ask(port, "GET", path, &[host, ("Authorization", "bearer  s3cret ")], "").0, 200);
        }
        assert_eq!(ask(port, "GET", "/status", &[("X-Api-Key", "s3cret")], "").0, 200);
        assert_eq!(ask(port, "GET", "/health", &[host], "").0, 200);
        assert_eq!(ask(port, "GET", "/", &[host], "").0, 200);
        let evil = [("Content-Type", "text/plain"), ("Origin", "http://evil.example.com")];
        assert_eq!(ask(port, "POST", CHAT, &evil, "{}").0, 401);
        assert_eq!(ask(port, "POST", CHAT, &[evil[0], evil[1], ("Authorization", "Bearer s3cret")], "{}").0, 200);
        assert_eq!(ask(port, "POST", "/settings", &[JSON], "{}").0, 401);
    }

    #[test]
    fn pages_of_other_sites_are_refused() {
        let port = start(access(&[], &["webui.lan"]));
        for path in [CHAT, "/v1/messages", "/v1/messages/count_tokens", "/v1/v1/messages", RESPONSES] {
            for kind in ["text/plain", "application/json"] {
                assert_eq!(ask(port, "POST", path, &[("Content-Type", kind), ("Origin", "http://evil.example.com")], "{}").0, 403);
            }
        }
        assert_eq!(ask(port, "POST", CHAT, &[JSON, ("Origin", "null")], "{}").0, 403);
        let own = format!("http://127.0.0.1:{port}");
        for origin in [own.as_str(), "http://localhost:3000", "chrome-extension://abcdef", "http://webui.lan:3000"] {
            assert_eq!(ask(port, "POST", CHAT, &[JSON, ("Origin", origin)], "{}").0, 200, "{origin}");
        }
        assert_eq!(ask(port, "POST", CHAT, &[("Content-Type", "text/plain"), ("Origin", &own)], "{}").0, 415);
        for kind in [Some("text/plain"), None] {
            assert_eq!(ask(port, "POST", CHAT, &kind.map(|k| ("Content-Type", k)).into_iter().collect::<Vec<_>>(), "{}").0, 200);
        }
    }

    #[test]
    fn only_the_own_page_sets_the_settings() {
        let port = start(access(&[], &[]));
        let set = |h: &[(&str, &str)], body: &str| ask(port, "POST", "/settings", h, body);
        let good = r#"{"defaults": {"temperature": 1}}"#;
        assert_eq!(set(&[JSON], good), (200, json::loads(r#"{"shared": true, "defaults": {"temperature": 1.0}}"#).unwrap()));
        assert_eq!(set(&[JSON], r#"{"defaults": null}"#), (200, json::loads(r#"{"shared": false, "defaults": {}}"#).unwrap()));
        assert_eq!(set(&[("Content-Type", "text/plain")], good).0, 415);
        assert_eq!(set(&[JSON, ("Origin", "http://evil.example")], good).0, 403);
        assert_eq!(set(&[JSON, ("Origin", "http://127.0.0.1:1")], good).0, 403); // another port is another site
        assert_eq!(set(&[JSON, ("Origin", &format!("http://127.0.0.1:{port}/"))], good).0, 200);
        for proxy in ["X-Forwarded-Host", "CF-Ray", "X-Forwarded-For", "CF-Connecting-IP"] {
            assert_eq!(set(&[JSON, ("Origin", "https://proxy.example.com"), (proxy, "proxy.example.com")], good).0, 403);
        }
        for (bad, why) in [("", "defaults"), ("{}", "defaults"), ("[1]", "defaults"), (r#"{"temperature": 0.9}"#, "defaults"), (r#"{"defaults": {"temperature": 9}}"#, "temperature"), (r#"{"defaults": {"seed": NaN}}"#, "line 1 column"), ("{nope", "line 1 column")] {
            let (code, body) = set(&[JSON], bad);
            assert!(code == 400 && json::dumps(&body).contains(why), "{bad}: {}", json::dumps(&body));
        }
    }

    #[test]
    fn routes() {
        let port = start(access(&[], &[]));
        let get = |p: &str| ask(port, "GET", p, &[], "");
        for p in KEYED.iter().chain(&OPEN) {
            assert_eq!(get(&format!("{p}/?x=1")), (200, J::obj([("get", (*p).into())])));
        }
        for p in ["/v1", "/web/..%2Fserver.py", "/web/index.html", "/web/fonts/OFL.txt", "/fonts/OFL.txt", "/fonts/missing.woff2", "/fonts/", "/v1/chat/completions"] {
            assert_eq!(get(p).0, 404, "{p}");
        }
        let post = |p: &str| ask(port, "POST", p, &[JSON], "").1;
        for (p, to) in [(CHAT, CHAT), ("/v1/messages?beta=true", "/v1/messages"), ("/v1/v1/messages/", "/v1/messages"), ("/v1/v1/messages/count_tokens", "/v1/messages/count_tokens"), (RESPONSES, RESPONSES)] {
            assert_eq!(post(p).get("post"), Some(&J::from(to)));
        }
        for p in ["/v1/v1/chat/completions", "/v1/v1/responses", "/v1/v1/v1/messages", "/v1/v2/messages", "/status", "/"] {
            assert_eq!(ask(port, "POST", p, &[JSON], "").0, 404, "{p}");
        }
        let hidden = start(Access { monitor: false, ..access(&[], &[]) });
        assert_eq!([ask(hidden, "GET", "/api-monitor", &[], "").0, ask(hidden, "GET", "/api/requests", &[], "").0], [404, 404]);
    }

    #[test]
    fn the_web_app_is_in_the_binary() {
        let port = start(access(&["k"], &[]));
        let web = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("web");
        let mut n = 0;
        let answer = |path: &str| {
            let mut c = TcpStream::connect(("127.0.0.1", port)).unwrap();
            c.write_all(format!("GET {path} HTTP/1.1\r\n\r\n").as_bytes()).unwrap();
            let mut out = vec![];
            c.read_to_end(&mut out).unwrap();
            let i = memchr::memmem::find(&out, b"\r\n\r\n").unwrap();
            (String::from_utf8(out[..i].to_vec()).unwrap(), out[i + 4..].to_vec())
        };
        for (dir, at, kinds) in [(web.clone(), "/web/", &["css", "js", "svg"][..]), (web.join("fonts"), "/fonts/", &["woff2"])] {
            for f in std::fs::read_dir(dir).unwrap().flatten().map(|f| f.path()) {
                if f.extension().is_some_and(|e| kinds.iter().any(|k| *k == e)) {
                    let (head, body) = answer(&format!("{at}{}", f.file_name().unwrap().to_str().unwrap()));
                    assert!(head.starts_with("HTTP/1.1 200") && head.contains(if at == "/web/" { "no-cache" } else { "max-age=86400" }), "{f:?}");
                    assert_eq!(body, std::fs::read(&f).unwrap(), "{f:?}");
                    n += 1;
                }
            }
        }
        assert_eq!(n, FILES.len());
        for (path, file) in [("/", "index.html"), ("/api-monitor", "monitor.html")] {
            assert_eq!(answer(path).1, std::fs::read(web.join(file)).unwrap());
        }
    }

    #[test]
    fn a_failure_of_the_servers_own_is_a_500_and_ends_nothing_else() {
        let port = start(access(&[], &[]));
        let (code, body) = ask(port, "POST", CHAT, &[JSON], r#"{"fail": "panic"}"#);
        assert_eq!((code, body.get("error").and_then(|e| e.get("type"))), (500, Some(&J::from("server_error"))));
        let text = raw(port, b"POST /v1/messages HTTP/1.1\r\nContent-Length: 22\r\n\r\n{\"fail\": \"late panic\"}");
        assert!(text.starts_with("HTTP/1.1 200 OK\r\n") && text.ends_with("data: 1\n\n\r\n"), "{text}");
        assert_eq!(ask(port, "GET", "/health", &[], "").0, 200);
        let text = raw(port, b"POST /v1/messages HTTP/1.1\r\nContent-Length: 16\r\n\r\n{\"fail\": \"busy\"}");
        assert!(text.contains("503 Service Unavailable\r\n") && text.contains("\r\nretry-after: 3\r\n"), "{text}");
    }

    #[test]
    fn json_nested_as_deep_as_it_may_be() {
        let port = start(access(&[], &[]));
        let nest = |n: usize| format!("{{\"a\": {}{}}}", "[".repeat(n), "]".repeat(n));
        assert_eq!(ask(port, "POST", CHAT, &[JSON], &nest(126)).0, 200);
        let (code, body) = ask(port, "POST", CHAT, &[JSON], &nest(100_000));
        assert!(code == 400 && json::dumps(&body).contains("recursion limit"));
        let (code, body) = ask(port, "POST", CHAT, &[JSON], &format!("{{\"a\": [{}0]}}", "0,".repeat(5_000_000)));
        assert!(code == 400 && json::dumps(&body).contains("too many values"));
        // every key of a request is copied on the way, which must not take the square of their number
        let mut v = J::obj([("k7", J::Null)]);
        let t = std::time::Instant::now();
        v.update((0..300_000).map(|i| (format!("k{i}"), J::from(i as i64))));
        assert!(v.map().unwrap().len() == 300_000 && v.map().unwrap()[0].1 == J::from(7i64) && t.elapsed().as_secs() < 5);
        // the connection thread's stack also holds the template and the schema checker over a value that deep
        let run = std::thread::Builder::new().stack_size(STACK).spawn(move || {
            let v = json::loads(&nest(126)).unwrap();
            let schema = J::obj([("x", v.clone())]);
            assert!(json::pretty(&schema).len() > 126);
            let t = crate::template::Template::new("{{ messages | tojson }}").unwrap();
            t.render(vec![v], J::Null, vec![], true).unwrap().len()
        });
        assert!(run.unwrap().join().unwrap() > 250);
    }

    #[test]
    fn a_stalled_client_holds_nobody() {
        let port = start(access(&[], &[]));
        let mut stalled = vec![];
        for i in 0..50 {
            let mut c = TcpStream::connect(("127.0.0.1", port)).unwrap();
            c.write_all(&b"POST /v1/messages HTTP/1.1\r\nContent-Length: 900\r\n\r\n{"[..i]).unwrap();
            stalled.push(c);
        }
        assert_eq!(ask(port, "GET", "/health", &[], "").0, 200);
    }

    #[test]
    fn bodies_as_text() {
        assert_eq!(decode("\u{feff}{\"a\": \"é日😀\"}".as_bytes()).unwrap(), "{\"a\": \"é日😀\"}");
        assert!(decode(b"{\"\xff").unwrap_err().contains("index 2") && decode(b"\xff\xfe{\0}\0").is_err());
    }

    #[test]
    fn failures_before_the_answer() {
        let of = |path: &str, e: Error| failure(path, &e).map(|(s, b, r)| (s, json::dumps(&b), r));
        let m = || "é".to_owned();
        let chat = |kind: &str, text: &str| format!(r#"{{"error": {{"message": "{text}", "type": "{kind}", "param": null, "code": null}}}}"#);
        let anthropic = |kind: &str, text: &str| format!(r#"{{"type": "error", "error": {{"type": "{kind}", "message": "{text}"}}}}"#);
        const BAD: &str = "invalid_request_error";
        for (e, status, openais, anthropics, text, retry) in [
            (Error::Invalid(m()), 400, BAD, BAD, "é", None),
            (Error::EngineRefused(m()), 400, BAD, BAD, "é", None),
            (Error::Body(413, m()), 413, BAD, BAD, "é", None),
            (Error::EngineDied(m()), 503, "server_error", "api_error", "é; the next request restarts it", None),
            (Error::SlotLost(m()), 500, "server_error", "api_error", "é", None),
            (Error::EngineStarting(m()), 503, "server_error", "api_error", "é", None),
            (Error::EngineStuck(m()), 503, "server_error", "api_error", "é", None),
            (Error::Busy(m(), Some(5)), 503, "server_error", "overloaded_error", "é", Some(5)),
            (Error::Busy(m(), None), 503, "server_error", "overloaded_error", "é", None),
        ] {
            for path in [CHAT, RESPONSES] {
                assert_eq!(of(path, e.clone()), Some((status, chat(openais, text), retry)));
            }
            for (path, _) in MESSAGES {
                assert_eq!(of(path, e.clone()), Some((status, anthropic(anthropics, text), retry)));
            }
        }
        assert!([CHAT, RESPONSES, "/v1/messages"].iter().all(|p| of(p, Error::ClientGone).is_none()));
        let e = Error::Structured(m());
        assert_eq!(of(CHAT, e).unwrap().1, r#"{"error": {"message": "é", "type": "structured_output_failed", "param": null, "code": "structured_output_failed"}}"#);
        let e = refuse("top_k", "no");
        assert_eq!(of(CHAT, e.clone()).unwrap().1, r#"{"error": {"message": "no", "type": "invalid_request_error", "param": "top_k", "code": null}}"#);
        assert_eq!(of("/v1/messages", e).unwrap().1, anthropic(BAD, "top_k: no"));
    }

    #[test]
    fn a_refusal_in_the_responses_shape() {
        let e = Error::Param { message: "no".into(), param: Some("input".into()), code: Some("c".into()) };
        let (status, body, _) = failure(RESPONSES, &e).unwrap();
        assert_eq!((status, json::dumps(&body).as_str()), (400, r#"{"error": {"message": "no", "type": "invalid_request_error", "param": "input", "code": "c"}}"#));
        let port = start(access(&[], &[]));
        assert_eq!(ask(port, "POST", "/v1/responses/resp_1/cancel", &[JSON], "{}").0, 404);
        assert_eq!(ask(port, "POST", RESPONSES, &[JSON], "{nope").0, 400);
    }

    #[test]
    fn failures_inside_a_stream() {
        let of = |api: Api, e: Error| api.broken(&e).map(|(_, p)| p);
        let died = Error::EngineDied("é😀".into());
        assert_eq!(of(Api::OpenAi, died.clone()).unwrap(), "data: {\"error\": {\"message\": \"é😀; the next request restarts it\", \"type\": \"server_error\", \"param\": null, \"code\": null}}\n\ndata: [DONE]\n\n");
        assert_eq!(of(Api::Anthropic, died).unwrap(), "event: error\ndata: {\"type\": \"error\", \"error\": {\"type\": \"api_error\", \"message\": \"é😀; the next request restarts it\"}}\n\n");
        assert!(of(Api::OpenAi, Error::Structured("x".into())).unwrap().contains("\"code\": \"structured_output_failed\""));
        let refused = [Error::EngineRefused("x".into()), Error::SlotLost("x".into()), Error::Invalid("x".into())];
        let busy = [Error::Busy("x".into(), Some(3)), Error::EngineStarting("x".into()), Error::EngineStuck("x".into())];
        for e in refused.into_iter().chain(busy) {
            assert_eq!(of(Api::OpenAi, e).unwrap(), "data: {\"error\": {\"message\": \"x\", \"type\": \"server_error\", \"param\": null, \"code\": null}}\n\ndata: [DONE]\n\n");
        }
        assert!(of(Api::Anthropic, Error::ClientGone).is_none());
    }

    #[test]
    fn what_the_monitor_sees() {
        let seen = |api: Api, s: &str| {
            let e = json::loads(s).unwrap();
            let (o, r, u, t) = api.seen(&e);
            (o.to_owned(), r.to_owned(), u.is_some(), t.is_some())
        };
        let text = |o: &str, r: &str, u, t| (o.to_owned(), r.to_owned(), u, t);
        assert_eq!(seen(Api::OpenAi, r#"{"choices": [{"delta": {"content": "a"}}]}"#), text("a", "", false, false));
        assert_eq!(seen(Api::OpenAi, r#"{"choices": [{"delta": {"reasoning_content": "b"}}], "usage": {}, "timings": {}}"#), text("", "b", true, true));
        assert_eq!(seen(Api::OpenAi, r#"{"choices": []}"#), text("", "", false, false));
        assert_eq!(seen(Api::Anthropic, r#"{"type": "content_block_delta", "delta": {"type": "text_delta", "text": "a"}}"#), text("a", "", false, false));
        assert_eq!(seen(Api::Anthropic, r#"{"type": "content_block_delta", "delta": {"thinking": "b"}, "usage": {}}"#), text("", "b", true, false));
        assert_eq!(seen(Api::Responses, r#"{"type": "response.output_text.delta", "delta": "a"}"#), text("a", "", false, false));
        assert_eq!(seen(Api::Responses, r#"{"type": "response.reasoning_text.delta", "delta": "b"}"#), text("", "b", false, false));
        assert_eq!(seen(Api::Responses, r#"{"type": "response.completed", "response": {"usage": {}}}"#), text("", "", true, false));
    }

    #[test]
    fn a_refusal_names_the_field_that_holds_the_conversation() {
        for (e, want) in [
            (Error::invalid("bad picture"), ("messages", None)),
            (Error::Param { message: "long".into(), param: None, code: Some("context_length_exceeded".into()) }, ("messages", Some("context_length_exceeded"))),
            (refuse("top_k", "x"), ("top_k", None)),
        ] {
            let Error::Param { code, param, .. } = about(e, "messages") else { panic!() };
            assert_eq!((param.as_deref(), code.as_deref()), (Some(want.0), want.1));
        }
        assert!(matches!(about(Error::ClientGone, "messages"), Error::ClientGone));
    }

    /// A stream of `outs` whose items are the numbers of the steps, and what the client got.
    fn streamed(outs: Vec<Out>, ends: Result<()>, fail_at: Option<usize>, hang_up: bool) -> (std::result::Result<(), Stop>, String, bool, usize) {
        let (port, conns) = conns();
        let mut c = TcpStream::connect(("127.0.0.1", port)).unwrap();
        c.write_all(b"GET / HTTP/1.0\r\n\r\n").unwrap();
        let mut conn = conns.recv().unwrap();
        let mut client = Some(c);
        if hang_up {
            client = None;
        }
        let (cancel, mut n) = (Cancel::default(), 0);
        let mut push = |out: &Out| {
            n += 1;
            match out {
                _ if Some(n) == fail_at => Err(Error::Structured("bad".into())),
                Out::Ping => Ok(vec![]),
                _ => Ok(vec![J::from(n)]),
            }
        };
        let mut given = 0;
        let run = |sink: Sink| {
            for o in outs {
                given += 1;
                if hang_up {
                    std::thread::sleep(Duration::from_millis(5));
                }
                if sink(o) == Flow::Stop {
                    return Ok(());
                }
            }
            ends
        };
        let ran = stream(&mut conn, Api::OpenAi, &cancel, vec![J::from("start")], &mut push, run, &|_| {});
        conn.end().ok();
        let mut text = String::new();
        if let Some(mut c) = client {
            c.read_to_string(&mut text).unwrap();
        }
        (ran, text.split_once("\r\n\r\n").map(|(_, b)| b.to_owned()).unwrap_or_default(), cancel.is_set(), given)
    }

    #[test]
    fn a_stream_and_its_ends() {
        let done = || Out::Done(Done::default());
        let (ran, text, cancelled, _) = streamed(vec![Out::Ping, done()], Ok(()), None, false);
        assert!(ran.is_ok() && !cancelled);
        assert_eq!(text, "data: \"start\"\n\n: keep-alive\n\ndata: 2\n\n");
        let (ran, text, _, given) = streamed(vec![done(), done(), done()], Ok(()), Some(2), false);
        assert!(matches!(ran, Err(Stop::Failed(Error::Structured(_)))) && given == 2);
        assert_eq!(text, "data: \"start\"\n\ndata: 1\n\n");
        let (ran, ..) = streamed(vec![done()], Err(Error::EngineDied("x".into())), None, false);
        assert!(matches!(ran, Err(Stop::Failed(Error::EngineDied(_)))));
        let (ran, _, cancelled, given) = streamed((0..100).map(|_| done()).collect(), Ok(()), None, true);
        assert!(matches!(ran, Err(Stop::Gone)) && cancelled && given < 100, "{given}");
    }
}
