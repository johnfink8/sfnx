//! Other models' servers behind the whole server: what reaches them, what comes back, and who is refused.
use std::io::{BufRead, BufReader, Read, Write};
use std::net::{TcpListener, TcpStream};
use std::path::PathBuf;
use std::process::{Child, Command, Stdio};
use std::sync::mpsc::{Receiver, Sender, channel};
use std::time::Duration;

const LONG: Duration = Duration::from_secs(20);

/// The front over the mock engine, whose model is "own".
struct Front {
    child: Child,
    port: u16,
    dir: PathBuf,
}

impl Front {
    /// `section`: the config's upstreams; `file`: what $SFNX_UPSTREAMS names.
    fn start(name: &str, section: &str, file: Option<&str>) -> Front {
        let dir = std::env::temp_dir().join(format!("sfnx-upstreams-{name}-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let config = dir.join("c.json");
        std::fs::write(&config, format!(r#"{{"model_name": "own", "api_key": "ours", "upstreams": {section}}}"#)).unwrap();
        let mut run = Command::new(env!("CARGO_BIN_EXE_sfnx-front"));
        run.args(["--engine", "mock", "--port", "0", "--tokenizer", concat!(env!("CARGO_MANIFEST_DIR"), "/../data/tokenizer"), "--config"]).arg(&config);
        run.env_remove("SFNX_UPSTREAMS").env_remove("STRATA_API_KEY");
        if let Some(text) = file {
            std::fs::write(dir.join("more.json"), text).unwrap();
            run.env("SFNX_UPSTREAMS", dir.join("more.json"));
        }
        let mut child = run.stdout(Stdio::piped()).spawn().unwrap();
        let mut out = BufReader::new(child.stdout.take().unwrap());
        let port = loop {
            let mut line = String::new();
            assert!(out.read_line(&mut line).unwrap() > 0, "the server ended");
            if let Some(rest) = line.strip_prefix("ready: http://127.0.0.1:") {
                break rest.split('/').next().unwrap().parse().unwrap();
            }
        };
        std::thread::spawn(move || out.read_to_end(&mut vec![]));
        Front { child, port, dir }
    }

    fn send(&self, method: &str, path: &str, headers: &str, body: &[u8]) -> TcpStream {
        let mut c = TcpStream::connect(("127.0.0.1", self.port)).unwrap();
        c.set_read_timeout(Some(LONG)).unwrap();
        let head = format!("{method} {path} HTTP/1.1\r\nHost: localhost\r\nAuthorization: Bearer ours\r\n{headers}Content-Length: {}\r\n\r\n", body.len());
        c.write_all(&[head.as_bytes(), body].concat()).unwrap();
        c
    }

    /// The status, the headers and the body.
    fn ask(&self, method: &str, path: &str, headers: &str, body: &str) -> (u16, String, String) {
        let mut out = String::new();
        self.send(method, path, headers, body.as_bytes()).read_to_string(&mut out).unwrap();
        let (head, body) = out.split_once("\r\n\r\n").unwrap();
        (head.split(' ').nth(1).unwrap().parse().unwrap(), head.to_lowercase(), body.to_owned())
    }

    fn post(&self, path: &str, body: &str) -> (u16, String) {
        let (code, _, body) = self.ask("POST", path, "Content-Type: application/json\r\n", body);
        (code, body)
    }
}

impl Drop for Front {
    fn drop(&mut self) {
        let _ = self.child.kill();
        let _ = self.child.wait();
        let _ = std::fs::remove_dir_all(&self.dir);
    }
}

/// Another model's server: each request it took (the head in lower case, the body) with its connection, still unanswered.
fn upstream() -> (u16, Receiver<(String, Vec<u8>, TcpStream)>) {
    let l = TcpListener::bind("127.0.0.1:0").unwrap();
    let port = l.local_addr().unwrap().port();
    let (tx, rx): (Sender<_>, _) = channel();
    std::thread::spawn(move || {
        for c in l.incoming() {
            let c = c.unwrap();
            c.set_read_timeout(Some(LONG)).unwrap();
            let mut r = BufReader::new(c);
            let mut head = String::new();
            while !head.ends_with("\r\n\r\n") {
                assert!(r.read_line(&mut head).unwrap() > 0, "cut short: {head}");
            }
            let head = head.to_lowercase();
            let n = head.split("content-length: ").nth(1).unwrap().split("\r\n").next().unwrap().parse().unwrap();
            let mut body = vec![0; n];
            r.read_exact(&mut body).unwrap();
            if tx.send((head, body, r.into_inner())).is_err() {
                return;
            }
        }
    });
    (port, rx)
}

/// An upstream that answers every request the same, and says what it got.
fn answering(answer: &'static str) -> (u16, Receiver<(String, Vec<u8>)>) {
    let (port, asked) = upstream();
    let (tx, rx) = channel();
    std::thread::spawn(move || {
        for (head, body, mut c) in asked {
            c.write_all(answer.as_bytes()).unwrap();
            let _ = tx.send((head, body));
        }
    });
    (port, rx)
}

fn section(port: u16) -> String {
    format!(r#"{{"embed": {{"url": "http://127.0.0.1:{port}", "api_key": "theirs"}}}}"#)
}

#[test]
fn a_request_reaches_its_models_server_unchanged() {
    let (port, got) = answering("HTTP/1.1 418 I'm a teapot\r\nContent-Type: application/json\r\nX-Theirs: 1\r\nAccess-Control-Allow-Origin: *\r\nConnection: X-Hop\r\nX-Hop: 1\r\nContent-Length: 9\r\n\r\n{\"a\": 1 }");
    let s = Front::start("whole", &section(port), None);
    let body = r#"{ "model":"embed",  "input": ["é", 1.50] }"#;
    let (code, head, answer) = s.ask("POST", "/v1/embeddings?x=1", "Content-Type: application/json\r\nX-Mine: 2\r\nCookie: c\r\nx-api-key: ours\r\n", body);
    assert_eq!((code, answer.as_str()), (418, "{\"a\": 1 }"));
    assert!(head.contains("x-theirs: 1") && head.contains("content-length: 9"), "{head}");
    assert!(!head.contains("access-control") && !head.contains("x-hop"), "{head}");
    let (head, sent) = got.recv_timeout(LONG).unwrap();
    assert_eq!(sent, body.as_bytes());
    assert!(head.starts_with("post /v1/embeddings?x=1 http/1.1\r\n") && head.contains("x-mine: 2"), "{head}");
    assert!(head.contains(&format!("host: 127.0.0.1:{port}\r\n")) && head.contains("authorization: bearer theirs\r\n"), "{head}");
    assert!(!head.contains("ours") && !head.contains("cookie"), "{head}");
    // paths this server has, and the doubled /v1 it forgives
    for (path, there) in [("/v1/chat/completions", "/v1/chat/completions"), ("/v1/v1/messages?beta=true", "/v1/messages?beta=true"), ("/v1/responses", "/v1/responses"), ("/v1/responses/compact", "/v1/responses/compact")] {
        assert_eq!(s.post(path, r#"{"model": "embed"}"#).0, 418, "{path}");
        let (head, _) = got.recv_timeout(LONG).unwrap();
        assert!(head.starts_with(&format!("post {there} http/1.1\r\n")), "{head}");
    }
}

#[test]
fn a_form_names_its_model_in_a_field() {
    let (port, got) = answering("HTTP/1.1 200 OK\r\nContent-Length: 2\r\n\r\nhi");
    let s = Front::start("form", &section(port), None);
    let form = |model: &str| format!("--XX\r\nContent-Disposition: form-data; name=\"file\"; filename=\"a.wav\"\r\n\r\nRIFF\r\n--XX\r\nContent-Disposition: form-data; name=\"model\"\r\n\r\n{model}\r\n--XX--\r\n");
    let kind = "Content-Type: multipart/form-data; boundary=XX\r\n";
    let (code, _, answer) = s.ask("POST", "/v1/audio/transcriptions", kind, &form("embed"));
    assert_eq!((code, answer.as_str()), (200, "hi"));
    let (head, body) = got.recv_timeout(LONG).unwrap();
    assert!(head.contains("content-type: multipart/form-data; boundary=xx\r\n"), "{head}");
    assert_eq!(body, form("embed").as_bytes());
    assert_eq!(s.ask("POST", "/v1/audio/transcriptions", kind, &form("nope")).0, 404);
    assert_eq!(s.ask("POST", "/v1/audio/transcriptions", kind, &form("own")).0, 415);
    assert_eq!(s.ask("POST", "/v1/audio/transcriptions", kind, "--XX--\r\n").0, 400);
}

#[test]
fn every_request_must_name_a_model_that_is_here() {
    let (port, got) = upstream();
    let more = format!(r#"{{"second": {{"url": "http://127.0.0.1:{port}"}}}}"#);
    let s = Front::start("names", &section(port), Some(&more));
    const HI: &str = r#""messages": [{"role": "user", "content": "hi"}], "max_tokens": 50"#;
    for path in ["/v1/chat/completions", "/v1/messages", "/v1/messages/count_tokens"] {
        assert_eq!(s.post(path, &format!(r#"{{"model": "own", {HI}}}"#)).0, 200, "{path}");
        for (model, code) in [("", 400), (r#""model": null,"#, 400), (r#""model": "","#, 400), (r#""model": 5,"#, 400), (r#""model": "Own","#, 404)] {
            let (got, body) = s.post(path, &format!("{{{model} {HI}}}"));
            assert_eq!(got, code, "{path} {model}: {body}");
        }
    }
    let (_, body) = s.post("/v1/chat/completions", &format!(r#"{{"model": "x", {HI}}}"#));
    assert!(body.contains("\"code\": \"model_not_found\"") && body.contains("\"param\": \"model\"") && body.contains("second"), "{body}");
    let (_, body) = s.post("/v1/messages", &format!(r#"{{"model": "x", {HI}}}"#));
    assert!(body.starts_with("{\"type\": \"error\", \"error\": {\"type\": \"not_found_error\""), "{body}");
    assert_eq!(s.post("/v1/embeddings", r#"{"model": "own", "input": "hi"}"#).0, 404);
    assert!(got.try_recv().is_err(), "a refused request was passed on");
    let (code, body) = s.post("/v1/responses/resp_1/cancel", "{}");
    assert!(code == 404 && body.contains("stateless"), "{body}");
    let (_, _, body) = s.ask("GET", "/v1/models", "", "");
    let ids: Vec<&str> = body.split("\"id\": \"").skip(1).map(|t| t.split('"').next().unwrap()).collect();
    assert_eq!(ids, ["own", "embed", "second"]);
}

#[test]
fn without_others_any_name_will_do() {
    let s = Front::start("alone", "{}", None);
    for model in ["", r#""model": "x","#] {
        assert_eq!(s.post("/v1/chat/completions", &format!(r#"{{{model} "messages": [{{"role": "user", "content": "hi"}}]}}"#)).0, 200);
    }
    assert_eq!(s.post("/v1/embeddings", r#"{"model": "x"}"#).0, 404);
}

#[test]
fn a_stream_arrives_piece_by_piece() {
    let (port, asked) = upstream();
    let s = Front::start("stream", &section(port), None);
    let mut c = BufReader::new(s.send("POST", "/v1/chat/completions", "", br#"{"model": "embed", "stream": true}"#));
    let (_, _, mut up) = asked.recv_timeout(LONG).unwrap();
    up.write_all(b"HTTP/1.1 200 OK\r\nContent-Type: text/event-stream\r\nTransfer-Encoding: chunked\r\n\r\n").unwrap();
    let mut line = String::new();
    for n in 0..3 {
        up.write_all(format!("9\r\ndata: {n}\n\n\r\n").as_bytes()).unwrap();
        // the next is not sent before this one is here
        while !line.contains(&format!("data: {n}\n")) {
            line.clear();
            assert!(c.read_line(&mut line).unwrap() > 0);
        }
    }
    up.write_all(b"0\r\n\r\n").unwrap();
    let mut rest = String::new();
    c.read_to_string(&mut rest).unwrap();
    assert!(rest.ends_with("0\r\n\r\n"), "{rest:?}");
}

#[test]
fn a_client_that_leaves_ends_the_work_there() {
    let (port, asked) = upstream();
    let s = Front::start("leave", &section(port), None);
    for begun in [false, true] {
        let c = s.send("POST", "/v1/chat/completions", "", br#"{"model": "embed"}"#);
        let (_, _, mut up) = asked.recv_timeout(LONG).unwrap();
        if begun {
            up.write_all(b"HTTP/1.1 200 OK\r\nTransfer-Encoding: chunked\r\n\r\n2\r\nhi\r\n").unwrap();
        }
        drop(c);
        let ended = up.read(&mut [0]);
        assert!(matches!(ended, Ok(0)) || ended.as_ref().is_err_and(|e| e.kind() == std::io::ErrorKind::ConnectionReset), "begun {begun}: {ended:?}");
    }
}

#[test]
fn a_server_that_fails_is_named() {
    let free = TcpListener::bind("127.0.0.1:0").unwrap().local_addr().unwrap().port();
    let s = Front::start("down", &section(free), None);
    let (code, body) = s.post("/v1/embeddings", r#"{"model": "embed"}"#);
    assert!(code == 503 && body.contains("embed") && body.contains("cannot be reached"), "{code} {body}");
    assert_eq!(s.post("/v1/chat/completions", r#"{"model": "own", "messages": [{"role": "user", "content": "hi"}]}"#).0, 200);

    let (port, asked) = upstream();
    let s = Front::start("broken", &section(port), None);
    let c = s.send("POST", "/v1/embeddings", "", br#"{"model": "embed"}"#);
    drop(asked.recv_timeout(LONG).unwrap());
    let mut out = String::new();
    BufReader::new(c).read_to_string(&mut out).unwrap();
    assert!(out.starts_with("HTTP/1.1 502") && out.contains("gave no answer"), "{out}");

    // an answer that had begun must not look whole
    let c = s.send("POST", "/v1/embeddings", "", br#"{"model": "embed"}"#);
    let (_, _, mut up) = asked.recv_timeout(LONG).unwrap();
    up.write_all(b"HTTP/1.1 200 OK\r\nTransfer-Encoding: chunked\r\n\r\n2\r\nhi\r\n").unwrap();
    drop(up);
    let mut out = vec![];
    let _ = BufReader::new(c).read_to_end(&mut out);
    assert!(!out.ends_with(b"0\r\n\r\n"), "{}", String::from_utf8_lossy(&out));
}

#[test]
fn a_key_refused_there_is_not_the_clients_fault() {
    let (port, _got) = answering("HTTP/1.1 401 Unauthorized\r\nWWW-Authenticate: Bearer\r\nContent-Length: 2\r\n\r\nno");
    let s = Front::start("key", &section(port), None);
    let (code, body) = s.post("/v1/embeddings", r#"{"model": "embed"}"#);
    assert!(code == 502 && body.contains("embed") && body.contains("api_key"), "{code} {body}");
}

#[test]
fn a_client_that_reads_nothing_holds_the_sender_back() {
    const ALL: usize = 512 << 20;
    let (port, asked) = upstream();
    let s = Front::start("slow", &section(port), None);
    let mut c = s.send("POST", "/v1/audio/speech", "", br#"{"model": "embed"}"#);
    let (_, _, mut up) = asked.recv_timeout(LONG).unwrap();
    up.set_write_timeout(Some(Duration::from_secs(2))).unwrap();
    up.write_all(format!("HTTP/1.1 200 OK\r\nContent-Length: {ALL}\r\n\r\n").as_bytes()).unwrap();
    let (piece, mut sent) = (vec![7; 1 << 20], 0);
    let stuck = loop {
        match up.write(&piece[..piece.len().min(ALL - sent)]) {
            Ok(0) => break false,
            Ok(n) => sent += n,
            Err(_) => break true,
        }
    };
    assert!(stuck && sent < ALL / 4, "{} MiB were taken for a client that reads nothing", sent >> 20);
    // and goes on once it reads
    up.set_write_timeout(Some(LONG)).unwrap();
    let rest = std::thread::spawn(move || {
        while sent < ALL {
            sent += up.write(&piece[..piece.len().min(ALL - sent)]).unwrap();
        }
    });
    let (mut buf, mut got) = (vec![0; 1 << 20], 0);
    loop {
        match c.read(&mut buf).unwrap() {
            0 => break,
            n => got += n,
        }
    }
    rest.join().unwrap();
    assert!(got > ALL && got < ALL + 1000, "{got}");
}

#[test]
fn a_bad_list_stops_the_start() {
    let dir = std::env::temp_dir().join(format!("sfnx-upstreams-bad-{}", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();
    let (config, more) = (dir.join("c.json"), dir.join("more.json"));
    let refused = |section: &str, file: Option<&str>, why: &str| {
        std::fs::write(&config, format!(r#"{{"model_name": "own", "upstreams": {section}}}"#)).unwrap();
        let mut run = Command::new(env!("CARGO_BIN_EXE_sfnx-front"));
        run.args(["--engine", "mock", "--port", "0", "--tokenizer", concat!(env!("CARGO_MANIFEST_DIR"), "/../data/tokenizer"), "--config"]).arg(&config);
        match file {
            Some(text) => {
                std::fs::write(&more, text).unwrap();
                run.env("SFNX_UPSTREAMS", &more)
            }
            None => run.env("SFNX_UPSTREAMS", dir.join("none.json")),
        };
        let out = run.output().unwrap();
        let told = String::from_utf8_lossy(&out.stderr);
        assert!(!out.status.success() && told.contains(why), "{told}");
    };
    let a = r#"{"a": {"url": "http://h:1"}}"#;
    refused("{}", None, "none.json");
    refused("{}", Some("{"), "not valid JSON");
    refused(r#"{"a": {"url": "http://h:1"}, "a": {"url": "http://h:2"}}"#, Some("{}"), "duplicate JSON key: a");
    refused(a, Some(a), "\"a\" is there twice");
    refused(r#"{"own": {"url": "http://h:1"}}"#, Some("{}"), "own model");
    refused("5", Some("{}"), "must be an object");
    std::fs::remove_dir_all(&dir).unwrap();
}
