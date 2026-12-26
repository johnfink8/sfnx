//! What check_http.py compares with Python: `http serve [KEY]` is the front door with nothing behind it (a request that
//! gets through is answered {"through": path}), on a port it prints; `http calls` answers JSON lines [function, arg, ...].
use sfnx_front::http::{listen, py_int};
use sfnx_front::server::{Access, Call, host_allowed, host_name, host_names, key_matches, origin_allowed, serve_with};
use sfnx_front::value::J;
use sfnx_front::{config, json, server};
use std::io::BufRead;
use std::sync::Arc;

fn main() {
    let args: Vec<String> = std::env::args().skip(1).collect();
    match args.first().map(String::as_str) {
        Some("serve") => serve(args[1..].to_vec()),
        Some("calls") => {
            for line in std::io::stdin().lock().lines() {
                let line = json::loads(&line.expect("a line")).expect("JSON");
                println!("{}", json::dumps(&call(line.list().expect("a list"))));
            }
        }
        _ => panic!("serve or calls"),
    }
}

fn serve(keys: Vec<String>) {
    let l = listen("127.0.0.1", 0).expect("a port");
    println!("{}", l.local_addr().expect("an address").port());
    let access = Access { keys, allowed_hosts: vec![], names: host_names("127.0.0.1", &[]), monitor: true };
    let part = Arc::new(|conn: &mut sfnx_front::http::Conn, call: Call| {
        let through = match call {
            Call::Get(p) | Call::Post(p, _) => J::from(p),
            Call::Settings(d) => return conn.json(200, &J::obj([("shared", d.truthy().into()), ("defaults", d)]), &[]),
        };
        conn.json(200, &J::obj([("through", through)]), &[])
    });
    serve_with(l, access, part)
}

/// {"ok": value} or {"error": text}
fn call(a: &[J]) -> J {
    let s = |i: usize| a.get(i).and_then(J::str).unwrap_or("");
    let l = |i: usize| -> Vec<String> { a[i].list().unwrap_or_default().iter().filter_map(J::str).map(str::to_owned).collect() };
    let texts = |l: Vec<String>| J::List(l.into_iter().map(J::Str).collect());
    let done: Result<J, String> = match s(0) {
        "host_name" => Ok(host_name(s(1)).into()),
        "host_allowed" => Ok(host_allowed(a[1].str(), &l(2), false).into()),
        "origin_allowed" => Ok(origin_allowed(s(1), a[2].str(), &l(3)).into()),
        "key_matches" => Ok(key_matches(s(1), &l(2)).into()),
        "key_list" => config::key_list(&a[1]).map(texts),
        "allowed_hosts" => config::allowed_hosts(Some(&a[1]), s(2)).map(texts),
        "gpu_list" => config::gpu_list(&a[1]).map(|l| J::List(l.into_iter().map(J::from).collect())),
        "engine_silence_s" => config::engine_silence_s(&a[1]).map(J::Float),
        "engine_args" => config::engine_args(&a[1]).map(texts),
        "sampling" => config::sampling_defaults(&a[1]),
        "clean_shared" => config::clean_shared(&a[1]),
        "repr" => Ok(config::py_repr(&a[1]).into()),
        "int" => Ok(py_int(s(1), if a[2] == J::Int(16) { 16 } else { 10 }).map_or(J::Null, |n| n.to_string().into())),
        "decode" => server::decode(&s(1).chars().map(|c| c as u8).collect::<Vec<_>>()).map(J::Str),
        f => panic!("no function {f}"),
    };
    match done {
        Ok(v) => J::obj([("ok", v)]),
        Err(e) => J::obj([("error", e.into())]),
    }
}
