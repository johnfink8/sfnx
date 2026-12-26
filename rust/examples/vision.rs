//! Pictures through `normalize`, for check_vision.py. Each stdin line is a JSON object, answered by one:
//! {"url": U} -> {"hex": the bytes} | {"error": ".."}
//! {"path": P, "out": O} -> {"same": true} | {"converted": true} (the PNG is in O) | {"error": ".."}, each with
//! "peak": the most memory held so far, in MiB
use serde_json::{Value, json};
use std::io::{BufRead, Write};

fn main() {
    let mut out = std::io::stdout().lock();
    for line in std::io::stdin().lock().lines() {
        let v: Value = serde_json::from_str(&line.expect("stdin")).expect("a JSON line");
        if let Some(url) = v["url"].as_str() {
            let answer = match sfnx_front::vision::load(url) {
                Err(e) => json!({"error": e.to_string()}),
                Ok(b) => json!({"hex": b.iter().map(|b| format!("{b:02x}")).collect::<String>()}),
            };
            writeln!(out, "{answer}").expect("stdout");
            out.flush().expect("stdout");
            continue;
        }
        let data = std::fs::read(v["path"].as_str().expect("path")).expect("the picture");
        let mut answer = match sfnx_front::vision::normalize(&data) {
            Err(e) => json!({"error": e.to_string()}),
            Ok(std::borrow::Cow::Borrowed(_)) => json!({"same": true}),
            Ok(png) => {
                std::fs::write(v["out"].as_str().expect("out"), &png).expect("the PNG");
                json!({"converted": true})
            }
        };
        answer["peak"] = peak().into();
        writeln!(out, "{answer}").expect("stdout");
        out.flush().expect("stdout");
    }
}

/// The most memory this process has held, in MiB.
fn peak() -> i64 {
    let mut r = std::mem::MaybeUninit::<libc::rusage>::zeroed();
    // SAFETY: getrusage fills the struct it is given, which is valid as zeroes too
    let r = unsafe {
        libc::getrusage(libc::RUSAGE_SELF, r.as_mut_ptr());
        r.assume_init()
    };
    r.ru_maxrss >> if cfg!(target_os = "macos") { 20 } else { 10 }
}
