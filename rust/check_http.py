"""The HTTP side against front/server.py: raw answers byte for byte, and the access and config readings on random input.

  cargo build --release --example http && python rust/check_http.py [SEED] [N]
"""
import json
import os
import random
import re
import signal
import socket
import subprocess
import sys
import types
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path[:0] = [str(ROOT), str(ROOT / "front"), str(ROOT / "front/vendor")]
if sys.platform != "linux":            # front/lifeline.py needs Linux's prctl; the mock engine starts no process
    sys.modules["front.lifeline"] = types.ModuleType("front.lifeline")
    sys.modules["front.lifeline"].popen = None
    sys.modules["front.lifeline"].install_stop_handlers = lambda stop: None

from front import server  # noqa: E402

RUST = os.environ.get("HTTP_EXAMPLE", str(ROOT / "rust/target/release/examples/http"))
CHAT = json.dumps({"messages": [{"role": "user", "content": "hi"}], "max_tokens": 1}).encode()


def start(cmd, pattern):
    p = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, cwd=ROOT)
    for line in p.stdout:
        if m := re.search(pattern, line):
            # keep reading, or a full pipe stops the server
            import threading
            threading.Thread(target=lambda: [None for _ in p.stdout], daemon=True).start()
            return p, int(m[1])
    raise SystemExit(f"{cmd} did not start")


def ask(port, raw, half_close):
    with socket.create_connection(("127.0.0.1", port), timeout=20) as c:
        try:
            c.sendall(raw.replace(b"@PORT@", b"%d" % port))
            if half_close:
                c.shutdown(socket.SHUT_WR)
        except OSError:
            pass                       # answered and closed while the request was still coming
        out = b""
        try:
            while b := c.recv(65536):
                out += b
        except ConnectionResetError:
            out += b"<reset>"
    out = out.replace(b"127.0.0.1:%d" % port, b"127.0.0.1:@PORT@")
    out = re.sub(rb"\r\nServer: [^\r]*", b"\r\nServer: *", out, count=1)
    return re.sub(rb"\r\nDate: [A-Z][a-z]{2}, \d\d [A-Z][a-z]{2} \d{4} \d\d:\d\d:\d\d GMT", b"\r\nDate: *", out, count=1)


def requests(rng, n, key):
    """(what, raw bytes, whether the client ends its side)"""
    host = b"Host: 127.0.0.1:@PORT@\r\n"
    auth = b"Authorization: Bearer %s\r\n" % key if key else b""

    def post(path, body, *headers, length=None):
        h = b"".join(x + b"\r\n" for x in headers)
        return b"POST %s HTTP/1.1\r\n" % path + host + auth + h + b"Content-Length: %d\r\n\r\n" % (len(body) if length is None else length) + body

    js = b"Content-Type: application/json"
    for path in ["/", "", "/index.html", "/web/app.js?v=1", "/web/app.css/", "/web/../server.py", "/web/index.html", "/web/fonts/OFL.txt", "/web/",
                 "/fonts/outfit-latin-wght.woff2", "/fonts/outfit-latin-ext-wght.woff2", "/fonts/OFL.txt", "/api-monitor", "/api-monitor/", "//web//app.js", "//x", "/nope",
                 "/v1", "/health", "/api/health", "/status", "/metrics", "/v1/models", "/slots", "/settings", "/props", "/api/requests", "http://a/health", "*", "/web/%61pp.js",
                 "/health?x#y", *(f"/web/{f.name}" for f in sorted((ROOT / "front/web").iterdir()) if f.is_file())]:
        for method in ["GET", "HEAD"]:
            yield f"{method} {path}", f"{method} {path} HTTP/1.1\r\n".encode() + host + b"\r\n", False
    for method in ["PUT", "DELETE", "OPTIONS", "PATCH", "get", "<b>&'\""]:
        yield method, f"{method} /v1/models HTTP/1.1\r\n".encode() + host + b"Content-Length: 3\r\n\r\nabc", False
    for line in [b"GET /health", b"POST /x", b"GET /health HTTP/9.9", b"GET /health HTTP/2.0", b"GET /health HTTP/1", b"GET /health HTTP/1.x", b"GET /health HTTP/1.1.1",
                 b"GET /health HTTP/0.9", b"GET /health http/1.1", b"GET /a b HTTP/1.1", b"GET", b"", b"   ", b"\xff\xfe /x HTTP/1.1", b"GET /\xe9 HTTP/1.1", b"GET /health HTTP/1.1 ",
                 b"GET  /health   HTTP/1.1", b"GET /health HTTP/12345678901.1", b"GET /health HTTP/01.1", b"GET /" + b"a" * 70000 + b" HTTP/1.1", b"GET /health HTTP/+1.1",
                 b"A B C D", b"GET /health HTTP/3", b"GET\t/health\x0bHTTP/1.1", b"\x00\x01 x y"]:
        yield f"request line {line[:40]}", line + b"\r\n" + host + b"\r\n", False
        yield f"request line {line[:40]}, newlines", line + b"\n" + host.replace(b"\r", b"") + b"\n", False
    for h in [b"X: " + b"a" * 65530, b"X: " + b"a" * 65532, b"X: " + b"a" * 70000, b"\r\n".join([b"X: y"] * 98), b"\r\n".join([b"X: y"] * 99), b"\r\n".join([b"X: y"] * 120),
              b"no colon here", b" folded first", b"X: a\r\n b", b": empty", b"From x", b"X : y"]:
        yield f"headers {h[:20]}", b"GET /health HTTP/1.1\r\n" + host + h + b"\r\n\r\n", False
    for name in [b"evil.example.com", b"evil.example.com:80", b"", b" ", b"localhost", b"LOCALHOST:1", b"[::1]:80", b"1.2.3.4", b"127.0.0.1.nip.io", b"a.localhost", b"[fe80::1%en0]",
                 b"[fe80::1%]", b"\xe9.com", b"it's", b"a\"b'", b"a b", b"::1", b"1.2.3", b"01.2.3.4", b"localhost.", b"x\x7f", b"\xa0\xad"]:
        for line in [b"GET /", b"GET /health", b"POST /settings", b"PUT /x"]:
            yield f"{line} host {name}", line + b" HTTP/1.1\r\nHost: " + name + b"\r\n" + auth + b"\r\n", False
    for origin in [b"http://evil.example", b"null", b"http://127.0.0.1:@PORT@", b"http://localhost:3000", b"http://1.2.3.4", b"chrome-extension://x", b"HTTP://LOCALHOST", b"x", b"http://it's\xe9"]:
        for kind in [b"application/json", b"application/json; charset=utf-8", b"text/plain", b""]:
            for path, body in [(b"/v1/chat/completions", CHAT), (b"/settings", b'{"defaults": null}'), (b"/v1/nope", b"{}"), (b"/other", b"{}")]:
                yield f"{path} from {origin} as {kind}", post(path, body, b"Origin: " + origin, b"Content-Type: " + kind), False
    for a in [b"", b"Authorization: Bearer k\xe9y", b"Authorization: bearer  k\xc3\xa9y  ", b"Authorization: Bearer nope", b"x-api-key: k\xe9y", b"Authorization: Basic x\r\nx-api-key: k\xc3\xa9y",
              b"Authorization: Bearer", b"Authorization: Bearer \r\nx-api-key: k\xe9y"]:
        yield f"key {a}", b"GET /v1/nope HTTP/1.1\r\n" + host + a + b"\r\n\r\n", False
        yield f"key {a}, models", b"GET /v1/models HTTP/1.1\r\n" + host + a + b"\r\n\r\n", False
        yield f"key {a}, post", b"POST /v1/nope HTTP/1.1\r\n" + host + a + b"\r\nContent-Length: 2\r\n\r\n{}", False
    bodies = [b"", b"{}", b"[]", b"5", b"null", b"{nope", b"{\"a\": 1,}", b"\xff\xfe", b"{\"a\": \"\xe9\"}", b"\xef\xbb\xbf{}", b"\xef\xbb\xbf", "{}".encode("utf-16"), "{}".encode("utf-32"), "{}".encode("utf-16-be"),
              b"[" * 100000, b"{\"a\": \"\n\"}", b"{} x", b"{\"a\": 01}", b"\xe6\x97", b"  "]
    for body in bodies:
        for path in [b"/v1/nope", b"/settings", b"/v1/messages/nope", b"/"]:
            yield f"{path} body {body[:20]}", post(path, body, js), False
    for d in [b'{"temperature": 9}', b'{"seed": 1e30}', b'{"top_k": 5.0, "seed": 18446744073709551615}', b'{"x": 1}', b'5', b'[]', b'{"reasoning_effort": "low", "temperature": 1}', b'{"temperature": NaN}',
              b'{"max_tokens": 1.5}', b'{"max_tokens": true}', b"null", b'{"seed": null, "top_p": ""}']:
        yield f"settings {d}", post(b"/settings", b'{"defaults": ' + d + b"}", js), False
    for length in [b"-1", b"abc", b"", b"+2", b"0_2", b" 2 ", b"99999999999999", b"2.0", b"\xb2"]:
        yield f"length {length}", b"POST /v1/nope HTTP/1.1\r\n" + host + auth + b"Content-Length: " + length + b"\r\n\r\n{}", True
        yield f"length {length}, expected", b"POST /v1/nope HTTP/1.1\r\nExpect: 100-continue\r\n" + host + auth + b"Content-Length: " + length + b"\r\n\r\n{}", True
    yield "short body", post(b"/v1/nope", b"{}", length=50), True
    yield "unread body", post(b"/v1/chat/completions", b"x" * 3_000_000, b"Origin: http://evil.example"), False
    yield "unread get body", b"GET /health HTTP/1.1\r\n" + host + b"Content-Length: 2000000\r\n\r\n" + b"y" * 2_000_000, False
    yield "more than the body", post(b"/v1/nope", b"{}GET / HTTP/1.1\r\n\r\n", length=2), False
    chunk = b"POST /v1/nope HTTP/1.1\r\n" + host + auth + b"Transfer-Encoding: %s\r\n\r\n"
    for data in [b"2\r\n{}\r\n0\r\n\r\n", b"1\r\n{\r\n1\r\n}\r\n0\r\nX: y\r\n\r\n", b"2;x=y\r\n{}\r\n0\r\n\r\n", b"2\n{}\r\n0\r\n\r\n", b"zz\r\n", b"-1\r\n", b"\r\n", b"", b"2\r\n{}xx0\r\n\r\n", b"5\r\n{}",
                 b"0\r\n", b"0\r\nX: y\n\r\n", b"0\r\n" + b"X: y\r\n" * 64 + b"\r\n", b"0\r\n" + b"X: y\r\n" * 63 + b"\r\n", b"0x2\r\n{}\r\n0\r\n\r\n", b"+2\r\n{}\r\n0\r\n\r\n", b"FFFFFFFFFFFF\r\n{}",
                 b"2 \r\n{}\r\n0\r\n\r\n", b"1_0\r\n" + b" " * 14 + b"{}\r\n0\r\n\r\n", b"2" + b" " * 2000 + b"\r\n{}", b"2\r\n{}\r\n0\r\nX: " + b"a" * 9000 + b"\r\n\r\n", b"\xb2\r\n{}\r\n0\r\n\r\n"]:
        for te in [b"chunked", b"gzip, Chunked ", b"identity"]:
            yield f"chunks {data[:20]} as {te}", chunk % te + data, True
    pieces = [b"GET", b"POST", b" ", b"/", b"/health", b"/v1/nope", b"HTTP/1.1", b"HTTP/1.0", b"\r\n", b"\n", b"\r", b":", b"Host", b"localhost", b"evil.com", b"Content-Length: 2", b"{}", b"\t",
              b"\xe9", b"\x00", b"Transfer-Encoding: chunked", b"0\r\n\r\n", b"Origin: http://evil.com", b"\x0b", b"\x85", b"\xa0", b"From "]
    for i in range(n):
        raw = b"".join(rng.choice(pieces) for _ in range(rng.randrange(1, 14)))
        if rng.random() < 0.7:
            raw = rng.choice([b"GET /health HTTP/1.1\r\n", b"POST /v1/nope HTTP/1.1\r\n", b"GET /nope HTTP/1.1\r\n"]) + raw
        yield f"random {i} {raw}", raw + b"\r\n\r\n", True


def compare_answers(rng, n, key):
    py, pport = start([sys.executable, __file__, "--python-server", *([key.decode("latin-1")] if key else [])], r"ready: http://127\.0\.0\.1:(\d+)/")
    rs, rport = start([RUST, "serve", *([key.decode("latin-1")] if key else [])], r"^(\d+)$")
    bad = done = through = 0
    seen = {}
    try:
        for what, raw, half in requests(rng, n, key.decode("latin-1").encode() if key else None):
            a, b = ask(pport, raw, half), ask(rport, raw, half)
            done += 1
            status = (b.split(b" ", 2)[1:2] or [b"none"])[0] if b.startswith(b"HTTP/1.0 ") else b"bare" if b else b"none"
            seen[status.decode()] = seen.get(status.decode(), 0) + 1
            if b'{"through": ' in b:
                # the model's part: it is enough that Python let the request in too
                through += 1
                same = b.partition(b" OK")[0] == a.partition(b" OK")[0] if b.startswith(b"HTTP") else a.startswith(b"{")
            else:
                same = a == b
            if a == b"" and b"Nested too deeply" in b:
                same = True            # Python closes without an answer: its RecursionError is caught by nothing
            if not same:
                bad += 1
                if bad <= 12:
                    print(f"DIFFERS {what[:200]}\n  python {a[:700]}\n  rust   {b[:700]}")
        for p in (py, rs):
            assert p.poll() is None, "a server ended"
    finally:
        for p in (py, rs):
            p.send_signal(signal.SIGKILL)
            p.wait()
    print(f"answers{' with a key' if key else ''}: {done} compared ({through} let through), {bad} differ; statuses {dict(sorted(seen.items()))}")
    return bad


ODD = ["", " ", "a", "A", "é", "ß", "İ", ".", "..", "-", "_", ":", "::", "::1", "[::1]", "[", "]", "%", "%en0", "/", "//", "://", "http", "https", "localhost", ".localhost", "example.com",
       ".example.com", "evil", "127.0.0.1", "1.2.3.4", "01.2.3.4", "256.1.1.1", "fe80::1", "0", "80", "٣", "²", "8095", "*", ",", "none", "None", "null", "\n", "\t", "\u00a0", "\x1c", "日", "\u200b", "'", '"', "\\",
       "1:2:3:4:5:6:7:8", "::ffff:1.2.3.4", "app"]
NAMES = ["localhost", "127.0.0.1", "::1", "box", ".example.com"]


def number(rng):
    return rng.choice([0, 1, -1, 5, 64, 65, 4096, 4097, 2**64 - 1, 2**64, 10**30, 0.0, -0.0, 0.5, 1.0, 1.5, 2.0, 2.5, 20.0, 1e-7, 1e22, 1e400, -1e400, float("nan"), True, False, None, "", "x", "5", " 7 ", [], [1],
                       {}, rng.random(), rng.uniform(-3, 70), rng.randrange(-3, 5000)])


def text(rng, most=5):
    return "".join(rng.choice(ODD) for _ in range(rng.randrange(most)))


def value(rng, depth=2):
    r = rng.random()
    if depth and r < 0.2:
        return [value(rng, depth - 1) for _ in range(rng.randrange(4))]
    if depth and r < 0.4:
        return {text(rng, 3): value(rng, depth - 1) for _ in range(rng.randrange(4))}
    return text(rng) if r < 0.7 else number(rng)


def block(rng, keys):
    return {rng.choice(keys) if rng.random() < 0.97 else text(rng): number(rng) for _ in range(rng.randrange(4))}


SAMPLING = ["temperature", "top_p", "top_k", "min_p", "presence_penalty", "repetition_penalty", "frequency_penalty", "penalty_last_n", "seed", "repeat_penalty", "repeat_last_n"]
SHARED = ["temperature", "top_p", "top_k", "seed", "max_tokens", "reasoning_effort", "reasoning_budget_tokens"]


def body(rng):
    b = bytearray(json.dumps(value(rng), ensure_ascii=False).encode(rng.choice(["utf-8"] * 6 + ["utf-8-sig", "utf-16", "utf-32", "utf-16-be", "utf-32-le"])))
    if b and rng.random() < 0.4:
        b[rng.randrange(len(b))] = rng.randrange(256)
    return bytes(b)


def py_decode(b):
    return b.decode(json.detect_encoding(b), "surrogatepass")


def py_int(s, base):
    try:
        n = int(s, base)
    except ValueError:
        return None
    return str(min(max(n, -2**127), 2**127 - 1))


CALLS = {
    "host_name": (lambda r: [text(r)], server.host_name),
    "host_allowed": (lambda r: [r.choice([None, text(r)]), NAMES], lambda h, n: server.host_allowed(h, set(n))),
    "origin_allowed": (lambda r: [r.choice(["", "http://", "https://", "app://"]) + text(r), text(r), NAMES], lambda o, h, n: server.origin_allowed(o, h, set(n))),
    "key_matches": (lambda r: (lambda ks: [r.choice([r.choice(ks), r.choice(ks).encode().decode("latin-1"), text(r)]), ks])([text(r) or "k" for _ in range(r.randrange(1, 4))]), server.key_matches),
    "key_list": (lambda r: [r.choice([text(r), value(r)])], lambda v: server.key_list(server.api_key_of(v))),
    "allowed_hosts": (lambda r: [r.choice([None, text(r), [text(r) for _ in range(r.randrange(3))], value(r)]), text(r)], server.allowed_hosts_of),
    "gpu_list": (lambda r: [{"gpu": r.choice([number(r), [number(r) for _ in range(3)], "0,1", " 2, 3,", "1_0", [0, 1], "0, x"])}], server.gpu_list),
    "engine_silence_s": (lambda r: [{"engine_silence_s": number(r)}], lambda c: float(server.engine_silence_s(c))),
    "engine_args": (lambda r: [{"args": r.choice([[], ["-x"], ["--batch", "2"], ["--vision"]]), "parallel": number(r), **r.choice([{}, {"vision": {}}, {"vision": None}])}], server.engine_args),
    "sampling": (lambda r: [{"sampling": r.choice([block(r, SAMPLING)] * 9 + [number(r)])}], server.sampling_defaults_from_config),
    "clean_shared": (lambda r: [r.choice([block(r, SHARED)] * 9 + [number(r), {"reasoning_effort": r.choice(["low", "none", "max", "xhigh"])}])], server.clean_shared_defaults),
    "repr": (lambda r: [value(r)], repr),
    "int": (lambda r: ["".join(r.choice([" ", "+", "-", "_", "0", "1", "9", "f", "x", "0x", "\n", "0b"]) for _ in range(r.randrange(6))), r.choice([10, 16])], py_int),
    "decode": (lambda r: [body(r).decode("latin-1")], lambda s: py_decode(s.encode("latin-1"))),
}


def known(name, args, want, have):
    """The differences there are on purpose: refused at the start instead of failing later, or not a Rust string."""
    if "error" not in have:
        return False
    v = args[0]
    return (name == "engine_silence_s" and v[name] != v[name]) or (name == "gpu_list" and any(not 0 <= n < 2**32 for n in want.get("ok", []))) \
        or (name == "decode" and any("\ud800" <= c <= "\udfff" for c in want.get("ok", "")))


def compare_calls(rng, n):
    asked = []
    for name, (make, run) in CALLS.items():
        for _ in range(n):
            args = json.loads(json.dumps(make(rng)))
            try:
                want = {"ok": run(*args)}
            except (ValueError, TypeError, OverflowError, SystemExit) as e:
                want = {"error": str(e).removeprefix("[sfnx] ")}
            asked.append((name, args, want))
    lines = "".join(json.dumps([name, *args]) + "\n" for name, args, _ in asked)
    p = subprocess.run([RUST, "calls"], input=lines, capture_output=True, text=True, encoding="utf-8")
    got = [json.loads(x) for x in p.stdout.split("\n")[:-1]]
    assert len(got) == len(asked), p.stderr[-2000:]
    bad, words, refused = {}, {}, {}
    for (name, args, want), have in zip(asked, got, strict=True):
        refused[name] = refused.get(name, 0) + ("error" in want)
        if known(name, args, want, have):
            continue
        if ("error" in want) != ("error" in have) or ("ok" in want and json.dumps(want) != json.dumps(have)):
            bad.setdefault(name, []).append((args, want, have))
        elif want != have and "error" in want:
            words.setdefault(name, []).append((args, want, have))
    for name in CALLS:
        print(f"{name}: {n} compared ({refused[name]} refused), {len(bad.get(name, []))} differ, {len(words.get(name, []))} refused in other words")
    for title, found in [("DIFFERS", bad), ("WORDS", words)]:
        for name, l in found.items():
            for args, want, have in l[:3]:
                print(f"{title} {name} {json.dumps(args)[:300]}\n  python {json.dumps(want)[:300]}\n  rust   {json.dumps(have)[:300]}")
    return sum(map(len, bad.values()))


if __name__ == "__main__":
    if sys.argv[1:2] == ["--python-server"]:
        key = ["--api-key", sys.argv[2]] if len(sys.argv) > 2 else []
        sys.exit(server.main(["--engine", "mock", "--port", "0", "--tokenizer", str(ROOT / "data/tokenizer"), *key]))
    seed, n = int(sys.argv[1]) if len(sys.argv) > 1 else 1, int(sys.argv[2]) if len(sys.argv) > 2 else 400
    rng = random.Random(seed)
    bad = compare_calls(rng, n * 5) + compare_answers(rng, n, None) + compare_answers(rng, n // 4, "kéy".encode("latin-1"))
    sys.exit(bool(bad))
