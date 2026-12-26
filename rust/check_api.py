"""The API streams, the Responses request and structured output against the Python's, on random input: every chunk and
event, the collected answers, what is refused and why.  Random ids and clocks are compared by their shape.

  cargo build --release --example api && python rust/check_api.py [cases] [seed] [streams|responses|structured]
"""
import atexit
import collections
import json
import random
import re
import signal
import subprocess
import sys
import threading
import time
import types
import warnings
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path[:0] = [str(ROOT), str(ROOT / "front"), str(ROOT / "front/vendor")]
if sys.platform != "linux":            # front/lifeline.py needs Linux's prctl; nothing here starts a process
    sys.modules["front.lifeline"] = types.ModuleType("front.lifeline")
    sys.modules["front.lifeline"].popen = None
warnings.simplefilter("ignore")

from front import responses, server, structured  # noqa: E402
from front.frontend import Event, ToolCall  # noqa: E402

TEXTS = ["", "a", " ", "\n", "Hello, world. ", "é漢😀", "\"q\" \\ \x01", "</think>", "{\"n\": 3}", "```json\n", "}", "{", "null", "x" * 50]
ARGS = [{}, {"cmd": "ls"}, {"input": "*** Begin"}, {"input": 5}, {"n": 1.5, "l": [1, None, True], "é": {"k": "v\n"}}, {"n": 3},
        {"url": "u", "render": False}]
SEEN = collections.Counter()


# ---------------------------------------------------------------- comparing
IDS = re.compile(r'"(chatcmpl-|msg_|resp_|rs_|fc_|ctc_)([0-9a-f]+)"')


def shape(text):
    """Ids by their first appearance and length, clocks as a word."""
    seen = {}
    text = IDS.sub(lambda m: f'"{m[1]}{len(m[2])}#{seen.setdefault(m[0], len(seen))}"', text)
    return re.sub(r'"(created|created_at|completed_at)": \d{10}\b', r'"\1": "now"', text)


def words(text):
    """The sentences whose end is another library's wording."""
    text = re.sub(r'(failed the JSON Schema at |invalid (?:response_|text\.)format schema: |could not validate structured output: '
                  r'|unknown reasoning effort)(?:[^"\\]|\\.)*', r"\1..", text)
    return re.sub(r"(malformed \(\w+: )(?:[^\"\\]|\\.)*", r"\1..", text) if LOOSE else text


LOOSE, SHOW = False, 3


def dumps(v):
    return json.dumps(v, ensure_ascii=False)


MEMORY_MAX, SILENT_MAX = 1 << 20, 60      # KiB, seconds


def watch(p, heard, why):
    """Kills the child when it grows too large or says nothing for too long (macOS has no `ulimit -v`)."""
    while p.poll() is None:
        rss = subprocess.run(["ps", "-o", "rss=", "-p", str(p.pid)], capture_output=True, text=True).stdout.strip()
        if rss and int(rss) > MEMORY_MAX:
            why.append(f"killed at {int(rss) >> 10} MiB")
        elif time.monotonic() - heard[0] > SILENT_MAX:
            why.append(f"killed after {SILENT_MAX} s without an answer")
        if why:
            return p.kill()
        time.sleep(.1)


def feed(p, cases):
    try:
        for c in cases:
            p.stdin.write((dumps(c) + "\n").encode())
        p.stdin.close()
    except BrokenPipeError:                # it ended early: said by the reader
        pass


def rust(cases):
    exe = ROOT / "rust/target/release/examples/api"
    p, out, heard, why = subprocess.Popen([exe], stdin=subprocess.PIPE, stdout=subprocess.PIPE), [], [time.monotonic()], []
    atexit.register(p.kill)
    signal.signal(signal.SIGTERM, lambda *_: sys.exit(1))
    threading.Thread(target=watch, args=(p, heard, why), daemon=True).start()
    threading.Thread(target=feed, args=(p, cases), daemon=True).start()
    try:
        for line in p.stdout:
            heard[0] = time.monotonic()
            out.append(line.decode().rstrip("\n"))
    finally:
        p.kill() if sys.exc_info()[0] else p.wait()
    if p.returncode or len(out) != len(cases):
        print(f"the Rust side ended with {p.returncode} {why} after {len(out)} of {len(cases)} cases, on:\n  {dumps(cases[min(len(out), len(cases) - 1)])[:3000]}")
        sys.exit(1)
    return out


def compare(name, cases, wants):
    bad = 0
    for case, want, got in zip(cases, wants, rust(cases)):
        a, b = words(shape(dumps(want))), words(shape(got))
        if a != b:
            bad += 1
            if bad <= 4:
                k = next((k for k, (x, y) in enumerate(zip(a, b)) if x != y), min(len(a), len(b)))
                print(f"DIFFERS {name} on {dumps(case)[:1500]}\n  python ..{a[max(0, k - 150):k + 200]}\n  rust   ..{b[max(0, k - 150):k + 200]}")
    print(f"{name}: {len(cases)} cases, {bad} differ", flush=True)
    return bad


# ---------------------------------------------------------------- the streams
def events(r, names):
    """A reply's events: mostly as the parser makes them, sometimes in an order it never would."""
    out, n = [], 0
    for _ in range(r.randrange(7)):
        k = r.random()
        if k < .25:
            out += [["reasoning", r.choice(TEXTS)] for _ in range(r.randrange(1, 4))]
        elif k < .5:
            out += [["content", r.choice(TEXTS)] for _ in range(r.randrange(1, 4))]
        elif k < .6:
            out.append(["ping"])
        else:
            n += 1
            cid, name, args = f"call_{n}", r.choice(names), r.choice(ARGS)
            if k < .75:
                out.append(["tool_call", cid, name, args])
                SEEN["whole call"] += 1
                continue
            text = json.dumps(args)
            out.append(["tool_start", cid, name])
            whole = r.random() < .7
            cut = len(text) if whole else r.randrange(len(text) + 1)
            at = 0
            while at < cut:
                step = r.randrange(1, 9)
                out.append(["tool_args", cid, text[at:min(cut, at + step)]])
                at += step
                if r.random() < .1:
                    out.append(["ping"])
                if r.random() < .02:
                    out.append([r.choice(["content", "reasoning"]), r.choice(TEXTS)])
            if whole:
                out.append(["tool_call", cid, name, args])
            SEEN["streamed call" if whole else "unfinished call"] += 1
    done = {"finish": r.choice(["stop", "stop", "stop", "length", "cancel"]), "completion_tokens": r.randrange(200),
            "reasoning_tokens": r.randrange(20)}
    if r.random() < .5:
        done["reused"] = r.choice([0, 1, 5, 9, 10, 11, 5000])
    if r.random() < .3:
        done["timings"] = r.choice([{}, {"prompt_n": 3, "prompt_ms": 12.5, "predicted_per_second": 1e-7}])
    if r.random() < .2:
        done["stop_sequence"] = r.choice(["", "END", "\n"])
    for k in ("finish", *(k for k in ("timings", "stop_sequence") if done.get(k) is not None)):
        SEEN[f"{k} {done[k] if k == 'finish' else ''}".strip()] += 1
    return out + [["done", done]]


def as_run(evs):
    for e in evs:
        if e[0] == "ping":
            yield "ping", None
        elif e[0] == "done":
            yield "done", dict(e[1])
        elif e[0] in ("reasoning", "content"):
            yield "event", Event(e[0], e[1])
        else:
            call = ToolCall(e[2] if e[0] != "tool_args" else "", e[3] if e[0] == "tool_call" else {})
            call.id = e[1]
            yield "event", Event(e[0], e[2] if e[0] == "tool_args" else "", call=call)


def body(message, kind="invalid_request_error", param=None, code=None):
    return responses.error_body(message, kind, param, code)


def drain(items, sent):
    """Everything sent, and the structured error that ended it."""
    try:
        for i in items:
            if i is not None:
                sent.append(i)
    except structured.StructuredOutputError as e:
        SEEN["structured error"] += 1
        return body(str(e), "structured")
    return None


def stream_case(r):
    n, evs = r.choice([0, 1, 10, 4000]), events(r, ["f", "écrit"])
    svc = types.SimpleNamespace(model="m", run=lambda *a, **k: as_run(evs))
    case = {"prompt_tokens": n, "events": evs}
    if r.random() < .5:
        sent = []
        for i in server.anthropic_events(svc, {}, range(n), True, None, 5, None):
            if i is not None:
                assert i[0] == i[1]["type"]
                sent.append(i[1])
        copy = json.loads(json.dumps(sent))
        whole = server.anthropic_collect([(e["type"], e) for e in copy])
        SEEN["anthropic"] += 1
        SEEN["anthropic " + whole["stop_reason"]] += 1
        return {"op": "anthropic", **case}, {"sent": sent, "error": None, "whole": whole}
    chunks, format = server.openai_chunks(svc, {}, range(n), True, None, 5, None), None
    SEEN["openai"] += 1
    if r.random() < .4:
        SEEN["openai structured"] += 1
        format = r.choice([{"type": "json_object"}, {"type": "json_schema", "json_schema": {"name": "n", "schema": {
            "type": "object", "properties": {"n": {"type": "integer"}}, "required": ["n"]}}}])
        if r.random() < .6:
            evs[:] = [e for e in evs if e[0] != "content"]
            text = r.choice(['{"n": 3}', '{"n": 3}', '{"n":3.0, "é":"\\u00e9"}', '{"m": 1}', 'so:\n```json\n{"n": 4}\n``` ok'])
            evs[-1:-1] = [["content", text[:4]], ["content", text[4:]]]
        chunks = server.structured_chunks(chunks, structured.prepare_format(format, [])[1])
    sent = []
    error = drain(chunks, sent)
    whole = None if error else server.openai_collect(json.loads(json.dumps(sent)))
    if whole:
        SEEN["openai " + whole["choices"][0]["finish_reason"]] += 1
    return {"op": "openai", "format": format, **case}, {"sent": sent, "error": error, "whole": whole}


# ---------------------------------------------------------------- the Responses API
ODD = [None, "", 5, 0, True, False, 1.5, [], {}, ["x"], {"a": 1}, "text", "it's", 'q"\'', "\x00\u200b\u3000"]
SCHEMA = {"type": "object", "properties": {"n": {"type": "integer"}, "cmd": {"type": "string"}}, "additionalProperties": False}


def odd(r, good, p=.02):
    return r.choice(ODD) if r.random() < p else good


def content(r):
    k = r.random()
    if k < .4:
        return r.choice(TEXTS)
    if k < .45:
        return r.choice(ODD)
    parts = []
    for _ in range(r.randrange(4)):
        kind = r.choice(["input_text", "output_text", "text", "summary_text", "reasoning_text", "refusal", "input_image", "string", "bad"])
        if kind == "string":
            parts.append(r.choice(TEXTS))
        elif kind == "bad" and r.random() < .2:
            parts.append(r.choice([5, None, {"type": "input_file"}, {"type": r.choice(ODD)}, {}, []]))
        elif kind == "input_image":
            parts.append({"type": r.choice([kind, "image_url"]), "image_url": odd(r, r.choice(["data:x", {"url": "http://x/y.png"}, {"url": None}]), .1)})
        elif kind == "refusal":
            parts.append({"type": kind, "refusal": odd(r, r.choice(TEXTS))})
        elif kind != "bad":
            parts.append({"type": kind, "text": odd(r, r.choice(TEXTS))})
    return parts


def encrypted(r):
    import base64
    good = "strata.r1:" + base64.b64encode(dumps({"text": r.choice(TEXTS)}).encode()).decode()
    return r.choice([good, good, good, good, "gAAAA", "strata.r1:!!", "strata.r1:", "strata.r1:e30=", "strata.r1:NQ==", "strata.r1:e30", "strata.r1:/w==", 5, None]) \
        if r.random() < .3 else good


def item(r):
    k, cid = r.random(), r.choice(["c1", "c2", "c3", "c4", None, "", 7]) if r.random() < .97 else r.choice(ODD)
    if k < .3:
        m = {"role": r.choice(["user", "user", "assistant", "system", "developer"]), "content": content(r)}
        if r.random() < .7:
            m = {"type": "message", **m}
        return m if r.random() < .98 else {**m, "role": r.choice(ODD)}
    if k < .45:
        m = {"type": "reasoning", "summary": []}
        if r.random() < .6:
            m["content"] = odd(r, [r.choice([{"type": "reasoning_text", "text": odd(r, r.choice(TEXTS))}, {"type": "text"}, "s", {"type": "x"}])
                                   for _ in range(r.randrange(3))], .05)
        if r.random() < .5:
            m["encrypted_content"] = encrypted(r)
        return m
    if k < .65:
        args = r.choice(['{"cmd": "a"}', '{"a', "", " \n", None, "[1, 2.50]", '"s"', {"x": 1}, "null", '{"k": NaN, "k": 2}'])
        m = {"type": "function_call", "name": odd(r, r.choice(["f", "exec"])), "arguments": odd(r, args), "call_id": cid}
        if r.random() < .3:
            m["namespace"] = odd(r, "ns", .1)
        return m
    if k < .72:
        return {"type": "custom_tool_call", "name": "patch", "input": odd(r, "*** Begin", .2), "call_id": cid}
    if k < .92:
        return {"type": r.choice(["function_call_output", "custom_tool_call_output"]), "call_id": cid,
                "output": r.choice([content(r), {"ok": True, "n": 1.0}])}
    if k < .97:
        return {"type": "additional_tools", **({"tools": odd(r, [tool(r)], .2)} if r.random() < .8 else {})}
    return r.choice([{"type": "item_reference", "id": "x"}, {"type": "web_search_call"}, {"type": r.choice(ODD)}, {}, 5, "s", None])


def function(r):
    t = {"type": "function", "name": odd(r, r.choice(["f", "exec", "read", "write"]), .01)}
    if r.random() < .6:
        t["description"] = odd(r, "Does it.")
    if r.random() < .8:
        t["parameters"] = odd(r, r.choice([SCHEMA, {"type": "object"}, {"type": "object", "properties": {}}]), .03)
    if r.random() < .4:
        t["strict"] = r.random() < .8
        if t["strict"] and r.random() < .05:
            t["parameters"] = r.choice([{"type": "string"}, {"type": "object", "properties": 5}, {"type": "object", "$ref": "http://x"}])
    return t


def tool(r):
    k = r.random()
    if k < .5:
        return function(r)
    if k < .65:
        t = {"type": "custom", "name": "patch", "description": odd(r, "Patch.", .05)}
        if isinstance(t["description"], list):         # Python's += writes into the client's own list
            t["description"] = 7
        if r.random() < .6:
            t["format"] = odd(r, {"type": "grammar", "syntax": odd(r, "lark"), "definition": odd(r, "start: x", .1)}, .1)
        return t
    if k < .85:
        members = [function(r) for _ in range(r.randrange(3))]
        if r.random() < .3:
            members = [{k: v for k, v in m.items() if k != "type"} for m in members]
        if r.random() < .05:
            members.append(r.choice([5, "s", {"type": "namespace"}, {"type": None, "name": "x"}, {"type": "custom", "name": "c"}]))
        t = {"type": "namespace", "name": odd(r, r.choice(["ns", "mcp__fs"])), "tools": odd(r, members, .03)}
        if r.random() < .6:
            t["description"] = odd(r, "Many.")
        return t
    if k < .98:
        return {"type": r.choice(["web_search", "file_search", "mcp", "something_new"])}
    return r.choice([5, None, "s", {}, {"type": r.choice(ODD)}])


def request(r):
    q = {"model": "m"}
    if r.random() < .4:
        q["instructions"] = odd(r, r.choice(["Be brief.", "", [{"type": "input_text", "text": "I"}]]), .05)
    if r.random() < .99:
        q["input"] = odd(r, r.choice(TEXTS), .1) if r.random() < .15 else [item(r) for _ in range(r.randrange(1, 9))]
    if r.random() < .7:
        q["tools"] = odd(r, [tool(r) for _ in range(r.randrange(5))])
    if r.random() < .3:
        q["tool_choice"] = r.choice(["auto", "none", "required", None, {"type": "function", "name": "f"}])
    if r.random() < .3:
        q["reasoning"] = odd(r, {"effort": odd(r, r.choice(["low", "high", "none", "minimal", None, ""]), .05), "summary": "auto"}, .05)
    if r.random() < .1:
        q["reasoning_effort"] = r.choice(["low", "none", False, "", "huge"])
    if r.random() < .1:
        q["chat_template_kwargs"] = r.choice([{"enable_thinking": False}, {"enable_thinking": True}, {"reasoning_effort": "high"}, 5,
                                              {"reasoning_effort": "low", "enable_thinking": 0}, {"enable_thinking": False, "reasoning_effort": "low"}])
    if r.random() < .3:
        schema = r.choice([SCHEMA, SCHEMA, {"type": "array"}, {"type": "object", "properties": {"n": {"type": "bad"}}}])
        format = {"type": "json_schema", "name": odd(r, "n", .05), "schema": schema, "strict": odd(r, True, .05), "description": "d"}
        q["text"] = odd(r, {"format": odd(r, r.choice([{"type": "text"}, {"type": "json_object"}, format, format, format, {}]), .05)}, .05)
    if r.random() < .3:
        q["max_output_tokens"] = r.choice([1, 100, None, 100, 100, 0, -1, True, 1.0, "5"])
    if r.random() < .3:
        q["include"] = r.choice([["reasoning.encrypted_content"], [], "reasoning.encrypted_content", ["x"]])
    for key in ("previous_response_id", "conversation", "background", "prompt"):
        if r.random() < .03:
            q[key] = r.choice([None, "", False, "x", {"id": "y"}])
    for key, v in (("temperature", 0.5), ("top_p", 1), ("parallel_tool_calls", False), ("metadata", {"a": "b"}), ("store", True)):
        if r.random() < .2:
            q[key] = v
    return q


def response_case(r):
    req, n, evs = json.loads(json.dumps(request(r))), r.choice([1, 10, 4000]), events(r, ["f", "exec", "ns.f", "ns__f", "mcp__fs__read", "patch", "other"])
    effort, shared = r.choice([None, None, "low"]), {"max_tokens": 77} if r.random() < .3 else {}
    if r.random() < .3:
        evs = [e for e in evs if e[0] in ("reasoning", "ping", "done")]
        evs[-1:-1] = [["content", r.choice(['{"n": 3}', '{"n": "x"}', '{"cmd": "s", "n": 1}'])]]
    case = {"op": "responses", "req": json.loads(json.dumps(req)), "effort": effort, "max_tokens": shared.get("max_tokens"), "prompt_tokens": n, "events": evs}
    read = {}

    def prepare(messages, tools, kw, max_new, cancel=None):
        read.update(messages=messages, tools=tools, kw=kw)
        return range(n), True, max_new
    svc = types.SimpleNamespace(model="m", shared=shared, effort_default=lambda: effort, reasoning_budget=lambda q: None, load=lambda: None,
                                prepare=prepare, hosted_tools_noted=set(responses.HOSTED_TOOLS) | {"something_new", "", "text", "it's", 'q"\'', "\x00\u200b\u3000"})
    handler = server.make_handler(svc)
    me = types.SimpleNamespace(_no_local_images=lambda m: None)
    try:
        _, _, tools, _, asm, validator, req = handler._responses_prepare(me, req)
    except responses.ResponsesError as e:
        SEEN["refused: " + re.sub(r"'.*?'|\d+", "_", str(e))[:60]] += 1
        return case, {"refused": e.body()}
    except (ValueError, TypeError, KeyError, AttributeError, IndexError) as e:
        SEEN[f"malformed: {type(e).__name__}"] += 1
        m = str(e) if isinstance(e, ValueError) else f"the request is malformed ({type(e).__name__}: {e})"
        return case, {"refused": body(m)}
    SEEN["read"] += 1
    for name, there in (("with a format", validator), ("with strict tools", asm.call_validators), ("encrypted", asm.encrypted), ("with tools", tools)):
        SEEN[name] += bool(there)
    sent, error = [*asm.start(), asm.in_progress()], None
    try:
        for kind, x in as_run(evs):
            if kind == "event":
                sent += asm.feed(x)
            elif kind == "done" and x["finish"] != "cancel":
                sent += asm.finish(x, lambda text, finish: structured.validated_json(text, validator, finish))
    except structured.StructuredOutputError as e:
        SEEN["structured error"] += 1
        error = body(str(e), "structured")
        sent.append(asm.failed(str(e), "structured_output_failed"))
    for e in sent:
        SEEN[e["type"]] += 1
        if e["type"] == "response.output_item.added":
            SEEN["item " + e["item"]["type"]] += 1
    whole = responses.collect(sent) if "response" in sent[-1] else None
    skipped = responses.request_tools(case["req"])[2]
    return case, {"sent": sent, "error": error, "whole": whole, "read": [read["messages"], read["tools"], read["kw"], skipped, req]}


# ---------------------------------------------------------------- structured output
KEYS = ["a", "b", "c", "é", "x-1"]
PATTERNS = [r"^\d+$", r"^[a-z]+$", r"\w+\s\w", "^a|b$", r"^(foo|bar)$", "^a", "^$", r"\bfoo\b", r"[^\W\d]", r"^.{2,3}$", r"(a)\1", r"(?i)FOO", r"^\S+@\S+\.\w+$",
            r"\.", r"[\]x-]", r"(?P<n>a)(?P=n)", r"a{,2}b", r"\Aab?\Z", r"(?<!a)b", r"x{", r"[\s-]", r"\Ba", r"(?:ab)+?", r"\u00e9"]
BAD_PATTERNS = ["[", "(", r"\p{L}", "(?<n>a)", "a**", "*a", r"\y", "[b-a]", "a{3,1}", ")", r"\cA"]
STRINGS = ["", "a", "ab", "foo", "a foo b", "bar", "12", "١٢", "a\n", "12\n", "é", "é x", "aa", "x@y.zz", "b", "FOO", "x{", "]", "😀😀", "\x1c", "a\x1cb"]
NUMBERS = [0, 1, -1, 2, 3, 3.0, 1.5, 0.3, 0.1, 0.01, 1e300, 2 ** 53 + 1, 2 ** 64, 2 ** 64 + 1, 10 ** 30, -0.0, 1e-5, 4.35, 7]


def value(r, depth=2):
    k = r.randrange(8 if depth else 5)
    if k == 0:
        return r.choice([None, True, False])
    if k < 3:
        return r.choice(NUMBERS)
    if k < 5:
        return r.choice(STRINGS)
    if k == 5:
        return [value(r, depth - 1) for _ in range(r.randrange(4))]
    return {r.choice(KEYS): value(r, depth - 1) for _ in range(r.randrange(4))}


def schema(r, draft, depth=3):
    """A random schema of the draft; `s` picks its shape."""
    sub = lambda: schema(r, draft, depth - 1)                                              # noqa: E731
    if draft > 4 and r.random() < .04:
        return r.random() < .7
    k = r.random()
    s = {}
    if r.random() < .06:
        return {"$ref": r.choice(["#/$defs/d1", "#/$defs/d2", "#/$defs/d1", "#", "#/$defs/none", "#/$defs/d%31", "#named"]),
                **({"type": "string"} if r.random() < .2 else {})}
    if k < .2 or depth == 0:
        s["type"] = r.choice(["string", "integer", "number", "boolean", "null", ["string", "null"], ["integer", "boolean"]])
        for key, v in (("minLength", r.randrange(3)), ("maxLength", r.randrange(4)), ("pattern", r.choice(PATTERNS)), ("minimum", r.choice(NUMBERS)),
                       ("maximum", r.choice(NUMBERS)), ("multipleOf", r.choice([1, 2, 0.1, 0.01, 1.5, 3])), ("format", r.choice(["date", "email", "nope"]))):
            if r.random() < .15:
                s[key] = v
        if draft > 4 and r.random() < .1:
            s[r.choice(["exclusiveMinimum", "exclusiveMaximum"])] = r.choice(NUMBERS)
        if draft == 4 and r.random() < .1:
            s["exclusiveMinimum"] = True
            s.setdefault("minimum", 1)
    elif k < .25:
        s["enum"] = [value(r, 1) for _ in range(r.randrange(1, 4))]
    elif k < .3 and draft > 4:
        s["const"] = value(r, 1)
    elif k < .65:
        s["type"] = "object"
        s["properties"] = {x: sub() for x in r.sample(KEYS, r.randrange(4))}
        if r.random() < .5:
            s["required"] = r.sample(KEYS, r.randrange(1, 3))
        if r.random() < .5:
            s["additionalProperties"] = False if r.random() < .7 else sub()
        if r.random() < .15:
            s["patternProperties"] = {r.choice(PATTERNS): sub()}
        if r.random() < .1:
            s[r.choice(["minProperties", "maxProperties"])] = r.randrange(3)
        if r.random() < .1 and draft > 4:
            s["propertyNames"] = {"pattern": r.choice(PATTERNS)}
        if r.random() < .1:
            s["dependencies" if draft < 19 else "dependentRequired"] = {"a": ["b"]}
        if r.random() < .06 and draft >= 19:
            s["dependentSchemas"] = {"a": sub()}
        if r.random() < .1 and draft >= 19:
            s["unevaluatedProperties"] = False
    elif k < .8:
        s["type"] = "array"
        if draft == 20 and r.random() < .3:
            s["prefixItems"] = [sub(), sub()]
        elif draft < 20 and r.random() < .3:
            s["items"] = [sub(), sub()]
            if r.random() < .5:
                s["additionalItems"] = False if r.random() < .5 or draft > 4 else {"type": "string"}
        if "items" not in s and r.random() < .8:
            s["items"] = sub()
        for key, v in (("minItems", r.randrange(3)), ("maxItems", r.randrange(4)), ("uniqueItems", r.random() < .8)):
            if r.random() < .2:
                s[key] = v
        if draft > 4 and r.random() < .15:
            s["contains"] = sub()
            if draft >= 19 and r.random() < .5:
                s[r.choice(["minContains", "maxContains"])] = r.randrange(3)
        if r.random() < .1 and draft >= 19:
            s["unevaluatedItems"] = False
    elif k < .95:
        s[r.choice(["anyOf", "oneOf", "allOf"])] = [sub() for _ in range(r.randrange(1, 4))]
        if r.random() < .3:
            s["type"] = "object"
    elif draft >= 7 and r.random() < .6:
        s.update({"if": sub(), "then": sub(), "else": sub()})
    else:
        s["not"] = sub()
    if r.random() < .03:
        s[r.choice(["default", "examples", "title", "x-own"])] = r.choice([["y"], "z"]) if draft == 4 else ["y"]
    return s


def fit(r, s, root, depth=6):
    """A value the schema is likely to take."""
    if not isinstance(s, dict) or depth == 0 or r.random() < .04:
        return value(r, 1)
    if "$ref" in s:
        return fit(r, root.get("$defs", {}).get(s["$ref"][-2:], root), root, depth - 1)
    for key in ("anyOf", "oneOf", "allOf"):
        if key in s:
            return fit(r, r.choice(s[key]), root, depth - 1)
    if "const" in s or "enum" in s:
        return s["const"] if "const" in s else r.choice(s["enum"])
    kind = s.get("type")
    kind = r.choice(kind) if isinstance(kind, list) else kind
    if kind == "object":
        out = {x: fit(r, v, root, depth - 1) for x, v in s.get("properties", {}).items() if r.random() < .8 or x in s.get("required", ())}
        for x in s.get("required", ()):
            if r.random() < .95:
                out.setdefault(x, value(r, 1))
        if r.random() < .1:
            out[r.choice(KEYS)] = value(r, 1)
        return out
    if kind == "array":
        items = s.get("prefixItems") or (s["items"] if isinstance(s.get("items"), list) else [])
        rest = s.get("items") if isinstance(s.get("items"), dict) else {}
        return [fit(r, items[i] if i < len(items) else rest, root, depth - 1) for i in range(r.randrange(4))]
    return {"string": lambda: r.choice(STRINGS), "integer": lambda: r.choice(NUMBERS[:6]), "number": lambda: r.choice(NUMBERS),
            "boolean": lambda: r.random() < .5, "null": lambda: None}.get(kind, lambda: value(r))()


DRAFTS = {4: "http://json-schema.org/draft-04/schema#", 6: "http://json-schema.org/draft-06/schema#", 7: "http://json-schema.org/draft-07/schema#",
          19: "https://json-schema.org/draft/2019-09/schema", 20: "https://json-schema.org/draft/2020-12/schema"}


def spoil(r, s):
    """Breaks one keyword somewhere in the schema."""
    nodes = []

    def walk(n):
        if isinstance(n, dict):
            nodes.append(n)
            for v in n.values():
                walk(v)
        elif isinstance(n, list):
            for v in n:
                walk(v)
    walk(s)
    key, v = r.choice([("type", "bad"), ("type", 5), ("required", "a"), ("minLength", -1), ("minLength", 1.5), ("minLength", 2.0), ("pattern", r.choice(BAD_PATTERNS)),
                       ("properties", []), ("anyOf", []), ("enum", 5), ("multipleOf", 0), ("items", 5), ("minimum", "1"), ("additionalProperties", 5),
                       ("$ref", "http://x/y"), ("$ref", "other.json"), ("uniqueItems", 1), ("required", ["a", "a"]), ("minimum", float("nan")),
                       ("patternProperties", {r.choice(BAD_PATTERNS): {}}), ("$id", "http://x/y"), ("$comment", 5), ("$ref", 5), ("$anchor", "1 2")])
    r.choice(nodes)[key] = v


JSONISH = ['{"x":NaN}', '{"x":1,"x":2}', '{"x":1e999}', "[]", "5", "", " ", "no json", '{"x":', '{"x": {"a": -Infinity}}', '{"a":1,"b":{"c":1,"c":2},"a":NaN}',
           '{"a" 1}', '{"a":1,}', '{"a":01}', '{"a":"\t"}', '{"a":"}"} x', '```\n{"a":1}\n```', "```{}", '```json\n{"a": "```"}\n```', "\u3000{}\x1c", '{"a":[1,{"b":2.50}]}',
           '{"a":"\\"}"}', '{a}', '{"a":"\\u00e9\\n/\\/"}', '{"a":1e2,"b":-0,"c":-0.0,"d":1E400}', '{"a":nul}', '{"":0,"":1}', '{"a":Infinity,"a":1}', "{}{}", '{"a":[1,]}']


def tables():
    """One keyword at a time against every value, and every odd text: the random schemas seldom come down to one."""
    formats = [({"pattern": p}, STRINGS) for p in PATTERNS]
    formats += [({"multipleOf": n}, NUMBERS) for n in (1, 2, 3, .1, .01, 1.5, 1e-5, 1e300, 7.0)]
    formats += [({"type": t}, [*NUMBERS, *STRINGS[:2], None, True, [], {}]) for t in ("integer", "number", "string", "null", "boolean", "array", "object")]
    for draft in DRAFTS.values():
        for schema, values in formats:
            whole = {"$schema": draft, "type": "object", "properties": {"a": schema}}
            yield {"type": "json_schema", "json_schema": {"name": "n", "schema": whole}}, [dumps({"a": v}) for v in values]
    yield {"type": "json_object"}, JSONISH


def structured_case(r, table=None):
    k, draft = r.random(), r.choice([4, 6, 7, 19, 20, 20, 20, 20])
    if table:
        format, answers = table
    elif k < .1:
        format = r.choice([None, {"type": "text"}, {"type": "json_object"}, {"type": "json_object"}, [], 5, "s", {"type": "x"}, {}, {"type": "json_schema"},
                           {"type": "json_schema", "json_schema": {"schema": {"type": "object"}}}, {"type": "json_schema", "json_schema": {"name": "x", "schema": 5}},
                           {"type": "json_schema", "json_schema": {"name": "x", "strict": "true", "schema": {"type": "object"}}}])
        answers = [r.choice(JSONISH) for _ in range(6)]
    else:
        s = schema(r, draft)
        if not isinstance(s, dict) or (r.random() < .85 and not structured._only_objects(s, s)):
            s = {"type": "object", "properties": {"a": s, "b": schema(r, draft, 2)}, "required": ["a"]}
        s["$defs"] = {"d1": schema(r, draft, 2), "d2": schema(r, draft, 1)}
        if r.random() < .1 and isinstance(s["$defs"]["d1"], dict) and draft >= 19:
            s["$defs"]["d1"]["$anchor"] = "named"
        if draft != 20 or r.random() < .2:
            s["$schema"] = DRAFTS[draft]
        elif r.random() < .05:
            s["$schema"] = r.choice(["http://example.com/own", "https://json-schema.org/draft-07/schema#", None])
        s = json.loads(json.dumps(s))
        answers = [dumps(fit(r, s, s)) if r.random() < .9 else dumps(value(r)) for _ in range(6)]
        if r.random() < .12:
            spoil(r, s)
        format = {"type": "json_schema", "json_schema": {"name": "n", "schema": s, "strict": True}}
    answers = [[a, "stop" if r.random() < .98 else r.choice(["length", "tool_calls"])] for a in answers]
    with_tools = r.random() < .2
    case = {"op": "format", "format": format, "with_tools": with_tools, "answers": answers}
    try:
        messages, validator = structured.prepare_format(format, [], with_tools)
    except ValueError as e:
        SEEN["refused: " + str(e)[:52]] += 1
        return case, {"refused": body(str(e))}
    except (TypeError, AttributeError, KeyError) as e:
        SEEN["malformed"] += 1
        return case, {"refused": body(str(e))}
    out = []
    for a, finish in answers if validator else []:
        try:
            out.append(["ok", structured.validated_json(a, validator, finish)])
        except structured.StructuredOutputError as e:
            m = str(e)
            out.append(["bad", m])
            if "Schema at" in m:                       # every place the answer is wrong, to know Rust's choice among them
                value_ = json.loads(structured._extract_json(a))
                places = set()
                try:
                    places.update("/" + "/".join(map(str, x.absolute_path)) for x in validator.iter_errors(value_))
                except Exception:                          # a later part of the check that cannot be done
                    places.add("cannot be told")
                out[-1].append(sorted(places))
        SEEN["answer " + (out[-1][0] if out[-1][0] == "ok" else re.split(r"[:(/]", out[-1][1])[0])] += 1
    return case, {"messages": messages, "answers": out if validator else None}


def known(case, want, got):
    """The differences that stay: what the checker's library, or Python's, does its own way."""
    spec = case["format"].get("json_schema", {}) if isinstance(case["format"], dict) else {}
    draft = str(spec.get("schema", {}).get("$schema"))
    if isinstance(want, dict):
        if m := re.search("refers back to itself|grows too large", dumps(got)):
            return f"refused: {m[0]}"
        if "refused" in got and re.search(r"draft-0[467]/", draft):
            return "a bad keyword in a place the draft does not define: refused here at once, by Python never or on use"
    elif re.search(r"1844674407370955161[67]", dumps([spec, want])):
        return "integers past 64 bits, compared as floats"
    elif "2019-09" in draft and "Unevaluated" in want[1]:
        return "2019-09's unevaluated beside additionalProperties, which Python gets wrong"
    return None


def compare_structured(cases, wants):
    bad, other, texts = collections.Counter(), collections.Counter(), {}
    shown = collections.Counter()
    for case, want, got in zip(cases, wants, map(json.loads, rust(cases))):
        def differs(kind, *what):
            bad[kind] += 1
            if shown[kind] < SHOW:
                shown[kind] += 1
                print(f"DIFFERS ({kind}) {dumps(case['format'])[:1200]}\n   " + "\n   ".join(dumps(w)[:400] for w in what))
        if "refused" in want or "refused" in got:
            if ("refused" in want) != ("refused" in got) and (why := known(case, want, got)):
                other[why] += 1
                continue
            if ("refused" in want) != ("refused" in got):
                differs("refused by one side", want.get("refused"), got.get("refused"))
            elif words(dumps(want)) != words(dumps(got)) and "not JSON compliant" not in dumps(got):   # said first here
                differs("the refusal", want, got)
            continue
        if want["messages"] != got["messages"]:
            differs("the prompt", want["messages"], got["messages"])
        for (text, _), w, g in zip(case["answers"], want["answers"] or [], got["answers"] or []):
            if w[0] != g[0] and "could not validate" in dumps([w, g]):
                other["one side could not finish the check, the other passed the answer"] += 1
            elif w[0] != g[0] and (why := known(case, w, g)):
                other[why] += 1
            elif w[0] != g[0]:
                differs("passed by one side", text, w, g)
            elif w[0] == "bad" and "could not validate" in w[1] + g[1] and w[1][:30] != g[1][:30]:
                other["one side could not finish the check, the other named a place"] += 1
            elif words(dumps(w[:2])) != words(dumps(g)):
                differs("the sentence", text, w, g)
            elif len(w) == 3:
                path = lambda m: re.search(r"Schema at (/.*?): ", m, re.S)[1]                    # noqa: E731
                if path(g[1]) != path(w[1]):
                    there = path(g[1]) in w[2]
                    other["another of the places where the answer is wrong" if there or "False schema" not in g[1] else "a value no schema allows, by its own place, not its parent's"] += 1
                    if not there and "False schema" not in g[1] and "cannot be told" not in w[2] and not known(case, w, g):
                        differs("a place Python does not name", text, w, g)
                texts.setdefault(re.sub(r"\d+|'.*?'|\".*?\"", "_", g[1].split(": ", 1)[1])[:30], (w[1], g[1]))
    print(f"structured: {len(cases)} schemas and {sum(len(w.get('answers') or []) for w in wants)} answers, {dict(bad) or 'none'} differ; "
          f"\n   apart from: " + "; ".join(f"{k} {v}" for k, v in other.items()))
    for w, g in list(texts.values())[:12]:
        print(f"    python {w[:170]}\n    rust   {g[:170]}")
    return sum(bad.values())


def main():
    global LOOSE
    n, seed = int(sys.argv[1]) if len(sys.argv) > 1 else 20_000, int(sys.argv[2]) if len(sys.argv) > 2 else 0
    only, bad = sys.argv[3] if len(sys.argv) > 3 else None, 0
    for name, make in (("streams", stream_case), ("responses", response_case), ("structured", structured_case)):
        if only not in (None, name):
            continue
        SEEN.clear()
        r = random.Random(seed)
        made = [make(r) for _ in range(n)]
        if name == "structured":
            made += [structured_case(r, t) for t in tables()]
        cases, wants = zip(*made)
        bad += compare_structured(cases, wants) if name == "structured" else compare(name, cases, wants)
        print("   reached: " + ", ".join(f"{k} {v}" for k, v in sorted(SEEN.items(), key=lambda x: -x[1])))
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main())
