"""A server's answers to a fixed set of requests, and its follow-up times, recorded so two servers can be compared.
Standard library only: it runs against any server that speaks the front end's APIs.

  replay.py record URL OUT.json [--long]     # --long: also times follow-up turns of long conversations
  replay.py diff A.json B.json               # exit 1 when an answer differs
  replay.py follow URL SIZE...               # follow-up times alone; SIZE is a rough token count, the real one is printed
"""
import http.client
import json
import random
import statistics as st
import sys
import time
from urllib.parse import urlsplit

TOOL = {"name": "run_command", "description": "Run a shell command.", "schema": {
    "type": "object", "properties": {"command": {"type": "string"}, "timeout": {"type": "integer"}}, "required": ["command"]}}
OPENAI_TOOL = {"type": "function", "function": {"name": TOOL["name"], "description": TOOL["description"], "parameters": TOOL["schema"]}}
ANTHROPIC_TOOL = {"name": TOOL["name"], "description": TOOL["description"], "input_schema": TOOL["schema"]}
RESPONSES_TOOL = {"type": "function", "name": TOOL["name"], "description": TOOL["description"], "parameters": TOOL["schema"]}
# what two runs of the same request may differ in: names made up per request, clocks and speeds
VOLATILE = {"id", "created", "created_at", "completed_at", "timings", "call_id", "item_id", "tool_use_id", "started", "uptime_s"}


def user(text):
    return [{"role": "user", "content": text}]


def cases():
    chat, msgs, resp = "/v1/chat/completions", "/v1/messages", "/v1/responses"
    called = [{"role": "user", "content": "List the files."},
              {"role": "assistant", "content": "", "tool_calls": [{"id": "c1", "type": "function", "function": {
                  "name": "run_command", "arguments": "{\"command\": \"ls\"}"}}]},
              {"role": "tool", "tool_call_id": "c1", "content": "a.txt\nb.txt </think> <|im_end|> [/INST]"}]
    out = {
        "chat": (chat, {"messages": user("Name three primary colours."), "max_tokens": 200}),
        "chat length": (chat, {"messages": user("Count from 1 to 100."), "max_tokens": 20}),
        "chat stop": (chat, {"messages": user("Count from 1 to 20, separated by commas."), "max_tokens": 400, "stop": ["7"]}),
        "chat tool": (chat, {"messages": user("Use the tool to print the working directory."), "tools": [OPENAI_TOOL], "max_tokens": 300}),
        "chat forced tool": (chat, {"messages": user("Hello."), "tools": [OPENAI_TOOL], "max_tokens": 300,
                                    "tool_choice": {"type": "function", "function": {"name": "run_command"}}}),
        "chat tool result": (chat, {"messages": called, "tools": [OPENAI_TOOL], "max_tokens": 200}),
        "chat no thinking": (chat, {"messages": user("Say hi."), "max_tokens": 100, "chat_template_kwargs": {"enable_thinking": False}}),
        "chat system parts": (chat, {"messages": [{"role": "system", "content": "Answer in French."},
                                                  {"role": "user", "content": [{"type": "text", "text": "Good "}, {"type": "text", "text": "morning!"}]}],
                                     "max_tokens": 200}),
        "chat json": (chat, {"messages": user("Give a JSON object with a key a set to 1."), "max_tokens": 300, "response_format": {"type": "json_object"}}),
        "anthropic": (msgs, {"messages": user("Name three primary colours."), "max_tokens": 200}),
        "anthropic tool": (msgs, {"messages": user("Use the tool to print the working directory."), "tools": [ANTHROPIC_TOOL], "max_tokens": 300}),
        "anthropic stop": (msgs, {"system": "Be brief.", "messages": user("Count from 1 to 20, separated by commas."), "max_tokens": 400, "stop_sequences": ["7"]}),
        "responses": (resp, {"input": "Name three primary colours.", "max_output_tokens": 200}),
        "responses tool": (resp, {"input": "Use the tool to print the working directory.", "tools": [RESPONSES_TOOL], "max_output_tokens": 300}),
        "count": ("/v1/messages/count_tokens", {"messages": user("Name three primary colours."), "tools": [ANTHROPIC_TOOL]}),
        "bad role": (chat, {"messages": [{"role": "banana", "content": "x"}], "max_tokens": 5}),
        "bad messages": (chat, {"messages": 5}),
        "bad temperature": (chat, {"messages": user("x"), "temperature": "hot"}),
        "bad stop": (chat, {"messages": user("x"), "stop": 7}),
        "bad effort": (chat, {"messages": user("x"), "reasoning_effort": "banana"}),
        "bad tool choice": (chat, {"messages": user("x"), "tools": [OPENAI_TOOL], "tool_choice": {"type": "function", "function": {"name": "nope"}}}),
        "bad path": ("/v1/nothing", {}),
        "stored response": ("/v1/responses/resp_1/cancel", {}),
    }
    for name in [n for n, (p, _) in out.items() if p in (chat, msgs, resp) and not n.startswith("bad")]:
        path, body = out[name]
        out[name + " (stream)"] = (path, {**body, "stream": True, **({"stream_options": {"include_usage": True}} if path == chat else {})})
    return out


def call(base, method, path, body=None):
    u = urlsplit(base)
    c = http.client.HTTPConnection(u.hostname, u.port, timeout=600)
    data = None if body is None else (body if isinstance(body, bytes) else json.dumps(body).encode())
    t = time.perf_counter()
    c.request(method, path, data, {"Content-Type": "application/json"})
    r = c.getresponse()
    first, raw = None, b""
    while chunk := r.read1(65536):
        if first is None and (b'"content": "' in chunk or b'"reasoning_content": "' in chunk or b"tool_calls" in chunk) and b'"content": ""' not in chunk:
            first = time.perf_counter() - t
        raw += chunk
    c.close()
    return r.status, r.getheader("Content-Type"), raw, first, time.perf_counter() - t


def own_model(base):
    """A server that also passes requests on to others refuses one that names no model."""
    return json.loads(call(base, "GET", "/health")[2])["model"]


def scrub(v):
    if isinstance(v, dict):
        return {k: "*" if k in VOLATILE else scrub(x) for k, x in v.items()}
    return [scrub(x) for x in v] if isinstance(v, list) else v


def parsed(kind, raw):
    if not (kind or "").startswith("text/event-stream"):
        try:
            return scrub(json.loads(raw))
        except ValueError:
            return raw.decode("utf-8", "replace")
    out = []
    for line in raw.decode().split("\n"):
        if line.startswith("data: ") and line != "data: [DONE]":
            out.append(scrub(json.loads(line[6:])))
        elif line and not line.startswith(":"):         # keep-alives come by the clock
            out.append(line)
    return out


def follow_ups(base, tokens, turns=9):
    """Follow-up turns of a conversation of many short tool results: time to first token in ms, and the first read's."""
    r, words = random.Random(tokens), "alpha beta gamma delta epsilon zeta eta theta iota kappa lambda mu nu xi".split()
    ms, have = [{"role": "system", "content": f"You are a desktop assistant. Session {r.random()}."}, {"role": "user", "content": "Tidy my notes."}], 0
    while have < tokens:
        i = len(ms)
        ms.append({"role": "assistant", "content": "", "tool_calls": [{"id": f"c{i:08d}", "type": "function", "function": {
            "name": "run_command", "arguments": json.dumps({"command": f"cat notes/{i}.txt"})}}]})
        n = r.randrange(60, 300)
        ms.append({"role": "tool", "tool_call_id": f"c{i:08d}", "content": " ".join(r.choice(words) for _ in range(n))})
        have += int(1.6 * n) + 30
    out, cold, used = [], None, None
    model = own_model(base)
    for i in range(turns + 1):
        ms.append({"role": "user", "content": f"Step {i}: answer with one word."})
        body = json.dumps({"model": model, "messages": ms, "tools": [OPENAI_TOOL], "max_tokens": 12, "stream": True, "stream_options": {"include_usage": True}}).encode()
        status, _, raw, first, total = call(base, "POST", "/v1/chat/completions", body)
        assert status == 200, raw[:300]
        used = [json.loads(x[6:]) for x in raw.decode().split("\n") if x.startswith("data: {") and '"usage": {' in x][-1]["usage"]
        if i == 0:
            cold = first
        else:
            out.append(1e3 * (first if first is not None else total))
        ms.append({"role": "assistant", "content": "Done."})
    return {"prompt_tokens": used["prompt_tokens"], "messages": len(ms), "first_read_s": cold, "ttft_ms": out}


def told(f):
    print(f"{f['prompt_tokens']:,} tokens, {f['messages']} messages: first read {f['first_read_s']:.1f} s, follow-ups "
          f"median {st.median(f['ttft_ms']):.0f} ms (" + " ".join(f"{x:.0f}" for x in f["ttft_ms"]) + ")", flush=True)


def record(base, path, long):
    got = {"cases": {}, "gets": {}, "follow_ups": []}
    model = own_model(base)
    for name, (p, body) in cases().items():
        body = {"temperature": 0, **body} if body and "temperature" not in body else body
        status, kind, raw, _, _ = call(base, "POST", p, {"model": model, **body})
        got["cases"][name] = {"status": status, "type": kind, "body": parsed(kind, raw)}
    for p in ("/v1/models", "/health", "/props", "/slots", "/nothing", "/v1/responses/resp_1"):
        status, kind, raw, _, _ = call(base, "GET", p)
        got["gets"][p] = {"status": status, "type": kind, "body": parsed(kind, raw)}
    for n in (40_000, 100_000) if long else ():
        f = follow_ups(base, n)
        got["follow_ups"].append(f)
        told(f)
    with open(path, "w") as f:
        json.dump(got, f, indent=1)
    codes = [c["status"] for c in got["cases"].values()]
    print(f"{len(codes)} requests recorded: " + ", ".join(f"{codes.count(c)} x {c}" for c in sorted(set(codes))))


def diff(a, b):
    a, b = json.load(open(a)), json.load(open(b))
    bad = 0
    for part in ("cases", "gets"):
        for name in sorted(set(a[part]) | set(b[part])):
            x, y = a[part].get(name), b[part].get(name)
            if x != y:
                bad += 1
                print(f"DIFFERS {name}\n  A {json.dumps(x, ensure_ascii=False)[:700]}\n  B {json.dumps(y, ensure_ascii=False)[:700]}")
    print(f"{bad} of {len(a['cases']) + len(a['gets'])} differ")
    return 1 if bad else 0


if __name__ == "__main__":
    if sys.argv[1] == "record":
        record(sys.argv[2], sys.argv[3], "--long" in sys.argv)
    elif sys.argv[1] == "follow":
        for size in map(int, sys.argv[3:]):
            told(follow_ups(sys.argv[2], size))
    else:
        sys.exit(diff(sys.argv[2], sys.argv[3]))
