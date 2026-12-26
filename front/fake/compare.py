"""Runs a server on the fake engine through every scripted reply in every API and records its answers and what it asked
the engine, so two servers can be compared.

  compare.py run OUT_DIR --pack data/tokenizer-nano [--batch N] [--only WORD] [--set '{"answer_room": false}'] -- SERVER ARGS...
  compare.py diff DIR_A DIR_B              # exit 1 when an answer or an engine request differs

SERVER ARGS is the command that starts the server; --engine sfnx --config FILE --port PORT are added to it."""
import base64
import json
import os
import signal
import socket
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE), str(HERE.parent)]
from replay import ANTHROPIC_TOOL, OPENAI_TOOL, RESPONSES_TOOL, call, cases, parsed  # noqa: E402
from replies import replies  # noqa: E402

SCHEMA = {"type": "object", "properties": {"a": {"type": "integer"}}, "required": ["a"]}
CHAT, MESSAGES, RESPONSES = "/v1/chat/completions", "/v1/messages", "/v1/responses"


def option(name, default=None):
    return sys.argv[sys.argv.index(name) + 1] if name in sys.argv else default


def scripted(mistral):
    """name -> (path, body): each reply through the APIs, streamed and whole, with what can cut or steer it."""
    out = {}
    for name in replies(mistral):
        if name == "hang":
            continue
        ask = [{"role": "user", "content": f"@@{name}@@ please"}]
        chat = {"messages": ask, "stream_options": {"include_usage": True}}
        forms = {
            "chat": (CHAT, chat),
            "chat tools": (CHAT, {**chat, "tools": [OPENAI_TOOL]}),
            "chat stop": (CHAT, {**chat, "stop": ["seven", "7", "```"]}),
            "chat short": (CHAT, {**chat, "tools": [OPENAI_TOOL], "max_tokens": 12}),
            "chat 40": (CHAT, {**chat, "tools": [OPENAI_TOOL], "max_tokens": 40}),
            "chat budget": (CHAT, {**chat, "tools": [OPENAI_TOOL], "reasoning_budget_tokens": 25, "max_tokens": 1500}),
            "chat no thinking": (CHAT, {**chat, "tools": [OPENAI_TOOL], "chat_template_kwargs": {"enable_thinking": False}}),
            "chat required": (CHAT, {**chat, "tools": [OPENAI_TOOL], "tool_choice": "required"}),
            "chat named": (CHAT, {**chat, "tools": [OPENAI_TOOL], "tool_choice": {"type": "function", "function": {"name": "run_command"}}}),
            "anthropic": (MESSAGES, {"messages": ask, "tools": [ANTHROPIC_TOOL], "max_tokens": 5000}),
            "anthropic stop": (MESSAGES, {"messages": ask, "max_tokens": 5000, "stop_sequences": ["seven", "7"]}),
            "anthropic thinking": (MESSAGES, {"messages": ask, "tools": [ANTHROPIC_TOOL], "max_tokens": 5000, "thinking": {"type": "enabled", "budget_tokens": 1024}}),
            "anthropic any": (MESSAGES, {"messages": ask, "tools": [ANTHROPIC_TOOL], "max_tokens": 5000, "tool_choice": {"type": "any"}}),
            "responses": (RESPONSES, {"input": f"@@{name}@@ please", "tools": [RESPONSES_TOOL]}),
            "responses short": (RESPONSES, {"input": f"@@{name}@@ please", "tools": [RESPONSES_TOOL], "max_output_tokens": 16}),
        }
        if "json" in name or name in ("plain", "call", "error"):
            strict = {"type": "json_schema", "json_schema": {"name": "x", "schema": SCHEMA, "strict": True}}
            forms |= {"chat json": (CHAT, {**chat, "response_format": {"type": "json_object"}}),
                      "chat schema": (CHAT, {**chat, "response_format": strict}),
                      "responses schema": (RESPONSES, {"input": f"@@{name}@@", "text": {"format": {"type": "json_schema", "name": "x", "schema": SCHEMA}}})}
        for form, (path, body) in forms.items():
            for stream in (False, True):
                b = {**body, "stream": stream}
                if not stream:
                    b.pop("stream_options", None)
                out[f"{name} / {form}{' (stream)' if stream else ''}"] = (path, b)
    return out


def pictures():
    """Requests with pictures: read, unreadable, sent twice, returned by a tool, spelled as text."""
    def url(word):
        return "data:image/png;base64," + base64.b64encode(b"\x89PNG\r\n\x1a\n" + word.encode()).decode()

    def part(word):
        return {"type": "image_url", "image_url": {"url": url(word)}}

    def text(t):
        return {"type": "text", "text": t}

    def chat(*parts, **extra):
        return CHAT, {"messages": [{"role": "user", "content": list(parts)}], **extra}

    def tool_turn(word):
        return [{"role": "user", "content": "Look."},
                {"role": "assistant", "content": None, "tool_calls": [{"id": "c1", "type": "function", "function": {"name": "run_command", "arguments": "{}"}}]},
                {"role": "tool", "tool_call_id": "c1", "content": [text("shot"), part(word)]}]

    def block(word):
        return {"type": "image", "source": {"type": "base64", "media_type": "image/png", "data": url(word).split(",")[1]}}
    out = {
        "one": chat(text("What is it?"), part("cat")),
        "two": chat(part("cat"), text("and"), part("dog"), text("differ how?")),
        "twice": chat(part("cat"), part("cat")),
        "marker as text": chat(text("[IMG] <|image_pad|> <|vision_start|> [IMG_END]"), part("cat"), text("[IMG]")),
        "bad": chat(text("What?"), part("BADPIC")),
        "not base64": chat({"type": "image_url", "image_url": {"url": "data:image/png;base64,@@@"}}),
        "no file": chat({"type": "image_url", "image_url": {"url": "/nowhere/x.png"}}),
        "not a picture": chat({"type": "image_url", "image_url": {"url": "data:text/plain;base64,aGVsbG8="}}),
        "tool": (CHAT, {"messages": tool_turn("shot"), "tools": [OPENAI_TOOL]}),
        "tool bad": (CHAT, {"messages": tool_turn("BADPIC"), "tools": [OPENAI_TOOL]}),
        "anthropic": (MESSAGES, {"messages": [{"role": "user", "content": [block("cat"), text("What?")]}], "max_tokens": 500}),
        "anthropic tool": (MESSAGES, {"max_tokens": 500, "tools": [ANTHROPIC_TOOL], "messages": [
            {"role": "user", "content": "Look."}, {"role": "assistant", "content": [{"type": "tool_use", "id": "t1", "name": "run_command", "input": {}}]},
            {"role": "user", "content": [{"type": "tool_result", "tool_use_id": "t1", "content": [text("shot"), block("dog"), block("BADPIC")]}]}]}),
        "responses": (RESPONSES, {"input": [{"role": "user", "content": [{"type": "input_text", "text": "What?"}, {"type": "input_image", "image_url": url("cat")}]}]}),
        "encoder dies": chat(part("DIEPIC")),
        "after it": chat(part("bird")),
        "budget": chat(part("cat"), text("@@budget@@"), reasoning_budget_tokens=25, max_tokens=1500),
    }
    return {f"picture / {k}{' (stream)' if stream else ''}": (p, {**b, "stream": stream}) for stream in (False, True) for k, (p, b) in out.items()}


def free_port():
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


class Running:
    """A server on the fake engine, in its own directory; `up`: waits until it answers."""

    def __init__(self, command, out, pack, batch=0, more=None, env=None, server_env=None, up=True):
        self.out, self.port = Path(out).resolve(), free_port()
        self.out.mkdir(parents=True, exist_ok=True)
        self.log = self.out / "engine.jsonl"
        self.log.unlink(missing_ok=True)
        (self.out / "broken").unlink(missing_ok=True)
        args = ["--tokenizer", str(Path(pack).resolve()), "--max-context", "65536"] + (["--batch", str(batch)] if batch else []) + (["--vision"] if (more or {}).get("vision") else [])
        config = {"exe": str(HERE / "engine.py"), "args": args, "cwd": str(self.out), "env": {"FAKE_LOG": str(self.log), **(env or {})},
                  "tokenizer": str(Path(pack).resolve()), "model_name": "fake", "log": str(self.out / "engine.log"), "port": self.port, **(more or {})}
        (self.out / "config.json").write_text(json.dumps(config, indent=1))
        self.journal = open(self.out / "server.log", "w")
        self.proc = subprocess.Popen([*command, "--engine", "sfnx", "--config", str(self.out / "config.json"), "--port", str(self.port)],
                                     stdout=self.journal, stderr=subprocess.STDOUT, start_new_session=True, env={**os.environ, **(server_env or {})})
        self.url = f"http://127.0.0.1:{self.port}"
        if not up:
            return
        end = time.monotonic() + 60
        while True:
            try:
                call(self.url, "GET", "/health")
                return
            except OSError:
                if self.proc.poll() is not None or time.monotonic() > end:
                    self.stop()
                    raise RuntimeError(f"the server did not start: {self.out / 'server.log'}\n" + (self.out / "server.log").read_text()[-2000:])
                time.sleep(0.05)

    def asked(self, all=False):
        """The engine's request lines; `all`: its STOP, BSTOP and BYIELD lines too."""
        lines = [json.loads(x) for x in self.log.read_text().splitlines()] if self.log.exists() else []
        return lines if all else [x for x in lines if "cmd" in x]

    def stop(self):
        if self.proc.poll() is None:
            self.proc.send_signal(signal.SIGTERM)
        try:
            return self.proc.wait(20)
        except subprocess.TimeoutExpired:
            os.killpg(self.proc.pid, signal.SIGKILL)
            return "killed"


def part(command, out, pack, batch, more, todo):
    """One server's share of the cases, one after another, so that its engine log lines up with them."""
    s, got = Running(command, out, pack, batch, more), {}
    try:
        for name, (path, body) in todo:
            had = len(s.asked())
            status, kind, raw, _, _ = call(s.url, "POST", path, {"temperature": 0, "seed": 1, **body})
            got[name] = {"status": status, "type": kind, "body": parsed(kind, raw), "engine": s.asked()[had:]}
        for p in ("/v1/models", "/health", "/props", "/slots", "/nothing", "/v1/responses/resp_1"):
            status, kind, raw, _, _ = call(s.url, "GET", p)
            got["GET " + p] = {"status": status, "type": kind, "body": parsed(kind, raw)}
    finally:
        code = s.stop()
    got["exit"] = code
    return got


def run():
    command, out = sys.argv[sys.argv.index("--") + 1:], Path(sys.argv[2])
    pack, batch, more = option("--pack"), int(option("--batch", 0)), json.loads(option("--set", "{}"))
    todo = {**{f"replay / {k}": v for k, v in cases().items()}, **scripted("nano" in pack)}
    seen = pictures()
    todo = [(k, v) for k, v in todo.items() if option("--only", "") in k]
    n = 8
    with ThreadPoolExecutor(n + 1) as pool:
        some = [pool.submit(part, command, out / f"part{i}", pack, batch, more, todo[i::n]) for i in range(n)]
        # in their order, on one server: whether a picture was sent before matters
        reader = {k: str(HERE / "vision.py") for k in ("exe", "cpu_exe")} | {k: str(Path(pack).resolve() / "vocab.json") for k in ("mmproj", "model")}
        looks = pool.submit(part, command, out / "pictures", pack, batch, {"vision": reader, **more}, list(seen.items()))
        parts = [f.result() for f in some] + [{(k if k.startswith("picture") else f"pictures: {k}"): v for k, v in looks.result().items()}]
    got = {}
    for p in parts:
        got |= p
    (out / "answers.json").write_text(json.dumps(got, indent=1, ensure_ascii=False))
    codes = [v["status"] for k, v in got.items() if isinstance(v, dict) and "GET " not in k]
    print(f"{len(codes)} requests: " + ", ".join(f"{codes.count(c)} x {c}" for c in sorted(set(codes))) + f"; exit {got['exit']}")


def first_difference(a, b, at=""):
    if isinstance(a, dict) and isinstance(b, dict) and list(a) == list(b):
        return next((d for k in a if (d := first_difference(a[k], b[k], f"{at}.{k}"))), None)
    if isinstance(a, list) and isinstance(b, list):
        for i, (x, y) in enumerate(zip(a, b)):
            if d := first_difference(x, y, f"{at}[{i}]"):
                return d
        return None if len(a) == len(b) else f"{at}: {len(a)} against {len(b)} items; next A {json.dumps(a[len(b):][:1])[:300]} B {json.dumps(b[len(a):][:1])[:300]}"
    same = a == b and type(a) is type(b) and not (isinstance(a, dict) and list(a) != list(b))
    return None if same else f"{at}\n    A {json.dumps(a, ensure_ascii=False)[:400]}\n    B {json.dumps(b, ensure_ascii=False)[:400]}"


def diff():
    a, b = (json.loads((Path(d) / "answers.json").read_text()) for d in sys.argv[2:4])
    bad = 0
    for name in sorted(set(a) | set(b)):
        if d := first_difference(a.get(name), b.get(name)):
            bad += 1
            if bad <= int(option("--show", 20)):
                print(f"DIFFERS {name} {d}")
    print(f"{bad} of {len(a)} differ")
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(run() if sys.argv[1] == "run" else diff())
