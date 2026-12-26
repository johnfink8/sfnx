"""The Rust front end's text parts against the Python ones on random input: both reply parsers (every event and the state
after every piece), requests turned into messages, tools and kwargs (or the error), tool_choice, the detokenizer, stop
strings, and the template profiles.

  cargo build --release --example text
  python rust/check_text.py [cases] [seed] [part ...]     # parts: qwen mistral long convert stop detok fixed
"""
import contextlib
import copy
import io
import json
import multiprocessing
import os
import random
import re
import subprocess
import sys
import types
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path[:0] = [str(ROOT), str(ROOT / "front"), str(ROOT / "front/vendor")]
if sys.platform != "linux":            # front/lifeline.py needs Linux's prctl; nothing here starts an engine
    sys.modules["front.lifeline"] = types.ModuleType("front.lifeline")
    sys.modules["front.lifeline"].popen = None

from front import frontend, server  # noqa: E402
from front.engine_limits import ENGINE_IDS  # noqa: E402

BIN = os.environ.get("TEXT_BIN", str(ROOT / "rust/target/release/examples/text"))
PACKS = ("tokenizer", "tokenizer-35b", "tokenizer-nano")
WORKERS = 4


def dumps(v):
    return json.dumps(v, ensure_ascii=False)


# ---------------------------------------------------------------------------------------------- replies
ODD = ["é", "日本語", "😀", "e\u0301", "\u00a0", "\u2028", "\x1c", "\x7f", "\ufeff", "\r\n", "\t", "\U000F0E01", "ß", "\x00", "\\", '"', "'"]
WORDS = ["Let me look", "the file", " ", "  ", "a", "x = 1", ".", ", then", "done", ">", "<", "<<", "=", "[", "]", "{", "}", "function"]
TICKS = ["`", "``", "```", "```xml\n", "~~~", "~~~\n", "\n```\n", "`a`", "  ```", "````"]
LINES = ["\n", "\n\n", "\n\n\n", " \n", "\n  "]
NAMES = ["f", "write", "read_file", "functions.exec", "ns.web_search", "function", "shell"]
PARAMS = ["a", "path", "content", "opts", "n", "é", 'q"x', "none"]
SCHEMAS = [{"type": "string"}, {"type": "integer"}, {"type": "object"}, {"type": ["string", "null"]}, {}, None, {"type": "string"}]


def tools_of(r):
    if r.random() < .15:
        return r.choice([None, []])
    out = []
    for name in r.sample(NAMES, r.randint(1, 4)):
        t = {"name": name}
        k = r.random()
        if k < .8:
            t["parameters"] = {"type": "object", "properties": {p: r.choice(SCHEMAS) for p in r.sample(PARAMS, r.randint(0, 6))}}
        elif k < .9:
            t["parameters"] = r.choice([None, {}, {"properties": None}])
        out.append(t)
    if r.random() < .05:
        out.append(copy.deepcopy(out[0]))
    return out


def value(r):
    v = r.choice([None, True, 3, -1.5, 1e100, 10**20, "s", [1, "é"], {"k": [{}, "</parameter>"]}, float("nan"), [], "a\"b\\", "😀"])
    return r.choice([json.dumps, dumps])(v)


def soup(r, tags, n=3):
    return "".join(r.choice(r.choice([WORDS, WORDS, ODD, TICKS, LINES, LINES, tags])) for _ in range(r.randint(0, n)))


Q_TAGS = ["<tool_call>", "</tool_call>", "<function=", "</function>", "<parameter=", "</parameter>", "<think>", "</think>",
          "</think>\n\n", "`</think>`", '"</think>"', "`<tool_call>`", "<tool_call> block", "<tool_call>\n<function=f>\n", "<tool_",
          "</thi", "</param", "<parameter=a>", "<parameter=", "</parameter>\n</function>"]


def q_value(r):
    k = r.random()
    v = value(r) if k < .4 else soup(r, Q_TAGS, 5) if k < .9 else soup(r, ODD, 8)
    return r.choice(["\n%s\n", "\n%s\n", "%s", "\n%s", "%s\n", "\n\n%s\n\n"]) % v


def q_call(r, tools):
    names = [t["name"] for t in tools or []] + ["f", "other"]
    name = r.choice(names)
    if "." in name and r.random() < .3:
        name = name.replace(".", "__", 1)
    opener = r.choice(["<function=%s>"] * 12 + ["<function= %s >", "<=%s>", "<function:%s>", "<function =%s>", "<%s>", "<= %s >", "<function\u00a0=%s>",
                                               "< %s", "<function %s>", "<function\n=%s>", "<function=%s", "<%s =", "<function=%s\n>"]) % name
    gap = lambda: r.choice(["\n"] * 6 + ["", "\n\n", " ", "\r\n", "\u00a0"])           # noqa: E731
    parts = [opener, gap()]
    for p in r.choices(PARAMS, k=r.choice([0, 1, 1, 2, 3])):
        parts += [f"<parameter={p}>", q_value(r), "</parameter>", gap()]
    if r.random() < .06:
        parts.insert(r.randrange(1, len(parts) + 1), r.choice(Q_TAGS + WORDS))
    if r.random() < .04:                    # a body no parser reads: a parameter without its ">"
        parts = [opener, r.choice(["junk", "\njunk "]), "<parameter=" + r.choice(["", "x"])]
        return "<tool_call>" + "".join(parts) + "</tool_call>"
    if r.random() < .93:
        parts.append("</function>")
    return "<tool_call>" + gap() + "".join(parts) + gap() + r.choice(["</tool_call>"] * 15 + ["", "</tool_", "junk</tool_call>"])


def q_reply(r, tools, thinking):
    out = []
    if thinking and tools and r.random() < .25:     # calls at the end of the thinking, which are acts
        out.append(r.choice(["", "I will.\n", "`a` b\n\n", "```\nx\n```\n"]) + "\n".join(q_call(r, tools) for _ in range(r.randint(1, 3))))
        out.append(r.choice(["", "\n", "\n</think>\n\n", "</think>", "\nbut"]))
    elif thinking:
        for _ in range(r.randint(0, 3)):
            k = r.random()
            if k < .5:
                out.append(soup(r, Q_TAGS, 4) + r.choice(["\n", "\n", "", " "]))
            else:
                out.append(r.choice(["", "I will.\n", "Now\n\n", "Plan: "]) + q_call(r, tools) + r.choice(["", "\n", "\n\n", " ", "\nbut"]))
        out.append(r.choice(["</think>", "</think>\n\n", "\n</think>\n\n", "", '"</think>\n', '"</think>', "'</think>x", "</thi"]))
    for _ in range(r.randint(0, 4)):
        out.append(q_call(r, tools) if r.random() < .5 else soup(r, Q_TAGS, 5))
    return "".join(out)


M_TAGS = ["[THINK]", "[/THINK]", "[TOOL_CALLS]", "[ARGS]", "[CALL_ID]", "[TOOL_CALLS]f", "[ARGS]{", "[TOOL", "[/THI", "[THI", "{}", '{"a": 1}',
          "`[TOOL_CALLS]`", "[TOOL_CALLS]f[ARGS]"]


def m_call(r, tools):
    names = [t["name"] for t in tools or []] + ["f", "other", " f ", "", "x" * 300]
    name = r.choice(names)
    if "." in name and r.random() < .3:
        name = name.replace(".", "__", 1)
    obj = {r.choice(PARAMS): r.choice([1, None, "x", "}]{[", 'a"b', "\\", "😀[TOOL_CALLS]", [1, {"b": "}"}], {"c": {}}, "\n", 1.5]) for _ in range(r.randint(0, 3))}
    args = r.choice([json.dumps, dumps])(obj)
    if r.random() < .15:
        args = r.choice(["[1, 2]", "5", args[:-1], args + "}", "{'a': 1}", "{a}", '{"a": 1,}', "{]", " " + args, "\n" + args, "\u00a0" + args, "", args[:len(args) // 2]])
    cid = r.choice([""] * 6 + ["[CALL_ID]abc123def"])
    return "[TOOL_CALLS]" + name + cid + r.choice(["[ARGS]"] * 15 + ["", " ", "\n", "[ARGS] "]) + args


def m_reply(r, tools, thinking):
    out = []
    if r.random() < .7:
        out.append(r.choice(["[THINK]"] * 8 + ["\n[THINK]", "[THIN", "[THINK"]) + soup(r, M_TAGS, 5)
                   + r.choice(["[/THINK]"] * 6 + ["", "[/THINK]\n\n", "\n[/THINK]\n"]))
    for _ in range(r.randint(0, 4)):
        out.append(m_call(r, tools) if r.random() < .55 else soup(r, M_TAGS, 4))
    return "".join(out)


def cut(r, text):
    """The text in pieces: by one, by a few, by many characters, all at once, or empty ones among them."""
    most = r.choice([1, 2, 4, 9, 40, len(text) or 1])
    out, i = [], 0
    while i < len(text):
        k = r.randint(1, most)
        out.append(text[i:i + k])
        i += k
        if r.random() < .02:
            out.append("")
    return out


def spoil(r, text):
    """Now and then characters lost, doubled or put in."""
    if r.random() < .25 and text:
        for _ in range(r.randint(1, 3)):
            i = r.randrange(len(text) + 1)
            text = text[:i] + r.choice(["", "", "<", "\n", "`", "é", ">", "[", '"', text[i:i + 5]]) + text[i + r.randint(0, 2):]
    return text


def parser_case(r, form):
    tools, thinking = tools_of(r), r.random() < .6
    text = spoil(r, (q_reply if form == "qwen" else m_reply)(r, tools, thinking))
    return {"do": "parser", "format": form, "thinking": thinking, "tools": tools, "quoted": r.random() < .7,
            "declared_only": r.random() < .6, "pieces": cut(r, text),
            "reason": r.choice([None, "stop", "stop", "length", "cancel", "error"])}


def long_case(r):
    """A call in the thinking around the most that is held of one, and long held stretches."""
    q = parser_case(r, r.choice(["qwen", "mistral"]))
    if r.random() < .6:
        n = 32768 + r.choice([-40, -30, -12, -3, -2, -1, 0, 1, 2, 60])
        q.update(format="qwen", thinking=True, tools=[{"name": "f"}])
        text = "a\n<tool_call>" + r.choice(["", "\n<function=f><parameter=a>", " prose "]) + r.choice(["x", "é", "日 "]) * n
        text = text[:n + 13] + r.choice(["", "</parameter></function></tool_call>", "</think>\n\nok", " more"])
    else:
        text = r.choice(["<tool_call>", "<tool_call>\n<function=f", "<tool_call><=", "\n", "[TOOL_CALLS]f[ARGS]", '[TOOL_CALLS]f[ARGS]{"a": "'])
        text = "ok" + text + r.choice(["\n", " ", "x", "</parameter> ", "é"]) * 3000 + r.choice([">", "=", "</tool_call>", '"}', "end"])
        q["thinking"] = False
    size, q["pieces"] = r.choice([700, 5000]), []       # big pieces, then the end by one or a few
    while len(text) > size + 90:
        k = r.randint(size // 2, size)
        q["pieces"].append(text[:k])
        text = text[k:]
    q["pieces"] += cut(r, text)
    return q


def half_pair(text):
    """The text has a \\u escape of half a surrogate pair."""
    return re.search(r"\\u[dD][89a-fA-F]", re.sub(r"\\u[dD][89abAB]..\\u[dD][c-fC-F]..", "", text))


def python_parser(q, seen):
    cls = frontend.OutputParser if q["format"] == "qwen" else frontend.MistralOutputParser
    p = cls(thinking=q["thinking"], tools=q["tools"], stream_tools=True, declared_only=q["declared_only"], quoted_think_end=q["quoted"])
    ids = {}

    def row(evs):
        out = []
        for e in evs:
            if e.call is None:
                out.append([e.kind, e.text])
                continue
            i = ids.setdefault(e.call.id, len(ids))
            seen[e.kind] += 1
            out.append([e.kind, i, e.text if e.kind == "tool_args" else e.call.name] + ([e.call.arguments] if e.kind == "tool_call" else []))
        return [out, [p.state in ("reasoning", "rcall"), p.state == "reasoning", p.state == "content", bool(p.pending), p._in_code(), p.buf,
                      p.rescued, p.refused, p.unread]]

    # Python's json reads half a surrogate pair, crate::json refuses it: such a call is text in Rust
    if half_pair("".join(q["pieces"])):
        seen["cases left out: half a surrogate pair"] += 1
        q["pieces"] = []
    rows, before = [], Counter(seen)
    try:
        for piece in q["pieces"]:
            rows.append(row(p.feed(piece)))
        rows.append(row(p.finish(q["reason"])))
    except ValueError:                      # a call that does not read ends the Python request: no more to compare
        seen["cases a ValueError ended"] += 1
        return rows
    seen["cases with a call"] += seen["tool_call"] > before["tool_call"]
    seen["cases with a rescued call"] += p.rescued > 0
    seen["cases with a refused call"] += p.refused > 0
    seen["cases with an unread call"] += p.unread > 0
    return rows


def same_parser(want, got, q):
    if len(want) == len(q["pieces"]) + 1:
        return dumps(want) == got
    rows = json.loads(got)                  # the row where Python raised: Rust counts the call as unread
    return dumps(rows[:len(want)]) == dumps(want) and rows[len(want)][1][8] > (want[-1][1][8] if want else 0)


# ---------------------------------------------------------------------------------------------- requests
SCALARS = [None, True, False, 0, 1, 5, -3, 1.5, "", " ", "x", "é'", 'a"b\'c\n\x7f', "{}", "[]", [], {}, [1], ["x"], {"a": 1}, float("nan"), 1e999]
EFFORTS = [None, "", "none", "off", "low", "LOW", " medium ", "high", "xhigh", "max", "maximum", "minimal", "disabled", "huge", False, True, 0, 1.5, ["low"], {"a": "b'"}]


class Maker:
    def __init__(self, r):
        self.r, self.bad = r, r.random() < .5

    def odd(self, good):
        """`good`, or in a broken request now and then anything."""
        return copy.deepcopy(self.r.choice(SCALARS)) if self.bad and self.r.random() < .06 else good

    def text(self):
        return self.odd(soup(self.r, Q_TAGS, 3))

    def image(self):
        r = self.r
        url = self.odd(r.choice(["https://x/a.png", "data:image/png;base64,AA", "/tmp/a.png", ""]))
        return r.choice([
            {"type": "image_url", "image_url": self.odd({"url": url})}, {"type": "image_url", "image_url": url}, {"type": "input_image", "image_url": url},
            {"type": "image", "source": self.odd({"type": "base64", "media_type": self.odd("image/jpeg"), "data": self.odd("QUI=")})},
            {"type": "image", "source": {"type": "base64"}}, {"type": "image", "source": {"type": "url", "url": url}},
            {"type": "image", "source": {"path": url}}, {"type": "image"}, {"type": "image_url"}])

    def part(self, more=()):
        r = self.r
        k = r.random()
        if k < .5:
            return self.odd({"type": self.odd("text"), "text": self.text()})
        if k < .6:
            return r.choice([{"type": "input_text", "text": self.text()}, {"text": self.text()}, {"type": "text"}, {"type": None, "text": "n"}])
        if k < .7:
            return self.odd(self.image())
        if k < .76:
            return {"type": "refusal", "refusal": self.odd(r.choice(["no", "", None]))}
        if k < .8 or not more:
            return r.choice([{"type": "file", "file": {}}, {"type": "document", "source": {"data": "AA"}}, {"type": "tool_reference"}, {"type": "redacted_thinking"}])
        return self.odd(r.choice(more)())

    def content(self, more=()):
        r = self.r
        k = r.random()
        if k < .35:
            return self.text()
        if k < .4:
            return self.odd(None)
        return self.odd([self.part(more) for _ in range(r.randint(0, 4))])

    def arguments(self):
        return self.odd(self.r.choice([None, "", " ", '{"a": 1}', {"a": [1, 2.0]}, "{cut", "[1, 2]", "5", [1, "é"], 7, '{"a": 1, "b": 2, "a": 3}', "null"]))

    def openai(self):
        r, messages = self.r, []
        for _ in range(r.randint(0, 5)):
            m = {"role": self.odd(r.choice(["system", "developer", "user", "user", "assistant", "assistant", "tool", "other"])), "content": self.content()}
            if r.random() < .1:
                del m[r.choice(["role", "content"])]
            if r.random() < .2:
                m["reasoning_content"] = self.text()
            if r.random() < .3:
                m["tool_call_id"] = self.odd("c1")
            if r.random() < .3:
                fn = lambda: {"name": self.odd("f"), "arguments": self.arguments()}      # noqa: E731
                calls = [self.odd({"id": self.odd("c1"), "type": "function", "function": self.odd(fn())}) if r.random() < .8 else fn()
                         for _ in range(r.randint(0, 3))]
                m["tool_calls"] = self.odd(json.dumps(calls) if r.random() < .1 else calls)
            messages.append(self.odd(m))
        req = {"messages": self.odd(json.dumps(messages) if r.random() < .08 else messages)}
        if r.random() < .3:
            req["reasoning_effort"] = r.choice(EFFORTS)
        if r.random() < .2:
            req["reasoning"] = self.odd({"effort": r.choice(EFFORTS)})
        if r.random() < .3:
            kw = [("enable_thinking", r.choice([True, False, None, 0, 1])), ("reasoning_effort", r.choice(EFFORTS)), ("other", 1)]
            req["chat_template_kwargs"] = self.odd(dict(r.sample(kw, r.randint(0, 3))))
        return req

    def anthropic(self):
        r, messages = self.r, []
        thinking = lambda: {"type": "thinking", "thinking": self.text(), "signature": "x"}      # noqa: E731
        use = lambda: {"type": "tool_use", "id": self.odd("t1"), "name": self.odd("f"), "input": self.arguments()}      # noqa: E731
        result = lambda: {"type": "tool_result", "tool_use_id": self.odd("t1"), "content": self.content()}      # noqa: E731
        for _ in range(r.randint(0, 5)):
            m = {"role": self.odd(r.choice(["user", "user", "assistant", "assistant", "system"])), "content": self.content((thinking, use, result))}
            if self.bad and r.random() < .05:
                del m[r.choice(["role", "content"])]
            messages.append(self.odd(m))
        req = {"messages": self.odd(json.dumps(messages) if r.random() < .08 else messages)}
        if r.random() < .5:
            req["system"] = self.system() if r.random() < .5 else self.content()
        if r.random() < .5:
            req["thinking"] = self.odd({"type": r.choice(["enabled", "enabled", "disabled", "adaptive"])})
            if r.random() < .7 and isinstance(req["thinking"], dict):
                req["thinking"]["budget_tokens"] = r.choice([0, 500, 2047, 2048, 8191, 8192, 24576, 31999, "500", " 9_000 ", "+30000", "x", -5, True, 5000.7, None,
                                                            float("nan"), 1e999, [1], "1__0", "9" * 50, "-" + "9" * 50, ""])
        if r.random() < .3:
            req["output_config"] = self.odd({"effort": r.choice(EFFORTS)})
        if r.random() < .2:
            req["reasoning_budget_tokens"] = r.choice([0, 30, None, "x"])
        return req

    def system(self):
        """Claude Code's billing header, its stamps in odd places and lengths."""
        r = self.r
        out = ["x-anthropic-billing-header:", r.choice([" ", "é" * r.randint(1, 170)])]
        stamps = ["cc_version=" + ".".join(r.choice(["2", "17", "bf4", "é9", ""]) for _ in range(r.randint(1, 5))), "cch=" + "aé"[r.random() < .2] * r.randint(0, 18),
                  "cc_entrypoint=cli"]
        for s in r.sample(stamps, r.randint(0, 3)):
            out.append(s + r.choice(["; ", ";", ";;", " ", ""]))
        text = "".join(out) + "You are;"
        return text if r.random() < .5 else [{"type": "text", "text": text}, {"type": "text", "text": "more"}]

    def tools(self, anthropic):
        r, out = self.r, []
        for name in r.sample(NAMES, r.randint(0, 4)):
            fn = {"name": self.odd(name)}
            if r.random() < .6:
                fn["description"] = self.odd("d")
            if r.random() < .8:
                fn["input_schema" if anthropic else "parameters"] = self.odd(r.choice([{}, None, {"type": "object", "properties": {"a": {"type": "string"}}}]))
            out.append(self.odd({"type": "function", "function": self.odd(fn)} if not anthropic and r.random() < .8 else fn))
        if out and r.random() < .05:
            out.append(copy.deepcopy(out[0]))
        return self.odd(json.dumps(out) if r.random() < .05 else out)

    def choice(self):
        r = self.r
        n = self.odd(r.choice(NAMES))
        return r.choice(["auto", "none", "required", "any", "sometimes é", {"type": "auto"}, {"type": "none"}, {"type": "any"}, {"type": "required"}, {"type": "tool", "name": n},
                         {"type": "function", "function": self.odd({"name": n})}, {"type": "function", "name": n}, {"type": "function"}, {"type": "banana", "x": "y" * 300}, None, 5, [1]])


def convert_case(r):
    m, anthropic = Maker(r), r.random() < .5
    req = m.anthropic() if anthropic else m.openai()
    if r.random() < .6:
        req["tools"] = m.tools(anthropic)
    if r.random() < .5:
        req["tool_choice"] = m.choice()
    return {"do": "convert", "anthropic": anthropic, "think_unasked": r.random() < .5, "req": req}


_image_source = frontend._image_source


def image_source(part):
    """An image whose source is no text passes the Python conversion and fails where it is first read; Rust refuses it in
    the conversion, in the same words."""
    src = _image_source(part)
    src.startswith
    return src


def python_convert(q, seen):
    frontend._image_source = image_source
    req, said = copy.deepcopy(q["req"]), io.StringIO()
    seen["anthropic" if q["anthropic"] else "openai"] += 1
    try:
        with contextlib.redirect_stdout(said):
            messages, tools, kw = frontend.anthropic_to_messages(req, q["think_unasked"]) if q["anthropic"] else frontend.openai_to_messages(req)
            seen_by = [[p.name, p.kwargs(kw), p.tools(tools), p.forced_call(req.get("tool_choice"), tools)] for p in frontend.PROFILES]
            out = {"ok": [messages, tools, kw, req.get("reasoning_budget_tokens"), frontend.images_of(messages),
                          list(frontend.tool_choice_of(req.get("tool_choice"))), seen_by]}
    except ValueError as e:
        out = {"error": str(e)}
        seen["refused"] += 1
    except (TypeError, KeyError, AttributeError, IndexError, OverflowError) as e:
        out = {"error": f"the request is malformed ({type(e).__name__}: {e})"}
        seen["malformed"] += 1
    seen["choices not honoured"] += bool(said.getvalue())
    return said.getvalue() + dumps(out)


# ---------------------------------------------------------------------------------------------- the reply's text
def stop_case(r):
    piece = lambda n: "".join(r.choice("ab\né`") for _ in range(r.randint(0, n)))      # noqa: E731
    stops = r.choice([piece(4), [piece(5) for _ in range(r.randint(0, 5))], [piece(3), "ab", "aba"], None, 5, [1]])
    req = {r.choice(["stop", "stop_sequences"]): stops}
    if r.random() < .1:
        req["stop_sequences"] = ["b"]
    return {"do": "stop", "req": req, "pieces": [piece(4) for _ in range(r.randint(0, 12))]}


def python_stop(q, seen):
    try:
        m = server.StopMatcher(server.stop_strings(q["req"]))
    except ValueError as e:
        seen["refused"] += 1
        return dumps({"error": str(e)})
    out = [[m.push(p), m.hit] for p in q["pieces"]]
    seen["hits"] += m.hit is not None
    seen["held at the end"] += bool(m.held)
    return dumps({"ok": out + [m.flush()]})


_TOKS = {}


def tok(pack):
    if pack not in _TOKS:
        _TOKS[pack] = server.load_tokenizer(ROOT / "data" / pack)
    return _TOKS[pack]


def detok_case(r):
    pack = r.choice(PACKS)
    t = tok(pack)
    if r.random() < .5:
        ids = [r.randrange(len(t.tokens)) for _ in range(r.randint(0, 60))]
    else:                                   # single bytes: characters split, cut short and wrong
        text = "".join(r.choice(ODD + ["日本", "𝒳", "x"]) for _ in range(r.randint(0, 20))).encode()
        b2u = sys.modules["strata_tokenizer"].BYTE_TO_UNICODE
        ids = [t.ids[b2u[r.randrange(256) if r.random() < .1 else b]] for b in text if r.random() > .08]
    return {"do": "detok", "pack": pack, "ids": ids}


def python_detok(q, seen):
    d = server.Detokenizer(tok(q["pack"]))
    out = [[d.push(i), d.pending()] for i in q["ids"]]
    seen["held a split character"] += any(p for _, p in out)
    seen["showed U+FFFD"] += any("\ufffd" in s for s, _ in out)
    return dumps([out, tok(q["pack"]).decode(q["ids"])])


def open_code_case(r):
    return {"do": "open_code", "text": soup(r, TICKS, 8)}


# ---------------------------------------------------------------------------------------------- what is not random
def python_profile(p):
    v = {k: x for k, x in vars(p).items()}
    v["specials"], v["stop_tokens"] = [list(x) for x in p.specials], list(p.stop_tokens)
    order = ("name levels refused opens closed close wrap_up call_gap quoted_think_end tool_response_wrap model_card output stop_tokens turn_token specials "
             "nested_tools no_thinking image_pad image_start image_end").split()
    assert set(order) == set(v)
    eos, turn = ENGINE_IDS[p.output]
    return {**{k: v[k] for k in order}, "engine_ids": [sorted(eos), turn]}


def fixed(_seed, _n):
    import tempfile
    sources = [(ROOT / "data" / p / "chat_template.jinja").read_text(encoding="utf-8") for p in PACKS]
    sources.append((ROOT / "front/chat_template.jinja").read_text(encoding="utf-8"))
    main = sources[0]
    only_one = ("{% for m in messages %}{% if m.tool_calls and m.tool_calls|length > 1 %}{{ raise_exception('Only one tool call is supported.') }}"
                "{% endif %}{% endfor %}")
    sources += ["{{ messages[0].content }}", "{{ missing_global() }}", "{# tools <tool_call> <function= #}{{ messages[-1].content }}",
                "{% set preserve_thinking = false %}" + main, only_one + main, only_one + sources[2],
                "{% if tools or messages[0].role == 'system' %}{{ raise_exception('Unsupported.') }}{% endif %}{{ messages[-1].content }}",
                "{% for m in messages %}{{ m.content }}{% if m.tool_calls %}<tool_call>{{ m.tool_calls|tojson }}</tool_call>{% endif %}{% endfor %}",
                sources[1].replace("('xhigh', 'high', 'low', 'off')", "('xhigh', 'high', 'medium', 'low', 'off')")]
    lines, want = [{"do": "profile"}], [dumps([python_profile(p) for p in frontend.PROFILES])]
    with tempfile.TemporaryDirectory() as d:
        for s in sources:
            path = Path(d) / "chat_template.jinja"
            path.write_text(s, encoding="utf-8")
            t = frontend.ChatTemplate(path)
            try:
                name = frontend.template_profile(t).name
            except ValueError:
                name = "none"
            lines.append({"do": "template", "source": s})
            want.append(dumps([name, t.caps]))
    return compare("fixed", lines, want, Counter())


# ---------------------------------------------------------------------------------------------- running
def compare(part, cases, want, seen):
    lines = "".join(json.dumps(c) + "\n" for c in cases)
    got = subprocess.run([BIN, str(ROOT / "data")], input=lines, stdout=subprocess.PIPE, text=True, check=True, encoding="utf-8").stdout
    got = got.split("\n")[:-1]
    at, bad = 0, []
    for q, w in zip(cases, want):
        if isinstance(w, list):
            ok, shown, at = same_parser(w, got[at], q), dumps(w), at + 1
            g = got[at - 1]
        else:
            n = w.count("\n") + 1            # the line tool_choice prints comes before the answer
            g, shown, at = "\n".join(got[at:at + n]), w, at + n
            ok = g == w
        if not ok:
            bad.append((q, shown, g))
    if at != len(got):
        bad.append(("lines left over", at, len(got)))
    return part, len(cases), bad[:3], len(bad), seen


PARTS = {"qwen": (lambda r: parser_case(r, "qwen"), python_parser), "mistral": (lambda r: parser_case(r, "mistral"), python_parser),
         "long": (long_case, python_parser), "convert": (convert_case, python_convert), "stop": (stop_case, python_stop), "detok": (detok_case, python_detok),
         "open_code": (open_code_case, lambda q, seen: dumps(server.in_open_code(q["text"])))}


def work(job):
    part, seed, n = job
    if part == "fixed":
        return fixed(seed, n)
    make, python = PARTS[part]
    frontend._TOOL_ORDERS.clear()           # Rust starts with none
    r, seen = random.Random(f"{part} {seed}"), Counter()
    cases = [make(r) for _ in range(n)]
    return compare(part, cases, [python(q, seen) for q in cases], seen)


def main():
    args = sys.argv[1:]
    n = int(args.pop(0)) if args else 20000
    seed = int(args.pop(0)) if args else 1
    parts = args or [*PARTS, "fixed"]
    share = {"long": n // 200, "detok": n // 20, "stop": n, "open_code": n, "fixed": 1}
    jobs = []
    for part in parts:
        each = 1 if part == "fixed" else max(1, share.get(part, n) // WORKERS)
        jobs += [(part, seed * 1000 + w, each) for w in range(1 if part == "fixed" else WORKERS)]
    totals, seen, failed = Counter(), {p: Counter() for p in parts}, 0
    with multiprocessing.get_context("spawn").Pool(WORKERS) as pool:
        for part, cases, bad, count, s in pool.imap_unordered(work, jobs):
            totals[part] += cases
            seen[part] += s
            failed += count
            for q, want, got in bad:
                print(f"--- {part} differs on {json.dumps(q)[:900]}\n  python {want[:900]}\n  rust   {got[:900]}")
    for part in parts:
        print(f"{part}: {totals[part]} cases; " + ", ".join(f"{k} {v}" for k, v in sorted(seen[part].items())))
    print(f"{failed} differ" if failed else "all the same")
    return bool(failed)


if __name__ == "__main__":
    sys.exit(main())
