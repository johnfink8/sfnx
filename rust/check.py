"""The Rust prompt path against Service.encode_prompt, on every pack: random conversations (the ids, turn after turn
through both sides' kept prompts, or the same refusal), random text, and every character's class.

  python rust/check.py PACK [conversations] [seed]      # from the checkout, with sfnx_prompt importable
"""
import json
import random
import sys
import types
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path[:0] = [str(ROOT), str(ROOT / "front"), str(ROOT / "front/vendor")]
if sys.platform != "linux":            # front/lifeline.py needs Linux's prctl; nothing here starts a process
    sys.modules["front.lifeline"] = types.ModuleType("front.lifeline")
    sys.modules["front.lifeline"].popen = None

import regex  # noqa: E402
import sfnx_prompt  # noqa: E402
from front import server  # noqa: E402
from front import frontend  # noqa: E402

TEXTS = [p.read_text() for p in [ROOT / "front/frontend.py", ROOT / "README.md", ROOT / "docs/config.md"]]
ODD = ["", " ", "  ", "\n", "\r\n", " \n ", "\t", "é", "e\u0301", "\u0301", "日本語テキスト", "ʰ", "ǅ", "ß", "Ⅻ", "²", "١٢٣٤", "1234567",
       "😀👩‍👩‍👧", "\u00a0", "\u2028", "\u0085", "\x1c", "\x00", "\x7f", "don't", "I'LL", "'ve", "a/b//\n", "...\n\n", "\U000F0E01",
       "\U000F0E12", "\ufeff", "x" * 90, "<|im_star", "</thinking>", "ABCdef", "ÀÉî", "ʰA", "Aʰ", "\"\\", "\x08\x0c\x1b",
       "<__media_1__>", "<__media_2__> after"]


def python_side(pack):
    svc = server.Service.__new__(server.Service)
    svc.tok = server.load_tokenizer(ROOT / "data" / pack)
    svc.template = frontend.ChatTemplate(ROOT / "data" / pack / "chat_template.jinja")
    svc.profile = frontend.template_profile(svc.template)
    svc.literals = frontend.literal_tags(svc.tok.control_tokens)
    from strata_tokenizer import PromptEncoder
    svc.prompts = PromptEncoder(svc.tok)
    return svc


def rust_side(svc, pack):
    return sfnx_prompt.PromptPath(ROOT / "data" / pack, svc.profile.tool_response_wrap)


def rust_ids(rs, svc, messages, tools, kwargs, store=True):
    return rs.encode_prompt(messages, svc.profile.tools(tools), svc.profile.kwargs(kwargs), store)[0]


class Maker:
    def __init__(self, svc, rng):
        self.rng, self.tags = rng, list(svc.literals)
        self.common = [t for t in self.tags if not t.startswith("<SPECIAL_")]

    def text(self, n=4):
        r, out = self.rng, []
        for _ in range(r.randrange(n + 1)):
            k = r.random()
            if k < .5:
                t = r.choice(TEXTS)
                o = r.randrange(len(t))
                out.append(t[o:o + r.randrange(200)])
            elif k < .8:
                out.append(r.choice(ODD))
            elif k < .85:
                out.append(chr(r.choice([r.randrange(0x20, 0x3000), r.randrange(0x10000, 0x1F000)])))
            elif k < .87:
                out.append("".join(r.choice("日本語漢字仮名交文") for _ in range(r.randrange(200))))
            elif self.quote:
                out.append(r.choice(self.common if r.random() < .8 else self.tags))
        return r.choice(["", " ", "\n"]).join(out)

    def value(self, depth=2):
        r = self.rng
        k = r.randrange(9 if depth else 6)
        if k == 0:
            return r.choice([0, -1, 7, 2 ** 40, 2 ** 70, True, False, None])
        if k == 1:
            return r.choice([0.0, -0.0, 1.0, 0.1, 1e16, 1.5e16, 123456789012345.6, 1e-5, 1.25e-7, 0.0001, 1e22, -2.5e300, r.random()])
        if k < 6:
            return self.text(2)
        if k == 6:
            return [self.value(depth - 1) for _ in range(r.randrange(4))]
        return {self.text(1) or "k": self.value(depth - 1) for _ in range(r.randrange(4))}

    def content(self, role):
        r = self.rng
        k = r.random()
        if k < .75:
            t = self.text()
            if role == "user" and r.random() < .1:
                t = r.choice(["", " "]) + "<tool_response>" + t + "</tool_response>" + r.choice(["", "\n"])
            if role == "assistant" and r.random() < .1:
                t = "<think>" + t + "</think>" + self.text(2)
            return t
        if k < .8:
            return None
        parts = [{"type": "text", "text": self.text(2)} for _ in range(r.randrange(4))]
        if r.random() < .3:
            parts.insert(r.randrange(len(parts) + 1), {"type": "image", "source": "x.png"})
        if parts and r.random() < .1 and "text" in parts[0] and "text" in parts[-1]:
            parts[0]["text"] = "<tool_response>" + parts[0]["text"]
            parts[-1]["text"] += "</tool_response>"
        return parts

    def messages(self, n):
        r, out, ids = self.rng, [], []
        for i in range(n):
            role = r.choice(["user", "assistant", "assistant", "tool", "tool", "user"]) if i else r.choice(["system", "user"])
            if r.random() < .004:
                role = r.choice(["system", "developer", "banana"])
            m = {"role": role, "content": self.content(role)}
            if role == "assistant":
                ids = []
                if r.random() < .4:
                    m["reasoning_content"] = self.text(2)
                if r.random() < .6:
                    ids = [f"call_{r.randrange(999)}" for _ in range(r.randrange(1, 4))]
                    m["tool_calls"] = [{"id": c, "type": "function", "name": f"tool_{c[-1]}", "arguments": self.args()} for c in ids]
                    if r.random() < .8:
                        for c in m["tool_calls"]:
                            c["function"] = {"name": c.pop("name"), "arguments": c.pop("arguments")}
            if role == "tool" and r.random() < .95:
                m["tool_call_id"] = r.choice(ids) if ids and r.random() < .9 else "call_x"
            out.append(m)
        return out

    def args(self):
        a = {f"a{i}": self.value() for i in range(self.rng.randrange(4))}
        return a if self.rng.random() < .97 else json.dumps(a)

    def request(self):
        r = self.rng
        self.quote = r.random() < .6
        kw = {}
        if r.random() < .5:
            kw["reasoning_effort"] = r.choice(["low", "medium", "high", "xhigh"])
        if r.random() < .4:
            kw["enable_thinking"] = r.random() < .5
        if r.random() < .3:
            kw["preserve_thinking"] = r.random() < .5
        tools = [{"name": f"tool_{i}", "description": self.text(1), "parameters": self.value()} for i in range(r.randrange(1, 4))] \
            if r.random() < .5 else None
        return self.messages(r.randrange(1, 14)), tools, kw


def run(f):
    try:
        return "ids", f()
    except Exception as e:             # a refusal: both sides must give one, in the same words where the template wrote them
        return "refused", str(e)


def classes(rs):
    bits = rs.classes()
    want = {1: r"\p{L}", 2: r"\p{N}", 4: r"\p{M}", 8: r"\s", 16: r"[\p{Lu}\p{Lt}]", 32: r"\p{Ll}", 64: r"[\p{Lm}\p{Lo}\p{M}]"}
    every = "".join(chr(c) for c in range(0x110000) if not 0xD800 <= c < 0xE000)
    bad = {}
    for bit, pat in want.items():
        got = {c for c in range(0x110000) if bits[c] & bit}
        diff = got ^ {ord(m) for m in regex.findall(pat, every)}
        if diff:
            bad[pat] = (len(diff), [hex(c) for c in sorted(diff)[:5]])
    return bad


def main():
    pack, n, seed = sys.argv[1], int(sys.argv[2]) if len(sys.argv) > 2 else 2000, int(sys.argv[3]) if len(sys.argv) > 3 else 0
    svc = python_side(pack)
    rs = rust_side(svc, pack)
    assert rs.n_vocab == len(svc.tok.tokens)
    bad = classes(rs)
    print(f"{pack}: character classes that differ: {bad or 'none'}", flush=True)
    rng = random.Random(seed)
    mk = Maker(svc, rng)
    count, wrong, words = {"ids": 0, "refused": 0}, [], {}
    for i in range(n):
        messages, tools, kw = mk.request()
        for turn in range(3):
            before = json.dumps([messages, tools])
            py = run(lambda: svc.encode_prompt(messages, tools, kw))
            ru = run(lambda: rust_ids(rs, svc, messages, tools, kw))
            assert json.dumps([messages, tools]) == before
            count[py[0]] += 1
            if py[0] != ru[0] or (py[0] == "ids" and py != ru):
                wrong.append((i, turn, py[0], ru[0], (py[1] if py[0] == "refused" else ru[1] if ru[0] == "refused" else "ids differ"), messages, tools, kw))
                break
            if py[0] == "refused":
                if py[1] != ru[1]:
                    words[(py[1][:110], ru[1][:110])] = words.get((py[1][:110], ru[1][:110]), 0) + 1
                break
            messages = messages + mk.messages(rng.randrange(1, 4))[0 if rng.random() < .1 else 1:]
    text_bad = 0
    mk.quote = True
    for i in range(n):
        t = mk.text(12)
        text_bad += rs.encode_text(t) != svc.tok.encode(t, parse_special=True)
    print(f"{pack}: {count['ids']} prompts and {count['refused']} refusals compared, {len(wrong)} differ; {n} texts, {text_bad} differ")
    for (a, b), k in sorted(words.items(), key=lambda x: -x[1])[:8]:
        print(f"  refused by both in other words x{k}: {a!r} | {b!r}")
    for w in sorted(wrong, key=lambda w: len(json.dumps(w[5])))[:3]:
        print("  DIFFERS", w[:5], json.dumps(w[5:], ensure_ascii=True)[:1500])
        if w[2] == w[3] == "ids":
            m, t, ch = frontend.mark_think_literals(w[5], w[6], svc.literals, svc.profile.tool_response_wrap)
            p = svc.template.render(m, tools=svc.profile.tools(t), **svc.profile.kwargs(w[7]))
            p = frontend.unmark_think_literals(p, svc.literals)[0] if ch else p
            q = rs.render(w[5], svc.profile.tools(w[6]), svc.profile.kwargs(w[7]))
            k = next((k for k, (x, y) in enumerate(zip(p, q)) if x != y), min(len(p), len(q)))
            print("    text", "same" if p == q else f"differs at {k}: {p[max(0, k - 60):k + 60]!r} | {q[max(0, k - 60):k + 60]!r}")
    return 1 if bad or wrong or text_bad else 0


if __name__ == "__main__":
    sys.exit(main())
