"""front/test_nano_pack.py - the Mistral 5 Nano pack (data/tokenizer-nano) through the front end: its profile, ids and
control tokens, the levels and tool turns its own template renders, its replies read back (mock engine, the real
tokenizer), and Mistral's output parser on its own.

    python -m pytest -q front/test_nano_pack.py
"""
from __future__ import annotations

import functools
import hashlib
import json
import unittest
import urllib.request
from pathlib import Path

from front.frontend import (NANO, ChatTemplate, MistralOutputParser, anthropic_to_messages, openai_to_messages,
                            template_profile)
from front.server import MockEngine, Service, check_pack_ids, load_tokenizer, serve

ROOT = Path(__file__).resolve().parents[1]
PACK = ROOT / "data/tokenizer-nano"
MSG = [{"role": "user", "content": "hello"}]
TOOLS = [{"type": "function", "function": {"name": "f", "parameters": {
    "type": "object", "properties": {"a": {"type": "integer"}}}}}]
CONTROLS = {"<s>": 1, "</s>": 2, "[INST]": 3, "[/INST]": 4, "[TOOL_CALLS]": 9, "[ARGS]": 32, "[THINK]": 34,
            "[/THINK]": 35, "[MODEL_SETTINGS]": 36, "[/MODEL_SETTINGS]": 37}
# tokenizer.chat_template in Unsloth's NemoChonk-Nano-95B-A7B-Preview GGUFs
UNSLOTH_TEMPLATE_SHA256 = "efbd88e232fd71fa7cdf80842031aa757bc98fe8c97a01c94dd592ee6b57df76"


@functools.cache
def pack():
    tok = load_tokenizer(PACK)
    return tok, ChatTemplate(PACK / "chat_template.jinja")


class RecordingEngine(MockEngine):
    def __init__(self, tok, scripts):
        super().__init__(tok, scripts, end_token="</s>")
        self.prompts = []

    def generate(self, ids, max_new, sampling, cancel, embeddings=None):
        self.prompts.append(list(ids))
        yield from super().generate(ids, max_new, sampling, cancel, embeddings)


class Pack(unittest.TestCase):
    def test_the_template_is_nano(self):
        self.assertIs(template_profile(pack()[1]), NANO)

    def test_the_template_is_unsloths_plus_one_break(self):
        """Without the break, every change of speaker scans to the end of the conversation: seconds a request at
        1,000 messages.  When Unsloth's template stops there itself, take theirs and drop this test."""
        ours = (PACK / "chat_template.jinja").read_bytes()
        stop = b"                {%- set run.open = false -%}\n"
        patch = b"                {%- break -%}\n"
        self.assertEqual(ours.count(stop + patch), 1)
        self.assertEqual(hashlib.sha256(ours.replace(stop + patch, stop)).hexdigest(), UNSLOTH_TEMPLATE_SHA256)

    def test_stop_and_turn_ids_are_the_engine_build(self):
        tok = pack()[0]
        check_pack_ids(tok.ids, NANO)
        with self.assertRaisesRegex(ValueError, r"\[INST\]"):
            check_pack_ids({**tok.ids, "[INST]": 5}, NANO)
        with self.assertRaisesRegex(ValueError, "<|im_end|>"):
            check_pack_ids(tok.ids)             # Qwen's, which this pack does not number

    def test_tags_are_control_tokens(self):
        tok = pack()[0]
        for tag, i in CONTROLS.items():
            with self.subTest(tag=tag):
                self.assertIn(tag, tok.control_tokens)
                self.assertEqual(tok.encode(tag, parse_special=True), [i])
                self.assertNotIn(i, tok.encode(tag))
                self.assertEqual(tok.decode([i]), tag)


class Prompts(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tok, template = pack()
        cls.svc = Service(MockEngine(cls.tok, "ok", end_token="</s>"), cls.tok, template)

    def ids(self, convert, req):
        messages, tools, kwargs = convert(req)
        return self.svc.encode_prompt(messages, tools, kwargs, store=False)

    def prompt(self, convert, req):
        return self.tok.decode(self.ids(convert, req))

    def assert_level(self, ids, level):
        self.assertEqual(ids[0], 1)            # <s>
        prompt = self.tok.decode(ids)
        self.assertIn('[MODEL_SETTINGS]{"reasoning_effort": "%s"}[/MODEL_SETTINGS][INST]' % level, prompt)
        self.assertTrue(prompt.endswith("[/INST]"), prompt[-40:])

    def test_openai_levels(self):
        # no level turns the thinking off: "none" is the lowest, low
        for given, want in ((None, "high"), (False, "low"), ("none", "low"), ("low", "low"), ("medium", "high"),
                            ("high", "high"), ("xhigh", "max"), ("max", "max")):
            with self.subTest(given=given):
                self.assert_level(self.ids(openai_to_messages, {"messages": MSG, "reasoning_effort": given}), want)

    def test_anthropic_levels(self):
        for req, want in (({"thinking": {"type": "disabled"}}, "low"),
                          ({"thinking": {"type": "enabled", "budget_tokens": 1024}}, "low"),
                          ({"thinking": {"type": "enabled", "budget_tokens": 31999}}, "max")):
            with self.subTest(req=req):
                self.assert_level(self.ids(anthropic_to_messages, {"messages": MSG, **req}), want)

    def test_tools_calls_and_results(self):
        prompt = self.prompt(openai_to_messages, {"messages": MSG + [
            {"role": "assistant", "content": "", "tool_calls": [
                {"id": "ca", "type": "function", "function": {"name": "f", "arguments": '{"a": 1}'}},
                {"id": "cb", "type": "function", "function": {"name": "f", "arguments": '{"a": 2}'}}]},
            {"role": "tool", "tool_call_id": "cb", "content": "B"},
            {"role": "tool", "tool_call_id": "ca", "content": "A"}], "tools": TOOLS})
        self.assertIn('[AVAILABLE_TOOLS][{"type": "function", "function": {"name": "f", "description": "", '
                      '"parameters": {"type": "object", "properties": {"a": {"type": "integer"}}}}}][/AVAILABLE_TOOLS]',
                      prompt)
        self.assertTrue(prompt.endswith('[/INST][TOOL_CALLS]f[ARGS]{"a": 1}[TOOL_CALLS]f[ARGS]{"a": 2}</s>'
                                        "[TOOL_RESULTS]A[/TOOL_RESULTS][TOOL_RESULTS]B[/TOOL_RESULTS]"), prompt[-160:])

    def test_tags_inside_a_message_are_text(self):
        text = "quote [THINK] and [/INST] or [TOOL_CALLS]f[ARGS]{} </s>"
        ids = self.ids(openai_to_messages, {"messages": [{"role": "user", "content": text}]})
        self.assertIn(text, self.tok.decode(ids))
        self.assertEqual([i for i in ids if i in (2, 9, 32, 34)], [])
        self.assertEqual((ids.count(3), ids.count(4)), (1, 1))    # the template's own [INST] ... [/INST]

    def test_a_picture_is_its_rows_of_img_then_img_end(self):
        """The template's one [IMG] becomes one [IMG] a row of the encoder (its [IMG_BREAK] rows among them), then
        [IMG_END], as llama.cpp's mtmd lays out pixtral; an [IMG] in the message's text stays text."""
        import tempfile

        class FakeVision:
            def __init__(self, d):
                self.dir = Path(d)
                self.rows = self.dir / "img.sve"
                self.rows.write_bytes(b"rows")

            def encode(self, source):
                return self.rows, 5

        img, img_end = 10, 13
        with tempfile.TemporaryDirectory() as d:
            svc = Service(MockEngine(self.tok, "ok", end_token="</s>"), self.tok, pack()[1], vision=FakeVision(d))
            for text in ("what is it? the docs write [IMG] for a picture", "what is it?"):
                with self.subTest(text=text):
                    msgs, tools, kwargs = openai_to_messages({"messages": [{"role": "user", "content": [
                        {"type": "text", "text": text},
                        {"type": "image_url", "image_url": {"url": "x.png"}}]}]})
                    ids, _, _ = svc.prepare(msgs, tools, kwargs)
                    self.assertEqual(ids.count(img), 5)
                    self.assertEqual(ids.count(img_end), 1)
                    k = ids.index(img)
                    self.assertEqual(ids[k:k + 6], [img] * 5 + [img_end])
                    self.assertIn(text, self.tok.decode(ids))
            svc.embeddings.path.unlink(missing_ok=True)


class Replies(unittest.TestCase):
    """Nano opens its thinking itself, answers right after [/THINK], and writes its calls right after the answer."""

    def run_chat(self, scripts, **extra):
        tok, template = pack()
        engine = RecordingEngine(tok, scripts)
        httpd = serve(Service(engine, tok, template), port=0)
        try:
            body = {"model": "m", "messages": MSG, "max_tokens": 200, **extra}
            req = urllib.request.Request(f"http://127.0.0.1:{httpd.server_address[1]}/v1/chat/completions",
                                         data=json.dumps(body).encode(), headers={"Content-Type": "application/json"})
            with urllib.request.urlopen(req, timeout=30) as r:
                msg = json.loads(r.read())["choices"][0]["message"]
        finally:
            httpd.shutdown()
            httpd.server_close()
        return msg, [tok.decode(p) for p in engine.prompts]

    def test_models_say_the_thinking_cannot_be_turned_off(self):
        tok, template = pack()
        httpd = serve(Service(MockEngine(tok, "ok", end_token="</s>"), tok, template), port=0)
        try:
            with urllib.request.urlopen(f"http://127.0.0.1:{httpd.server_address[1]}/v1/models", timeout=30) as r:
                self.assertIs(json.loads(r.read())["data"][0]["meta"]["thinking_off"], False)
        finally:
            httpd.shutdown()
            httpd.server_close()

    def test_reasoning_answer_and_calls(self):
        msg, _ = self.run_chat(['[THINK]He said "hi"[/THINK]Calling f.[TOOL_CALLS]f[ARGS]{"a": 7}'
                                '[TOOL_CALLS]f[ARGS]{"a": {"b": "}"}}'], tools=TOOLS)
        self.assertEqual(msg["reasoning_content"], 'He said "hi"')
        self.assertEqual(msg["content"], "Calling f.")
        self.assertEqual([(c["function"]["name"], json.loads(c["function"]["arguments"])) for c in msg["tool_calls"]],
                         [("f", {"a": 7}), ("f", {"a": {"b": "}"}})])

    def test_an_answer_without_thinking(self):
        msg, _ = self.run_chat(["Just this."])
        self.assertEqual(msg["content"], "Just this.")
        self.assertFalse(msg.get("reasoning_content"))

    def test_a_forced_call_opens_right_after_the_thinking(self):
        msg, prompts = self.run_chat(["[THINK]hm[/THINK]Sure", '{"a": 1}'], tools=TOOLS, tool_choice="required")
        self.assertTrue(prompts[1].endswith("[THINK]hm[/THINK][TOOL_CALLS]f[ARGS]"), prompts[1][-60:])
        self.assertEqual(json.loads(msg["tool_calls"][0]["function"]["arguments"]), {"a": 1})

    def test_the_budget_wraps_up_with_the_nano_close(self):
        # the [THINK] the model opens with is one of the budget's tokens
        msg, prompts = self.run_chat(["[THINK]one two three four five six[/THINK]late", "four"],
                                     reasoning_budget_tokens=3)
        self.assertTrue(prompts[1].endswith(NANO.wrap_up), prompts[1][-80:])
        self.assertEqual(msg["content"], "four")
        self.assertEqual(msg["reasoning_content"], "one two" + NANO.wrap_up.removesuffix("[/THINK]"))


class Parser(unittest.TestCase):
    TOOLS = [{"name": "f"}, {"name": "g"}]

    def events(self, text, step=None, **kw):
        p = MistralOutputParser(tools=kw.pop("tools", self.TOOLS), stream_tools=True, **kw)
        out = []
        for i in range(0, len(text), step or len(text) or 1):
            out += p.feed(text[i:i + (step or len(text))])
        out += p.finish()
        return p, out

    def summary(self, events):
        """Reasoning and content joined, calls as (name, args), and each call's streamed arguments."""
        r = "".join(e.text for e in events if e.kind == "reasoning")
        c = "".join(e.text for e in events if e.kind == "content")
        calls = [(e.call.name, e.call.arguments) for e in events if e.kind == "tool_call"]
        streamed = {}
        for e in events:
            if e.kind == "tool_args":
                streamed[e.call.id] = streamed.get(e.call.id, "") + e.text
        return r, c, calls, sorted(streamed.values())

    def test_streamed_matches_whole(self):
        text = '[THINK]x [y] z[/THINK]\nAnswer {not json}.[TOOL_CALLS]f[ARGS]{"s": "a\\"}[TOOL_CALLS]", "n": [1]}' \
               '[TOOL_CALLS]g[ARGS] {}'
        whole = self.summary(self.events(text)[1])
        self.assertEqual(whole[:3], ("x [y] z", "Answer {not json}.",
                                     [("f", {"s": 'a"}[TOOL_CALLS]', "n": [1]}), ("g", {})]))
        for step in (1, 2, 3, 7):
            with self.subTest(step=step):
                self.assertEqual(self.summary(self.events(text, step)[1]), whole)
        for args in whole[3]:
            self.assertIsInstance(json.loads(args), dict)

    def test_a_call_written_while_thinking_ends_it(self):
        _, ev = self.events('[THINK]plan[TOOL_CALLS]f[ARGS]{"a": 1}')
        self.assertEqual(self.summary(ev)[:3], ("plan", "", [("f", {"a": 1})]))

    def test_calls_that_are_not_calls_are_text(self):
        for text in ('[TOOL_CALLS]h[ARGS]{"a": 1}', "[TOOL_CALLS]f[ARGS][1, 2]", "[TOOL_CALLS]f no args\nmore"):
            with self.subTest(text=text):
                p, ev = self.events(text)
                r, c, calls, _ = self.summary(ev)
                self.assertEqual((r, calls, p.unread), ("", [], 1))
                self.assertEqual(c, text)

    def test_a_cut_call_stays_unfinished(self):
        p, ev = self.events('[TOOL_CALLS]f[ARGS]{"a": 1')
        kinds = [e.kind for e in ev]
        self.assertIn("tool_start", kinds)
        self.assertNotIn("tool_call", kinds)
        self.assertEqual(p.state, "content")

    def test_no_tools_declared(self):
        _, ev = self.events('[TOOL_CALLS]f[ARGS]{"a": 1}', tools=None, declared_only=False)
        self.assertEqual(self.summary(ev)[2], [("f", {"a": 1})])
        _, ev = self.events('[TOOL_CALLS]f[ARGS]{"a": 1}', tools=None, declared_only=True)
        self.assertEqual(self.summary(ev)[2], [])


if __name__ == "__main__":
    unittest.main()
