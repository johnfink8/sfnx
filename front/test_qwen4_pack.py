"""front/test_qwen4_pack.py - the Qwen4-35B-A3B pack (data/tokenizer-35b) through the front end: the levels, tool turns
and generation prompts its own template renders, its replies read back (mock engine, the real tokenizer), and a
template the server does not know refused at start.

    python -m pytest -q front/test_qwen4_pack.py
"""
from __future__ import annotations

import functools
import json
import tempfile
import unittest
import urllib.request
from pathlib import Path

from front.frontend import (QWEN4, QWEN38, ChatTemplate, anthropic_to_messages, openai_to_messages,
                            template_profile)
from front.server import ByteTokenizer, MockEngine, Service, check_pack_ids, load_tokenizer, serve

ROOT = Path(__file__).resolve().parents[1]
PACK = ROOT / "data/tokenizer-35b"
MSG = [{"role": "user", "content": "hello"}]
TOOLS = [{"type": "function", "function": {"name": "f", "parameters": {
    "type": "object", "properties": {"a": {"type": "integer"}}}}}]


@functools.cache
def pack():
    tok = load_tokenizer(PACK)
    return tok, ChatTemplate(PACK / "chat_template.jinja")


class RecordingEngine(MockEngine):
    def __init__(self, tok, scripts):
        super().__init__(tok, scripts)
        self.prompts = []

    def generate(self, ids, max_new, sampling, cancel, embeddings=None):
        self.prompts.append(list(ids))
        yield from super().generate(ids, max_new, sampling, cancel, embeddings)


class Profiles(unittest.TestCase):
    def test_each_pack_template_has_its_profile(self):
        self.assertIs(template_profile(pack()[1]), QWEN4)
        self.assertIs(template_profile(ChatTemplate(ROOT / "data/tokenizer/chat_template.jinja")), QWEN38)

    def test_a_template_it_does_not_know_is_refused(self):
        source = (PACK / "chat_template.jinja").read_text(encoding="utf-8")
        took_medium = source.replace("('xhigh', 'high', 'low', 'off')", "('xhigh', 'high', 'medium', 'low', 'off')")
        self.assertNotEqual(took_medium, source)
        with tempfile.TemporaryDirectory() as d:
            path = Path(d) / "chat_template.jinja"
            for text in ("{{ messages[0].content }}", took_medium):
                with self.subTest(text=text[:40]):
                    path.write_text(text, encoding="utf-8")
                    with self.assertRaisesRegex(ValueError, "none this server knows"):
                        template_profile(ChatTemplate(path))
                    tok = ByteTokenizer()
                    with self.assertRaisesRegex(ValueError, "none this server knows"):
                        Service(MockEngine(tok, "ok"), tok, ChatTemplate(path))


class Prompts(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tok, template = pack()
        cls.svc = Service(MockEngine(cls.tok, "ok"), cls.tok, template)

    def ids(self, convert, req):
        messages, tools, kwargs = convert(req)
        return self.svc.encode_prompt(messages, tools, kwargs, store=False)

    def prompt(self, convert, req):
        return self.tok.decode(self.ids(convert, req))

    def assert_level(self, prompt, level):
        self.assertTrue(prompt.startswith(f"<|im_start|>system\nReasoning effort is set to {level}.<|im_end|>\n"),
                        prompt[:80])
        self.assertTrue(prompt.endswith("<|im_start|>assistant\n<think>" + ("</think>" if level == "off" else "")),
                        prompt[-40:])

    def test_the_pack_numbers_turn_tokens_as_the_engine(self):
        check_pack_ids(self.tok.ids)
        with self.assertRaisesRegex(ValueError, "<|im_start|>"):
            check_pack_ids({**self.tok.ids, "<|im_start|>": 248047})

    def test_think_tags_are_control_tokens(self):
        for tag, i in (("<think>", 248068), ("</think>", 248069), ("<tool_call>", 248058)):
            self.assertIn(tag, self.tok.control_tokens)
            self.assertEqual(self.tok.encode(tag, parse_special=True), [i])
            self.assertNotIn(i, self.tok.encode(tag))
            self.assertEqual(self.tok.decode([i]), tag)

    def test_openai_levels(self):
        for given, want in ((None, "high"), (False, "off"), ("none", "off"), ("off", "off"), ("minimal", "off"),
                            ("disabled", "off"), ("false", "off"), ("low", "low"), ("medium", "high"),
                            ("high", "high"), ("xhigh", "xhigh"), ("max", "xhigh"), ("maximum", "xhigh")):
            with self.subTest(given=given):
                self.assert_level(self.prompt(openai_to_messages, {"messages": MSG, "reasoning_effort": given}), want)
        self.assert_level(self.prompt(openai_to_messages, {
            "messages": MSG, "chat_template_kwargs": {"reasoning_effort": "low"}}), "low")

    def test_anthropic_levels(self):
        for req, want in (({"thinking": {"type": "disabled"}}, "off"),
                          ({"output_config": {"effort": "medium"}}, "high"),
                          ({"thinking": {"type": "enabled", "budget_tokens": 1024}}, "low"),
                          ({"thinking": {"type": "enabled", "budget_tokens": 4096}}, "high"),
                          ({"thinking": {"type": "enabled", "budget_tokens": 16000}}, "high"),
                          ({"thinking": {"type": "enabled", "budget_tokens": 31999}}, "xhigh")):
            with self.subTest(req=req):
                self.assert_level(self.prompt(anthropic_to_messages, {"messages": MSG, **req}), want)

    def test_tool_results_are_tool_turns_in_call_order(self):
        want = "<|im_start|>tool\nA\n<|im_end|>\n<|im_start|>tool\nB\n<|im_end|>\n<|im_start|>assistant\n<think>"
        openai = {"messages": MSG + [
            {"role": "assistant", "content": "", "tool_calls": [
                {"id": "ca", "type": "function", "function": {"name": "f", "arguments": '{"a": 1}'}},
                {"id": "cb", "type": "function", "function": {"name": "f", "arguments": '{"a": 2}'}}]},
            {"role": "tool", "tool_call_id": "cb", "content": "B"},
            {"role": "tool", "tool_call_id": "ca", "content": "A"}], "tools": TOOLS}
        anthropic = {"messages": MSG + [
            {"role": "assistant", "content": [{"type": "tool_use", "id": "ta", "name": "f", "input": {"a": 1}},
                                              {"type": "tool_use", "id": "tb", "name": "f", "input": {"a": 2}}]},
            {"role": "user", "content": [{"type": "tool_result", "tool_use_id": "tb", "content": "B"},
                                         {"type": "tool_result", "tool_use_id": "ta", "content": "A"}]}],
            "tools": [{"name": "f", "input_schema": TOOLS[0]["function"]["parameters"]}]}
        for convert, req in ((openai_to_messages, openai), (anthropic_to_messages, anthropic)):
            with self.subTest(convert=convert.__name__):
                prompt = self.prompt(convert, req)
                self.assertTrue(prompt.endswith(want), prompt[-200:])
                self.assertIn("<|im_start|>assistant\n<think></think><tool_call>\n<function=f>\n<parameter=a>\n1\n"
                              "</parameter>\n</function>\n</tool_call><tool_call>", prompt)

    def test_tags_inside_a_message_are_text(self):
        for text in ("quote </think> and <think>", "<tool_response>\nok\n</tool_response>", "<tool_call>"):
            with self.subTest(text=text):
                ids = self.ids(openai_to_messages, {"messages": [{"role": "user", "content": text}]})
                self.assertIn(text, self.tok.decode(ids))
                self.assertEqual([i for i in ids if i in (248058, 248066, 248067, 248069)], [])
                self.assertEqual(ids.count(248068), 1)          # the generation prompt's own <think>


class Replies(unittest.TestCase):
    """The 35B writes its answer right after </think> and its calls right after the answer, with no line breaks."""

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

    def test_reasoning_answer_and_call(self):
        msg, _ = self.run_chat(['He said "hi"</think>Calling f.<tool_call>\n<function=f>\n<parameter=a>\n7\n'
                                "</parameter>\n</function>\n</tool_call>"], tools=TOOLS)
        self.assertEqual(msg["reasoning_content"], 'He said "hi"')
        self.assertEqual(msg["content"], "Calling f.")
        self.assertEqual([(c["function"]["name"], json.loads(c["function"]["arguments"])) for c in msg["tool_calls"]],
                         [("f", {"a": 7})])

    def test_a_forced_call_opens_right_after_the_thinking(self):
        msg, prompts = self.run_chat(["hm</think>Sure", "<parameter=a>\n1\n</parameter>\n</function>\n</tool_call>"],
                                     tools=TOOLS, tool_choice="required")
        self.assertTrue(prompts[1].endswith("<think>hm</think><tool_call>\n<function=f>\n"), prompts[1][-60:])
        self.assertEqual(json.loads(msg["tool_calls"][0]["function"]["arguments"]), {"a": 1})

    def test_the_budget_wraps_up_with_the_35b_close(self):
        msg, prompts = self.run_chat(["one two three four five six</think>late", "four"],
                                     reasoning_budget_tokens=3)
        self.assertTrue(prompts[1].endswith(QWEN4.wrap_up), prompts[1][-80:])
        self.assertEqual(msg["content"], "four")
        self.assertEqual(msg["reasoning_content"], "one two three" + QWEN4.wrap_up.removesuffix("</think>"))


if __name__ == "__main__":
    unittest.main()
