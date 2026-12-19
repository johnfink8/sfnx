"""POST /tokenize: vLLM's raw-prompt token count, without the engine running.

The fake engine never sees these requests - only the tokenizer answers them."""
import json
import unittest
import urllib.error
import urllib.request

from front import test_parallel as tp


class TokenizeCase(tp.FakeEngineCase):
    def post(self, path, body):
        req = urllib.request.Request(self.base + path, data=json.dumps(body).encode(),
                                     headers={"Content-Type": "application/json"})
        with urllib.request.urlopen(req, timeout=10) as r:
            return json.loads(r.read().decode())

    def post_bad(self, path, body):
        req = urllib.request.Request(self.base + path, data=json.dumps(body).encode(),
                                     headers={"Content-Type": "application/json"})
        try:
            with urllib.request.urlopen(req, timeout=10) as r:
                return r.status, json.loads(r.read().decode())
        except urllib.error.HTTPError as e:
            return e.code, json.loads(e.read().decode())

    def test_plain_text_counts_like_the_engine_reads_it(self):
        self.start(1)
        text = "hello 世界"
        want = self.svc.tok.encode(text, parse_special=True)
        got = self.post("/tokenize", {"model": "m", "prompt": text})
        self.assertEqual(got, {"count": len(want), "tokens": want})

    def test_special_marker_counts_as_the_one_token_it_reads_as(self):
        self.start(1)
        got = self.post("/tokenize", {"prompt": "<|im_end|>"})
        self.assertEqual(got, {"count": 1, "tokens": [257]})

    def test_list_prompt_counts_as_sent(self):
        self.start(1)
        got = self.post("/tokenize", {"prompt": [1, 2, 3]})
        self.assertEqual(got, {"count": 3, "tokens": [1, 2, 3]})

    def test_content_key_and_v1_alias_agree_with_prompt(self):
        self.start(1)
        a = self.post("/tokenize", {"content": "abc"})
        b = self.post("/v1/tokenize", {"content": "abc"})
        c = self.post("/v1/tokenize", {"prompt": "abc"})
        self.assertEqual(a, b)
        self.assertEqual(a, c)
        self.assertEqual(a, {"count": 3, "tokens": [97, 98, 99]})

    def test_add_special_tokens_changes_nothing(self):
        self.start(1)
        got = self.post("/tokenize", {"prompt": "abc", "add_special_tokens": True})
        self.assertEqual(got["count"], 3)

    def test_bad_prompt_is_400(self):
        self.start(1)
        for body in ({}, {"prompt": 5}, {"prompt": [1, 2.5]}, {"prompt": [True]}, {"prompt": [None]}):
            code, got = self.post_bad("/tokenize", body)
            self.assertEqual(code, 400, body)
            self.assertEqual(got["error"]["type"], "invalid_request_error", body)


if __name__ == "__main__":
    unittest.main()