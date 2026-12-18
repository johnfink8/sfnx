"""The NemoChonk pack (data/tokenizer-chonk): tekken-num3 over the GGUF's tokens and derived merges.

What a wrong pack costs is invisible in the ids: a qwen-shaped pre-tokenizer, a merge list in the wrong order
or a byte mapping applied twice all still produce plausible tokens.  The round trip and the digit grouping are
what see them; llama.cpp's tokenizer is the oracle the pack came from (tools/tekken_pack.py).

    python -m pytest -q front/test_tokenizer_chonk.py
"""
from __future__ import annotations

import json
import sys
import unittest
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "front" / "vendor"))
import strata_tokenizer as ST  # noqa: E402

CORPUS = [
    "Hello, world!",
    "The quick brown fox jumps over the lazy dog.",
    "def f(x):\n    return x**2\n",
    "café déjà vu",
    "你好，世界",
    "🙂🙃",
    "a\tb\r\nc  d",
    "naïve façade — “quotes” …",
    "x" * 70,
    "\x00\x01\x1f",
]


def load():
    t = REPO / "data" / "tokenizer-chonk"
    vocab = json.loads((t / "vocab.json").read_text(encoding="utf-8"))
    tokens = [None] * len(vocab)
    for s, i in vocab.items():
        tokens[i] = s
    merges = (t / "merges.txt").read_text(encoding="utf-8").split("\n")[:-1]
    types = json.loads((t / "token_type.json").read_text(encoding="utf-8"))
    pre = json.loads((t / "tokenizer.json").read_text(encoding="utf-8"))["pre"]
    return ST.Tokenizer(tokens, merges, types, pre=pre)


class ChonkTokenizerTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tok = load()

    def test_pre_and_size(self):
        self.assertEqual(self.tok.pre, "tekken-num3")
        self.assertTrue(self.tok.ignore_merges)
        self.assertEqual(len(self.tok.tokens), 262144)
        self.assertEqual(len(self.tok.ranks), 532391)

    def test_round_trip(self):
        for s in CORPUS:
            self.assertEqual(self.tok.decode(self.tok.encode(s, parse_special=True)), s, s)

    def test_numbers_group_from_the_right(self):
        for text, want in (("1234", ["1", "234"]), ("1234567", ["1", "234", "567"])):
            got = [self.tok.decode([i]) for i in self.tok.encode(text)]
            self.assertEqual(got, want, text)

    def test_specials(self):
        self.assertEqual(self.tok.encode("[INST]", parse_special=True), [3])
        self.assertEqual(self.tok.encode("[/INST]", parse_special=True), [4])
        self.assertEqual(self.tok.encode("</s>", parse_special=True), [2])


if __name__ == "__main__":
    unittest.main()
