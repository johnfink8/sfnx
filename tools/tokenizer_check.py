#!/usr/bin/env python3
"""A tokenizer pack (data/tokenizer*/) against llama.cpp's own tokenizer on the same model: the front end's ids
(front/src/tokenizer.rs, through its tokenize example: needs cargo) must equal llama-tokenize's on every text, plain and with special tokens parsed.

    .venv/bin/python tools/tokenizer_check.py LLAMA_TOKENIZE MODEL.gguf PACK_DIR [FILE ...]

LLAMA_TOKENIZE is llama.cpp's llama-tokenize (cmake --build build --target llama-tokenize), from a llama.cpp that
reads the model's pre-tokenizer (the 35B's "qwen4": a274a3948 or later). The texts: the FILEs (default: the repo's
README, AGENTS.md, a C++ and a Python source, the pack's chat template) and a built-in set aimed at the pre-tokenizer's
edges (combining marks, CJK, emoji, whitespace runs, contractions, digits, control bytes). Each text is checked whole;
a whole-text mismatch is narrowed to its first differing line. Exit 1 on any mismatch.
"""
import json
import os
import subprocess
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent

EDGES = [
    "café naïve résumé coöperate", "é à́ _j́ ẍy", "你好，世界。日本語のテキスト、한국어 문장",
    "🙂🙃 👩‍👩‍👧‍👦 🇯🇵 ✔︎", "a  b   c\t\td\n\n\ne \r\n f g h", "I'm you're we've they'll he'd IT'S DON'T",
    "1234567890 3.14159 1e-10 0x1F 1,000,000", "\x00\x01\x07\x1b[0m\x7f", "    def f(x):\n        return x  # done\n",
    "{\"key\": [1, 2, {\"a\": null}]}", "<think>reasoning</think> <tool_call>{}</tool_call> <|im_start|>user",
    "https://example.com/a?b=c&d=e#f", "naïve​zero‍width", "x" * 300 + " " + "ab" * 200,
    "αβγ ΑΒΓ кириллица עברית العربية हिन्दी", "the the the and and in on on there other",
    # Mistral's control tags (Nano) and digit runs past three (tekken-num3 groups them from the right)
    "[INST]hi[/INST][THINK]x[/THINK] [TOOL_CALLS]f[ARGS]{\"a\": 1}</s> [SYSTEM_PROMPT]s[/SYSTEM_PROMPT]",
    "12345 123456 1234567 12345678901 ١٢٣٤٥ ²³⁴⁵ x1000y 2026-12-18",
    "HTTPServer getHTTPResponse ÉCOLE Élan ﬁne ǅungla McDonald's iPhone",
    # vocabulary entries the merges do not rebuild, each a whole pre-token (a line's start, or its own leading space):
    # where "qwen4"'s ignore_merges gives one id and "qwen35" several
    "俱乐部\n加拿大\n众所周知\n毛泽东思想\n全心全意为人民\nanjutnya\nматри\nسبب\nx документа x задолжен",
]


def llama_ids(exe: str, model: str, text: str, parse_special: bool) -> list[int]:
    with tempfile.NamedTemporaryFile("w", encoding="utf-8", suffix=".txt", delete=False) as f:
        f.write(text)
        path = f.name
    try:
        cmd = [exe, "-m", model, "-f", path, "--ids", "--no-bos", "--no-escape"]   # the text as written: "\\n" stays two characters
        if not parse_special:
            cmd.append("--no-parse-special")
        # the vocabulary only: no card is touched (one may be serving)
        env = dict(os.environ, CUDA_VISIBLE_DEVICES="")
        out = subprocess.run(cmd, capture_output=True, text=True, check=True, env=env).stdout.strip().splitlines()
    finally:
        Path(path).unlink()
    if not out:
        raise SystemExit(f"tokenizer_check: {exe} printed no ids")
    return json.loads(out[-1])


class Tokenizer:
    """The server's own, in a process of its own."""

    def __init__(self, pack: Path):
        cmd = ["cargo", "run", "-q", "--release", "--locked", "--manifest-path", str(ROOT / "front" / "Cargo.toml"),
               "--target-dir", str(ROOT / "build" / "front"), "--example", "tokenize", "--", str(pack)]
        self.p = subprocess.Popen(cmd, stdin=subprocess.PIPE, stdout=subprocess.PIPE, text=True)

    def encode(self, text: str, parse_special: bool) -> list[int]:
        self.p.stdin.write(json.dumps([text, parse_special]) + "\n")
        self.p.stdin.flush()
        line = self.p.stdout.readline()
        if not line:
            raise SystemExit(f"tokenizer_check: the server's tokenizer ended (exit {self.p.wait()})")
        return json.loads(line)


def main() -> int:
    if len(sys.argv) < 4:
        print(__doc__, file=sys.stderr)
        return 2
    exe, model, pack = sys.argv[1], sys.argv[2], Path(sys.argv[3])
    pre = json.loads((pack / "tokenizer.json").read_text(encoding="utf-8"))["pre"]
    tok = Tokenizer(pack)
    files = [Path(p) for p in sys.argv[4:]] or [ROOT / "README.md", ROOT / "AGENTS.md", ROOT / "src" / "model.cpp",
                                                 ROOT / "tools" / "tokenizer_pack.py", pack / "chat_template.jinja"]
    texts = [(str(p), p.read_text(encoding="utf-8")) for p in files] + [(f"edge {i}", s) for i, s in enumerate(EDGES)]
    bad = 0
    for name, text in texts:
        for special in (False, True):
            want = llama_ids(exe, model, text, special)
            got = tok.encode(text, parse_special=special)
            if got == want:
                continue
            bad += 1
            where = "the whole text"
            for n, line in enumerate(text.split("\n")):
                if line and tok.encode(line, parse_special=special) != llama_ids(exe, model, line, special):
                    where = f"line {n + 1}: {line[:120]!r}"
                    break
            print(f"MISMATCH {name} (special {'parsed' if special else 'plain'}): {len(got)} ids against llama.cpp's "
                  f"{len(want)}; first at {where}")
    print(f"tokenizer_check: {len(texts)} texts, plain and special: {'all equal' if not bad else f'{bad} MISMATCH'} "
          f"(pack {pack}, pre {pre})")
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main())
