"""A prompt file for fnx_run and fnx_logref (the "tokens" record of the reference dumps) from token ids, for a model
whose tokenizer is llama.cpp's own (Nano: `llama-tokenize -m MODEL.gguf --ids -p TEXT` prints them as a list).

    ids_prompt.py OUT.bin "[1, 1784, 6233]"        (or - to read the list from stdin)
"""
import json
import struct
import sys

if len(sys.argv) != 3:
    raise SystemExit(__doc__)
out_path, text = sys.argv[1], sys.argv[2]
if text == "-":
    text = sys.stdin.read()
ids = json.loads(text.strip().splitlines()[-1])
if not ids or not all(isinstance(i, int) and 0 <= i < 1 << 24 for i in ids):
    raise SystemExit(f"ids_prompt: want a non-empty list of token ids below 2^24 (exact in f32), got {text!r}")
name = b"tokens"
with open(out_path, "wb") as f:
    f.write(struct.pack("<I", len(name)) + name + struct.pack("<I", 1) + struct.pack("<q", len(ids)))
    f.write(struct.pack(f"<{len(ids)}f", *[float(i) for i in ids]))
print(f"{len(ids)} tokens -> {out_path}")
