#!/usr/bin/env python3
"""tools/tekken_pack.py - a NemoChonk GGUF's tokenizer as a front pack.

The front reads data/tokenizer (vocab.json, merges.txt, token_type.json, tokenizer.json,
chat_template.jinja) through front/vendor/strata_tokenizer.py. NemoChonk's GGUF carries the same
pieces in metadata: gpt2 byte-level tokens, the 532,391 merges llama.cpp extracts from the tekken
vocab (conversion/base.py, _set_vocab_mistral), token types, and a chat template. This writes them
out, plus the `tekken-num3` pre-tokenizer the release uses.

    tools/tekken_pack.py MODEL-00001-of-00002.gguf OUTDIR

Reads only the metadata; the shard can be a partially downloaded file as long as the header is
there. No dependencies.
"""
import json
import struct
import sys
from pathlib import Path

# The release's tokenizer.json config.pattern (tekken v15, right-aligned digit groups of 3).
# front/vendor/strata_tokenizer.py has the qwen35/qwen4 patterns; this one is what a `tekken-num3`
# pack needs before the front can encode it.
TEKKEN_NUM3 = (
    r"[^\r\n\p{L}\p{N}]?[\p{Lu}\p{Lt}\p{Lm}\p{Lo}\p{M}]*[\p{Ll}\p{Lm}\p{Lo}\p{M}]+"
    r"|[^\r\n\p{L}\p{N}]?[\p{Lu}\p{Lt}\p{Lm}\p{Lo}\p{M}]+[\p{Ll}\p{Lm}\p{Lo}\p{M}]*"
    r"|\p{N}{1,3}(?=(?:\p{N}{3})*(?!\p{N}))|\p{N}{1,2}"
    r"| ?[^\s\p{L}\p{N}]+[\r\n/]*|\s*[\r\n]+|\s+(?!\S)|\s+"
)

SIZES = {0: 1, 1: 1, 2: 2, 3: 2, 4: 4, 5: 4, 6: 4, 7: 1, 10: 8, 11: 8, 12: 8}
FMTS = {0: "B", 1: "b", 2: "H", 3: "h", 4: "I", 5: "i", 6: "f", 7: "B", 10: "Q", 11: "q", 12: "d"}
WANT = {
    "tokenizer.ggml.tokens",
    "tokenizer.ggml.merges",
    "tokenizer.ggml.token_type",
    "tokenizer.ggml.scores",
    "tokenizer.chat_template",
    "tokenizer.ggml.bos_token_id",
    "tokenizer.ggml.eos_token_id",
    "tokenizer.ggml.unknown_token_id",
    "tokenizer.ggml.padding_token_id",
    "tokenizer.ggml.add_bos_token",
    "tokenizer.ggml.add_eos_token",
    "tokenizer.ggml.pre",
}


def read_metadata(path):
    f = open(path, "rb")
    magic, version, _, n_kv = struct.unpack("<IIQQ", f.read(24))
    if magic != 0x46554747 or version != 3:
        raise SystemExit(f"{path}: not a GGUF v3 file (magic {magic:#x}, version {version})")

    def string():
        (n,) = struct.unpack("<Q", f.read(8))
        return f.read(n).decode("utf-8", "replace")

    def value(t):
        if t == 8:
            return string()
        if t == 9:
            et, n = struct.unpack("<IQ", f.read(12))
            if et == 8:
                return [string() for _ in range(n)]
            vals = struct.unpack("<" + FMTS[et] * n, f.read(SIZES[et] * n))
            return list(vals)
        return struct.unpack("<" + FMTS[t], f.read(SIZES[t]))[0]

    out = {}
    for _ in range(n_kv):
        key = string()
        (t,) = struct.unpack("<I", f.read(4))
        out[key] = value(t)
    return out


def main():
    if len(sys.argv) != 3:
        sys.exit(__doc__)
    src, dst = Path(sys.argv[1]), Path(sys.argv[2])
    meta = read_metadata(src)
    missing = [k for k in WANT if k not in meta]
    if missing:
        raise SystemExit(f"{src}: missing {', '.join(missing)}")
    tokens = meta["tokenizer.ggml.tokens"]
    merges = meta["tokenizer.ggml.merges"]
    if len(tokens) != len(set(tokens)):
        raise SystemExit(f"{src}: duplicate tokens ({len(tokens)} entries, {len(set(tokens))} unique)")
    if not (len(tokens) > 0 and all(isinstance(m, str) and " " in m for m in merges[:8])):
        raise SystemExit(f"{src}: tokenizer.ggml.merges is not a list of 'left right' strings")
    dst.mkdir(parents=True, exist_ok=True)
    (dst / "vocab.json").write_text(json.dumps({t: i for i, t in enumerate(tokens)}, ensure_ascii=False))
    (dst / "merges.txt").write_text("\n".join(merges) + "\n")
    (dst / "token_type.json").write_text(json.dumps(meta["tokenizer.ggml.token_type"]))
    (dst / "chat_template.jinja").write_text(meta["tokenizer.chat_template"])
    special = {
        "tokenizer.ggml.eos_token_id": meta["tokenizer.ggml.eos_token_id"],
        "tokenizer.ggml.padding_token_id": meta["tokenizer.ggml.padding_token_id"],
        "tokenizer.ggml.bos_token_id": meta["tokenizer.ggml.bos_token_id"],
    }
    (dst / "tokenizer.json").write_text(json.dumps({
        "model": "gpt2",
        "pre": "tekken-num3",
        "ignore_merges": True,
        "vocab_size": len(tokens),
        "n_merges": len(merges),
        "special_ids": special,
        "add_bos_token": bool(meta["tokenizer.ggml.add_bos_token"]),
        "add_eos_token": bool(meta["tokenizer.ggml.add_eos_token"]),
        "pre_pattern": TEKKEN_NUM3,
        "pre_pattern_source": "tekken.json config.pattern (v15); llama.cpp LLAMA_VOCAB_PRE_TYPE_TEKKEN_NUM3",
    }, indent=1))
    print(f"{dst}: {len(tokens)} tokens, {len(merges)} merges, pre tekken-num3")


if __name__ == "__main__":
    main()
