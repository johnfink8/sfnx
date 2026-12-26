#!/usr/bin/env python3
"""The front end's tokenizer pack (data/tokenizer*/) from a model's GGUF metadata: vocab.json, merges.txt,
token_type.json, chat_template.jinja and tokenizer.json (the summary the front end reads the pre-tokenizer from).

    .venv/bin/python tools/tokenizer_pack.py GGUF_PY_DIR MODEL.gguf OUT_DIR

GGUF_PY_DIR is a llama.cpp checkout's gguf-py (llama.cpp/gguf-py). Only the metadata is read. Made for
Flash-Next it gives data/tokenizer byte for byte; the 35B's is data/tokenizer-35b. A pre-tokenizer the front end does
not implement (front/src/tokenizer.rs, Tokenizer::load) is refused here, not at the first request.
"""
import json
import sys
from pathlib import Path

# the pre-tokenizers the front end implements: what each splits on, and where llama.cpp defines it
PATTERN = {
    "qwen35": "(?:'[sS]|'[tT]|'[rR][eE]|'[vV][eE]|'[mM]|'[lL][lL]|'[dD])|[^\\r\\n\\p{L}\\p{N}]?[\\p{L}\\p{M}]+|\\p{N}| ?[^\\s\\p{L}\\p{M}\\p{N}]+[\\r\\n]*|\\s*[\\r\\n]+|\\s+(?!\\S)|\\s+",
    "qwen4": "(?:'[sS]|'[tT]|'[rR][eE]|'[vV][eE]|'[mM]|'[lL][lL]|'[dD])|[^\\r\\n\\p{L}\\p{N}]?[\\p{L}\\p{M}]+|\\p{N}| ?[^\\s\\p{L}\\p{M}\\p{N}]+[\\r\\n]*|\\s*[\\r\\n]+|\\s+(?!\\S)|\\s+",
    "tekken-num3": '[^\\r\\n\\p{L}\\p{N}]?[\\p{Lu}\\p{Lt}\\p{Lm}\\p{Lo}\\p{M}]*[\\p{Ll}\\p{Lm}\\p{Lo}\\p{M}]+|[^\\r\\n\\p{L}\\p{N}]?[\\p{Lu}\\p{Lt}\\p{Lm}\\p{Lo}\\p{M}]+[\\p{Ll}\\p{Lm}\\p{Lo}\\p{M}]*|\\p{N}{1,3}(?=(?:\\p{N}{3})*(?!\\p{N}))|\\p{N}{1,2}| ?[^\\s\\p{L}\\p{N}]+[\\r\\n/]*|\\s*[\\r\\n]+|\\s+(?!\\S)|\\s+',
}
PRE_SOURCE = {
    "qwen35": ".ref/llama.cpp src/llama-vocab.cpp L396 (LLAMA_VOCAB_PRE_TYPE_QWEN35)",
    "qwen4": "llama.cpp a274a3948 src/llama-vocab.cpp (\"qwen4\": LLAMA_VOCAB_PRE_TYPE_QWEN35 with ignore_merges)",
    "tekken-num3": "the model's tokenizer.json tekken pattern (quoted at llama.cpp src/llama-vocab.cpp LLAMA_VOCAB_PRE_TYPE_TEKKEN) "
                   "with LLAMA_VOCAB_PRE_TYPE_TEKKEN_NUM3's three-digit groups",
}


def main() -> int:
    if len(sys.argv) != 4:
        print(__doc__, file=sys.stderr)
        return 2
    sys.path.insert(0, sys.argv[1])
    import gguf  # noqa: E402  (from the given checkout)

    r = gguf.GGUFReader(sys.argv[2])
    f = r.fields

    def strs(k):
        return [bytes(f[k].parts[i]).decode("utf-8") for i in f[k].data]

    def one(k):
        if k not in f:
            return None
        fld = f[k]
        if fld.types[0] == gguf.GGUFValueType.STRING:
            return bytes(fld.parts[fld.data[0]]).decode("utf-8")
        return fld.parts[fld.data[0]].tolist()[0]

    model, pre = one("tokenizer.ggml.model"), one("tokenizer.ggml.pre")
    if model != "gpt2":
        raise SystemExit(f"tokenizer_pack: tokenizer.ggml.model is {model!r}; the front end reads byte-level BPE (gpt2) only")
    if pre not in PATTERN:
        raise SystemExit(f"tokenizer_pack: pre-tokenizer {pre!r} is not one the front end implements ({sorted(PATTERN)})")
    tokens = strs("tokenizer.ggml.tokens")
    merges = strs("tokenizer.ggml.merges")
    types = [int(f["tokenizer.ggml.token_type"].parts[i][0]) for i in f["tokenizer.ggml.token_type"].data]
    if len(types) != len(tokens):
        raise SystemExit(f"tokenizer_pack: {len(tokens)} tokens but {len(types)} token types")
    template = one("tokenizer.chat_template")
    if template is None:
        raise SystemExit("tokenizer_pack: the GGUF has no tokenizer.chat_template")
    special = {}
    for k in ("tokenizer.ggml.eos_token_id", "tokenizer.ggml.padding_token_id", "tokenizer.ggml.bos_token_id"):
        v = one(k)
        if v is not None:
            special[k] = v
    add_bos = one("tokenizer.ggml.add_bos_token")
    summary = {
        "model": model,
        "pre": pre,
        "vocab_size": len(tokens),
        "n_merges": len(merges),
        "special_ids": special,
        "add_bos_token": bool(add_bos),
        "pre_pattern": PATTERN[pre],
        "pre_pattern_source": PRE_SOURCE[pre],
    }
    out = Path(sys.argv[3])
    out.mkdir(parents=True, exist_ok=True)
    (out / "vocab.json").write_text(json.dumps({t: i for i, t in enumerate(tokens)}, ensure_ascii=False), encoding="utf-8")
    (out / "merges.txt").write_text("\n".join(merges), encoding="utf-8")
    (out / "token_type.json").write_text(json.dumps(types), encoding="utf-8")
    (out / "chat_template.jinja").write_text(template, encoding="utf-8")
    (out / "tokenizer.json").write_text(json.dumps(summary, indent=1, ensure_ascii=False), encoding="utf-8")
    print(f"tokenizer_pack: {out}: {len(tokens)} tokens, {len(merges)} merges, pre {pre}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
