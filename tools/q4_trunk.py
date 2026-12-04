#!/usr/bin/env python3
"""tools/q4_trunk.py — a trunk-view GGUF for Qwen4-35B-A3B, for sfnx's fnx loader.

The official ggml-org file (3 shards) is llama.cpp's layout: merged tensors
(`attn_qkv_gate`, `ssm_beta_alpha`, `hc_*_down_inject`) and the six `ple_*` tensors
without a layer prefix. sfnx's loader reads the unmerged Flash-Next names and asks for
the PLE tensors under their layer (`blk.<PLE_LAYER>.ple_*`). This tool writes one
single-shard GGUF that is exactly that:

  * the merged tensors are split along the output dimension (GGUF ne1) in llama.cpp's
    order (src/models/qwen4exp.cpp create_merged): qkv then gate, beta then alpha,
    down then inject. A quantized row is self-contained (Q8_0 blocks along ne0), so
    the parts are byte-exact slices of the source rows, not a re-quantization.
  * the six global `ple_*.weight` are renamed to `blk.1.ple_*.weight` (the GGUF's own
    `qwen4exp.ple.layers` is [1]); `per_layer_token_embd.weight` is KEPT — sfnx reads
    the PLE table inline from --native (Strata reads it from the original via --ple-gguf).
  * `split.*` keys are dropped (the output is one shard); `blk.<trunk>.*` (an in-file
    MTP block, absent from this file) would be left out.

Adapted from Strata's terminal/tools/qwen4_split_gguf.py (alesha-pro/Strata @ qwen4-opt).

    python3 tools/q4_trunk.py [src-dir]  # src-dir = the 3-shard GGUF dir
                                          # (needs strata-gguf-py importable; STRATA_GGUF_PY=path)
"""
from __future__ import annotations

import os
import sys
import time
from pathlib import Path

_gguf_py = os.environ.get("STRATA_GGUF_PY", "")
if _gguf_py:
    sys.path.insert(0, _gguf_py)
import numpy as np  # noqa: E402
try:
    import gguf  # noqa: E402
except ImportError:
    raise SystemExit("cannot import gguf: use Strata's engine/third_party/strata-gguf-py "
                     "(pip-install it, or set STRATA_GGUF_PY=/path/to/strata-gguf-py)")

SRC = Path(sys.argv[1]) if len(sys.argv) > 1 else Path("Qwen4-35B-A3B-GGUF")
SHARDS = [SRC / f"Qwen4-35B-A3B-Q8_0-{i:05d}-of-00003.gguf" for i in (1, 2, 3)]
OUT = SRC / "Qwen4-35B-A3B-trunk40.gguf"


def main() -> int:
    r1 = gguf.GGUFReader(str(SHARDS[0]))
    meta = {k: f.contents() for k, f in r1.fields.items() if not k.startswith("GGUF.")}
    if meta.get("general.architecture") != "qwen4exp":
        print(f"not a qwen4exp file: {meta.get('general.architecture')!r}")
        return 1
    p = "qwen4exp."
    block_count = int(meta[p + "block_count"])
    n_mtp = int(meta.get(p + "nextn_predict_layers", 0) or 0)
    trunk = block_count - n_mtp
    state = int(meta[p + "ssm.state_size"])
    group = int(meta[p + "ssm.group_count"])
    inner = int(meta[p + "ssm.inner_size"])
    hc = int(meta[p + "hyper_connection.count"])
    lr = int(meta[p + "hyper_connection.low_rank"])
    qkv_w = 2 * state * group + inner   # 8192: q, k and v channels plus the gate's inner width
    gate_w = inner                      # 4096
    beta_w = inner // state             # 32
    print(f"block_count={block_count} nextn={n_mtp} trunk={trunk} "
          f"qkv_w={qkv_w} gate_w={gate_w} beta_w={beta_w} lr={lr} hc={hc}", flush=True)

    splits: dict[str, list[tuple[str, int, int]]] = {}
    for l in range(trunk):
        b = f"blk.{l}."
        splits[b + "attn_qkv_gate.weight"] = [
            (b + "attn_qkv.weight", 0, qkv_w),
            (b + "attn_gate.weight", qkv_w, qkv_w + gate_w),
        ]
        splits[b + "ssm_beta_alpha.weight"] = [
            (b + "ssm_beta.weight", 0, beta_w),
            (b + "ssm_alpha.weight", beta_w, 2 * beta_w),
        ]
        splits[b + "hc_attn_down_inject.weight"] = [
            (b + "hc_attn_down.weight", 0, lr),
            (b + "hc_attn_inject.weight", lr, lr + hc),
        ]
        splits[b + "hc_ffn_down_inject.weight"] = [
            (b + "hc_ffn_down.weight", 0, lr),
            (b + "hc_ffn_inject.weight", lr, lr + hc),
        ]
    renames = {f"ple_{s}.weight": f"blk.1.ple_{s}.weight"
               for s in ("key", "value", "norm_key", "norm_query", "norm_conv", "conv1d")}
    drop_prefix = f"blk.{trunk}."

    w = gguf.GGUFWriter(str(OUT), arch="qwen4exp")
    w.data_alignment = r1.alignment
    for key, f in r1.fields.items():
        # one shard out: split.* would make the loader look for shards beside it; nextn is not in this file
        if key.startswith("GGUF.") or key == "general.architecture" or key.startswith("split.") \
                or key == p + "nextn_predict_layers":
            continue
        vtype = gguf.GGUFValueType(f.types[0])
        subtype = gguf.GGUFValueType(f.types[1]) if len(f.types) > 1 else None
        val = f.contents()
        if key in (p + "attention.compress_ratios", p + "attention.recurrent_layers"):
            val = list(val)[:trunk]
        w.add_key_value(key, val, vtype, subtype)

    t0 = time.time()
    written = 0
    for i, path in enumerate(SHARDS):
        r = r1 if i == 0 else gguf.GGUFReader(str(path))
        for t in r.tensors:
            name = t.name
            if name.startswith(drop_prefix):
                continue
            if name in renames:
                name = renames[name]
            if name in splits:
                row_bytes = int(t.data.shape[-1])
                if t.data.nbytes != int(t.shape[1]) * row_bytes:
                    print(f"{t.name}: {t.data.nbytes} bytes != {t.shape[1]} rows of {row_bytes}")
                    return 1
                flat = np.asarray(t.data).reshape(-1)
                for tname, a, b in splits[name]:
                    if b > int(t.shape[1]):
                        print(f"{name}: split to row {b} but it has {t.shape[1]}")
                        return 1
                    part = np.ascontiguousarray(flat[a * row_bytes:b * row_bytes]).reshape(b - a, row_bytes)
                    w.add_tensor(tname, part, raw_dtype=t.tensor_type)
                    written += 1
            else:
                w.add_tensor(name, t.data, raw_dtype=t.tensor_type)
                written += 1
            if written % 128 == 0:
                print(f"{written} tensors ({time.time() - t0:.0f}s)", flush=True)
    w.write_header_to_file()
    w.write_kv_data_to_file()
    w.write_tensors_to_file()
    w.close()
    print(f"wrote {OUT}: {written} tensors in {time.time() - t0:.0f}s", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())