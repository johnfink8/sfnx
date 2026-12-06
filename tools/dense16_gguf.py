"""A 16-bit-dense test GGUF from a quantized one: the matrices a 16-bit GGUF such as Unsloth's UD-Q8_K_XL stores as
BF16 (the hc reads', the mixers' projections, the shared expert, model.cpp's plan_16bit roles), the output head and
the draft layer's routed experts rewritten as BF16 (or F16), every other tensor and key copied. The values are the
source's dequantized, so the file is a model of its own: its references come from llama.cpp run on it (ref/fnx_logref).

    PYTHONPATH=llama.cpp-qwen4/gguf-py python tools/dense16_gguf.py SRC-00001-of-0000N.gguf OUT.gguf [bf16|f16]
"""

import re
import sys
from pathlib import Path

import numpy as np
from gguf import GGMLQuantizationType, GGUFReader, GGUFValueType, GGUFWriter, Keys
from gguf.quants import dequantize

ROLES = (
    "hc_attn_down.weight hc_attn_up.weight hc_attn_down_inject.weight hc_ffn_down.weight hc_ffn_up.weight "
    "hc_ffn_down_inject.weight attn_qkv_gate.weight attn_qkv.weight attn_gate.weight ssm_out.weight attn_q.weight "
    "attn_k.weight attn_v.weight attn_output.weight ffn_gate_shexp.weight ffn_up_shexp.weight ffn_down_shexp.weight"
).split()
HEAD = {"output.weight", "output_hc_down.weight", "output_hc_up.weight"}


def shards(first: Path) -> list[Path]:
    m = re.fullmatch(r"(.*)-00001-of-(\d{5})\.gguf", first.name)
    if not m:
        return [first]
    paths = [first.with_name(f"{m[1]}-{i:05d}-of-{m[2]}.gguf") for i in range(1, int(m[2]) + 1)]
    missing = [p for p in paths if not p.exists()]
    if missing:
        sys.exit(f"missing shards: {', '.join(map(str, missing))}")
    return paths


def rewrites(name: str, n_layer: int) -> bool:
    if name in HEAD:
        return True
    m = re.fullmatch(r"blk\.(\d+)\.(.+)", name)
    if not m:
        return False
    layer, role = int(m[1]), m[2]
    if layer >= n_layer:   # the draft layer: its routed experts (a UD-Q8_K_XL keeps them BF16)
        return role in ("ffn_gate_exps.weight", "ffn_up_exps.weight", "ffn_down_exps.weight")
    return role in ROLES


def to_bf16(f: np.ndarray) -> np.ndarray:
    if not np.isfinite(f).all():
        raise ValueError("a non-finite value")
    u = f.astype(np.float32).view(np.uint32)
    return ((u + 0x7FFF + ((u >> 16) & 1)) >> 16).astype(np.uint16)   # nearest, ties to even


def main() -> None:
    if len(sys.argv) not in (3, 4):
        sys.exit(__doc__)
    src, out = Path(sys.argv[1]), Path(sys.argv[2])
    kind = sys.argv[3] if len(sys.argv) == 4 else "bf16"
    if kind not in ("bf16", "f16"):
        sys.exit("the type: bf16 or f16")
    if out.exists():
        sys.exit(f"{out} exists")
    readers = [GGUFReader(p) for p in shards(src)]
    first = readers[0]
    arch = first.fields[Keys.General.ARCHITECTURE].contents()
    n_layer = int(first.fields[f"{arch}.block_count"].contents()) - int(first.fields[f"{arch}.nextn_predict_layers"].contents())
    writer = GGUFWriter(out, arch)
    for field in first.fields.values():
        if field.name == Keys.General.ARCHITECTURE or field.name.startswith("GGUF.") or field.name.startswith("split."):
            continue
        vtype = field.types[0]
        writer.add_key_value(field.name, field.contents(), vtype, sub_type=field.types[-1] if vtype == GGUFValueType.ARRAY else None)
    tensors = [t for r in readers for t in r.tensors]
    new_type = GGMLQuantizationType.BF16 if kind == "bf16" else GGMLQuantizationType.F16
    plan = []
    for t in tensors:
        if rewrites(t.name, n_layer):
            if t.tensor_type in (GGMLQuantizationType.BF16, GGMLQuantizationType.F16):
                sys.exit(f"{t.name} is 16-bit already")
            shape = tuple(int(x) for x in reversed(t.shape))   # rows first, ne0 last
            writer.add_tensor_info(t.name, shape, np.dtype(np.uint16), int(np.prod(shape)) * 2, new_type)
            plan.append((t, True))
        else:
            writer.add_tensor_info(t.name, t.data.shape, t.data.dtype, t.data.nbytes, t.tensor_type)
            plan.append((t, False))
    writer.write_header_to_file()
    writer.write_kv_data_to_file()
    writer.write_ti_data_to_file()
    n = 0
    for t, conv in plan:
        if not conv:
            writer.write_tensor_data(t.data)
            continue
        f = dequantize(t.data, t.tensor_type).reshape(tuple(int(x) for x in reversed(t.shape)))
        if kind == "f16":
            h = f.astype(np.float16)
            if not np.isfinite(h).all():
                raise ValueError(f"{t.name}: a value past F16's range")
            writer.write_tensor_data(h.view(np.uint16))
        else:
            writer.write_tensor_data(to_bf16(f))
        n += 1
    writer.close()
    print(f"{out}: {n} tensors as {kind}, {len(plan) - n} as they were")


if __name__ == "__main__":
    main()
