"""A GGUF's layout as text: its metadata (the values of tokenizer arrays, string and float arrays and multi-line strings
left out, their keys kept) and every tensor's name, type and shape, from the
header alone, so a file's first bytes are enough (`curl -r 0-67108863` of a shard on the Hub).

    python3 -I tools/gguf_layout.py SHARD [SHARD ...] > layout.txt

The metadata is the first shard's (a split model's later shards repeat only split.*); the tensors are every shard's.
Lines, sorted within each kind:
    kv KEY int|float|str|ints VALUE...
    kv KEY other                        (a key whose value is left out)
    t NAME TYPE NE0 [NE1 [NE2 [NE3]]]
src/nano_layout.hpp reads this back for tools/nano_contract_test.cpp, so a real file's layout checks without the file.
"""
import struct
import sys

TYPES = {0: "F32", 1: "F16", 2: "Q4_0", 3: "Q4_1", 6: "Q5_0", 7: "Q5_1", 8: "Q8_0", 9: "Q8_1", 10: "Q2_K", 11: "Q3_K",
         12: "Q4_K", 13: "Q5_K", 14: "Q6_K", 15: "Q8_K", 20: "IQ4_NL", 30: "BF16", 39: "MXFP4"}
SCALARS = {0: "<B", 1: "<b", 2: "<H", 3: "<h", 4: "<I", 5: "<i", 6: "<f", 7: "<?", 10: "<Q", 11: "<q", 12: "<d"}
SKIP = ("tokenizer.ggml.tokens", "tokenizer.ggml.merges", "tokenizer.ggml.token_type", "tokenizer.ggml.scores",
        "tokenizer.chat_template")


class Header:
    def __init__(self, path):
        self.f = open(path, "rb")
        self.path = path

    def read(self, n):
        b = self.f.read(n)
        if len(b) != n:
            raise SystemExit(f"gguf_layout: {self.path} ends inside its header: fetch more of it")
        return b

    def get(self, fmt):
        return struct.unpack(fmt, self.read(struct.calcsize(fmt)))[0]

    def string(self):
        return self.read(self.get("<Q")).decode("utf-8", "replace")

    def value(self, t):
        if t == 8:
            return "str", self.string()
        if t == 9:
            et, n = self.get("<I"), self.get("<Q")
            if et == 8:
                return "strs", [self.string() for _ in range(n)]
            if et not in SCALARS:
                raise SystemExit(f"gguf_layout: {self.path}: array of type {et}")
            fmt = SCALARS[et]
            vals = struct.unpack("<%d%s" % (n, fmt[1]), self.read(n * struct.calcsize(fmt)))
            return ("floats" if et in (6, 12) else "ints"), list(vals)
        if t not in SCALARS:
            raise SystemExit(f"gguf_layout: {self.path}: value of type {t}")
        v = self.get(SCALARS[t])
        return ("float" if t in (6, 12) else "int"), v


def layout(path):
    h = Header(path)
    if h.read(4) != b"GGUF":
        raise SystemExit(f"gguf_layout: {path} is not a GGUF")
    h.get("<I")
    n_t, n_kv = h.get("<Q"), h.get("<Q")
    kv = {}
    for _ in range(n_kv):
        k = h.string()
        kind, v = h.value(h.get("<I"))
        kv[k] = (kind, v)
    ts = []
    for _ in range(n_t):
        name = h.string()
        ne = [h.get("<Q") for _ in range(h.get("<I"))]
        t = h.get("<I")
        h.get("<Q")
        if t not in TYPES:
            raise SystemExit(f"gguf_layout: {path}: tensor {name} has type {t}, not one this tool names")
        ts.append((name, TYPES[t], ne))
    return kv, ts


def main(paths):
    if not paths:
        raise SystemExit(__doc__)
    kv, tensors = layout(paths[0])
    for p in paths[1:]:
        tensors += layout(p)[1]
    out = []
    for k in sorted(kv):
        kind, v = kv[k]
        if k.startswith("split."):
            continue
        if k in SKIP or kind in ("strs", "floats") or (kind == "str" and any(c in v for c in "\n\r")):
            out.append(f"kv {k} other")
        elif kind == "str":
            out.append(f"kv {k} str {v}")
        elif kind == "ints":
            out.append(f"kv {k} ints {' '.join(str(int(x)) for x in v)}")
        else:
            out.append(f"kv {k} {kind} {int(v) if kind == 'int' else repr(float(v))}")
    for name, t, ne in sorted(tensors):
        out.append(f"t {name} {t} {' '.join(map(str, ne))}")
    sys.stdout.write("\n".join(out) + "\n")


if __name__ == "__main__":
    main(sys.argv[1:])
