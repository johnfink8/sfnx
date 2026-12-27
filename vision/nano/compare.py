"""Two picture encoders' embeddings of the same pictures: the relative L2 distance, and the least cosine of any row.

    vision/nano/compare.py MAX_TOKENS MMPROJ MODEL PICTURE... -- COMMAND... -- REFERENCE...

COMMAND and REFERENCE are encoders with their own flags (bin/sfnx-vision-nano --gpu, bin/sfnx-vision); each gets
--mmproj, --model and --max-tokens. Exits 1 when an encoder refuses a picture, gives another number of rows, or is
further than FAR from the reference (llama.cpp's CUDA encoder is 0.024 to 0.64 from its CPU one)."""
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np

FAR = 0.05


def encode(command, max_tokens, mmproj, model, pictures, out):
    lines = [f"ENC {Path(p).resolve()} {out / str(i)}\n" for i, p in enumerate(pictures)]
    args = [*command, "--mmproj", mmproj, "--model", model, "--max-tokens", max_tokens]
    got = subprocess.run(args, input="".join(lines) + "QUIT\n", stdout=subprocess.PIPE, text=True, check=True).stdout.splitlines()
    if not got or not got[0].startswith("READY") or len(got) != len(pictures) + 1:
        sys.exit(f"{command[0]}: {got}")
    for p, answer in zip(pictures, got[1:]):
        if not answer.startswith("OK "):
            sys.exit(f"{command[0]}: {p}: {answer}")
    return [float(a.split()[4]) for a in got[1:]]


def rows(path):
    magic, n, _, _, width = np.fromfile(path, dtype=np.int32, count=5)
    if magic != 0x31455653:
        sys.exit(f"{path}: not an encoder's file")
    return np.fromfile(path, dtype=np.float32, offset=20).reshape(n, width).astype(np.float64)


if sys.argv.count("--") != 2:
    sys.exit(__doc__)
one = sys.argv.index("--")
two = sys.argv.index("--", one + 1)
if one < 5:
    sys.exit(__doc__)
max_tokens, mmproj, model, *pictures = sys.argv[1:one]
far = 0
with tempfile.TemporaryDirectory() as d:
    dirs = [Path(d) / "a", Path(d) / "b"]
    for p in dirs:
        p.mkdir()
    ms = [encode(c, max_tokens, mmproj, model, pictures, p) for c, p in zip((sys.argv[one + 1 : two], sys.argv[two + 1 :]), dirs)]
    for i, p in enumerate(pictures):
        a, b = (rows(x / str(i)) for x in dirs)
        if a.shape != b.shape:
            sys.exit(f"{p}: {a.shape[0]} rows, the reference {b.shape[0]}")
        cos = (a * b).sum(1) / (np.linalg.norm(a, axis=1) * np.linalg.norm(b, axis=1))
        distance = np.linalg.norm(a - b) / np.linalg.norm(b)
        far += not distance <= FAR   # a nan is far
        print(f"{Path(p).name}: {len(a)} rows, {distance:.2e}, least cosine {cos.min():.4f}, {ms[0][i]:.0f} ms (the reference {ms[1][i]:.0f})")
if far:
    sys.exit(f"{far} of {len(pictures)} pictures further than {FAR} from the reference")
