#!/usr/bin/env python3
"""A picture encoder without a model: it speaks sfnx-vision's protocol, and an image's embeddings are made from its
bytes. Bytes that hold BADPIC cannot be read; DIEPIC ends the process; SLOWPIC takes a second."""
import hashlib
import sys
import time
from pathlib import Path

print("READY 16", flush=True)
for line in sys.stdin:
    if line.strip() == "QUIT":
        break
    _, image, out = line.split()
    data = Path(image).read_bytes()
    if b"DIEPIC" in data:
        sys.exit(3)
    if b"SLOWPIC" in data:
        time.sleep(1)
    if b"BADPIC" in data:
        print(f"ERR cannot read the image {image}", flush=True)
        continue
    h = hashlib.sha256(data).digest()
    rows = 5 + h[0] % 20
    Path(out).write_bytes(h * 2 * rows)
    print(f"OK {rows} {rows} 1 3", flush=True)
