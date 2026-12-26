"""The Rust picture reader against Vision.normalize (Pillow): the same pictures pass through, are converted to the same
pixels, or are refused. Then mutated files, for panics and for files only one side takes.

  cargo build --release --example vision && python check_vision.py [pictures] [mutants] [seed]
"""
import base64
import collections
import io
import json
import random
import struct
import subprocess
import sys
import tempfile
import types
import warnings
import zlib
from pathlib import Path

import PIL
from PIL import Image, ImageFilter

ROOT = Path(__file__).resolve().parent.parent
sys.path[:0] = [str(ROOT), str(ROOT / "front"), str(ROOT / "front/vendor")]
if sys.platform != "linux":            # front/lifeline.py needs Linux's prctl; nothing here starts a process
    sys.modules["front.lifeline"] = types.ModuleType("front.lifeline")
    sys.modules["front.lifeline"].popen = None
from front.server import Vision  # noqa: E402

warnings.simplefilter("ignore")
LOSSY = 2                              # levels a lossy decoder may differ by


class Rust:
    def __init__(self, tmp):
        self.tmp, self.peak = Path(tmp), 0
        self.proc = subprocess.Popen([str(ROOT / "rust/target/release/examples/vision")], stdin=subprocess.PIPE,
                                     stdout=subprocess.PIPE, text=True)

    def ask(self, **question):
        self.proc.stdin.write(json.dumps(question) + "\n")
        self.proc.stdin.flush()
        line = self.proc.stdout.readline()
        assert line, f"the Rust reader ended on {question}"
        return json.loads(line)

    def normalize(self, data):
        (self.tmp / "in").write_bytes(data)
        r = self.ask(path=str(self.tmp / "in"), out=str(self.tmp / "out"))
        if r["peak"] > self.peak + 200:
            print(f"  memory: {self.peak} -> {r['peak']} MiB on {len(data)} bytes {data[:4]}, {[k for k in r if k != 'peak']}")
            if len(sys.argv) > 4:
                Path(sys.argv[4], f"mem-{r['peak']}").write_bytes(data)
        self.peak = max(self.peak, r["peak"])
        return ("same", data) if "same" in r else ("converted", (self.tmp / "out").read_bytes()) if "converted" in r else ("refused", r["error"])


def python(data):
    try:
        out = Vision.normalize(data)
    except (ValueError, OSError, MemoryError) as e:
        return "refused", str(e)
    return ("same", data) if out is data else ("converted", out)


def picture(rng, size, mode):
    """Noise, a smooth ramp, or hard edges."""
    w, h = size
    kind = rng.random()
    if kind < .3:
        im = Image.frombytes("RGBA", size, rng.randbytes(w * h * 4))
    elif kind < .7:
        im = Image.frombytes("RGBA", (4, 4), rng.randbytes(64)).resize(size, Image.Resampling.BICUBIC)
    else:
        im = Image.frombytes("RGBA", (5, 5), rng.randbytes(100)).resize(size, Image.Resampling.NEAREST)
        im = im.filter(ImageFilter.SMOOTH) if rng.random() < .5 else im
    if mode in ("RGBA", "LA"):
        return im if mode == "RGBA" else Image.merge("LA", (im.getchannel(0), im.getchannel(3)))
    return im.convert("RGB").convert(mode)


def saved(im, **kw):
    out = io.BytesIO()
    im.save(out, **kw)
    return out.getvalue()


def exif(turn):
    e = Image.Exif()
    e[0x0112] = turn
    e[0x010F] = "a camera"
    return e


def size_of(rng):
    return rng.choice([(1, 1), (1, 9), (17, 1), (2, 3), (15, 16), (33, 47), (64, 31), (101, 77), (rng.randrange(1, 260), rng.randrange(1, 200))])


def jpeg(rng):
    mode = rng.choice(["RGB", "RGB", "RGB", "L", "CMYK"])
    kw = {"quality": rng.choice([20, 60, 75, 90, 100]), "progressive": rng.random() < .3, "exif": exif(rng.randrange(1, 10))}
    if mode == "RGB":
        kw["subsampling"] = rng.choice([0, 1, 2, "4:1:1"])
        kw["keep_rgb"] = kw["subsampling"] == 0 and rng.random() < .3
    if rng.random() < .3:
        kw["restart_marker_blocks"] = rng.randrange(1, 9)
    try:
        data = saved(picture(rng, size_of(rng), mode), format="JPEG", **kw)
    except OSError:                                # Pillow's buffer is too small for some tiny noisy pictures
        return jpeg(rng)
    if rng.random() < .1 and mode == "RGB":        # without its JFIF marker
        data = data[:2] + data[4 + struct.unpack(">H", data[4:6])[0]:]
    return f"jpeg {mode}", data


XMP = b'<x:xmpmeta xmlns:x="adobe:ns:meta/"><rdf:Description tiff:Orientation="%d"/></x:xmpmeta>'


def webp(rng):
    mode, lossless = rng.choice(["RGB", "RGBA"]), rng.random() < .5
    kw = {"lossless": lossless, "quality": rng.choice([10, 50, 80, 100]), "method": rng.randrange(5), "exact": rng.random() < .5}
    if rng.random() < .5:
        kw["exif"] = exif(rng.randrange(1, 9))
    elif rng.random() < .3:
        kw["xmp"] = XMP % rng.randrange(1, 9)
    size, more = size_of(rng), ""
    if rng.random() < .15:
        kw |= {"save_all": True, "append_images": [picture(rng, size, mode)], "duration": 40, "background": (9, 80, 200, rng.choice([0, 255]))}
        more = " animated"
    return f"webp {'lossless' if lossless else 'lossy'} {mode}{more}", saved(picture(rng, size, mode), format="WEBP", **kw)


def tiff(rng):
    mode = rng.choice(["1", "L", "P", "RGB", "RGBA", "LA", "CMYK", "I;16", "I", "F"])
    how = rng.choice(["raw", "tiff_lzw", "tiff_adobe_deflate", "tiff_deflate", "packbits", "jpeg", "group4"])
    if how == "group4":
        mode = "1"
    if how == "jpeg":
        mode = rng.choice(["L", "RGB", "CMYK"])
    size = size_of(rng)
    if mode in ("I;16", "I", "F"):
        n = size[0] * size[1]
        top = rng.choice([200, 300, 65535])
        raw = {"I;16": "H", "I": "i", "F": "f"}[mode]
        im = Image.frombytes(mode, size, struct.pack(f"<{n}{raw}", *(rng.randrange(top) if raw != "f" else rng.random() * 300 - 20 for _ in range(n))))
    else:
        im = picture(rng, size, mode)
    info = {}
    if how in ("tiff_lzw", "tiff_adobe_deflate") and mode not in ("1", "F") and rng.random() < .5:
        info[317] = 2
    if rng.random() < .3:
        info[278] = rng.choice([8, 16, 24])
    if rng.random() < .3:
        info[274] = rng.randrange(1, 9)
    kw = {"quality": 90} if how == "jpeg" else {}
    return f"tiff {mode} {how}", saved(im, format="TIFF", compression=how, tiffinfo=info, **kw)


def pack(e, tags, body):
    """A TIFF file from its tags; `body(offset)` gives the data and the tags that name its parts."""
    at = 8 + 2 + 12 * (len(tags) + 2) + 4
    extra = b""
    data, more = body(at + sum(len(v) * {3: 2, 4: 4}[k] for _, k, v in tags) + 4 * 2 * 4096)
    entries = []
    for tag, kind, values in sorted(tags + more):
        raw = struct.pack(f"{e}{len(values)}{'HI'[kind - 3]}", *values)
        if len(raw) > 4:
            raw, extra = struct.pack(e + "I", at + len(extra)), extra + raw
        entries.append(struct.pack(e + "HHI", tag, kind, len(values)) + raw.ljust(4, b"\0"))
    head = (b"II*\0" if e == "<" else b"MM\0*") + struct.pack(e + "I", 8) + struct.pack(e + "H", len(entries)) + b"".join(entries) + b"\0" * 4
    return (head + extra).ljust(at + sum(len(v) * {3: 2, 4: 4}[k] for _, k, v in tags) + 4 * 2 * 4096, b"\0") + data


# (photometric, bits, samples, extra samples, sample format), as TiffImagePlugin.OPEN_INFO lists them
LAYOUTS = [(0, 1, 1, (), 1), (1, 1, 1, (), 1), (0, 2, 1, (), 1), (1, 2, 1, (), 1), (0, 4, 1, (), 1), (1, 4, 1, (), 1), (0, 8, 1, (), 1),
           (1, 8, 1, (), 1), (1, 8, 1, (), 2), (1, 12, 1, (), 1), (0, 16, 1, (), 1), (1, 16, 1, (), 1), (1, 16, 1, (), 2), (1, 32, 1, (), 1), (1, 32, 1, (), 2),
           (0, 32, 1, (), 3), (1, 32, 1, (), 3), (1, 8, 2, (0,), 1), (1, 8, 2, (1,), 1), (1, 8, 2, (2,), 1), (2, 8, 3, (), 1), (2, 8, 4, (), 1), (2, 8, 4, (0,), 1),
           (2, 8, 5, (0, 0), 1), (2, 8, 6, (0, 0, 0), 1), (2, 8, 4, (1,), 1), (2, 8, 5, (1, 0), 1), (2, 8, 4, (2,), 1), (2, 8, 5, (2, 0), 1),
           (2, 8, 4, (999,), 1), (2, 16, 3, (), 1), (2, 16, 4, (), 1), (2, 16, 4, (0,), 1), (2, 16, 4, (1,), 1), (2, 16, 4, (2,), 1),
           (3, 1, 1, (), 1), (3, 2, 1, (), 1), (3, 4, 1, (), 1), (3, 8, 1, (), 1), (3, 8, 2, (0,), 1), (3, 8, 2, (2,), 1),
           (5, 8, 4, (), 1), (5, 8, 5, (0,), 1), (5, 16, 4, (), 1), (6, 8, 3, (), 1)]


def made_tiff(rng):
    """The layouts Pillow reads but does not write: tiles, planes, odd depths, both byte orders."""
    photo, bits, samples, extra, fmt = rng.choice(LAYOUTS)
    e, how = rng.choice("<>"), rng.choice([1, 1, 8])
    w, h = size_of(rng)
    tiled, planar = rng.random() < .3, samples > 1 and bits == 8 and photo == 2 and rng.random() < .3
    tw, th = (rng.choice([16, 32]), rng.choice([16, 48])) if tiled else (w, rng.choice([h, h, 7, 1]))
    turn, reverse = rng.randrange(1, 9) if rng.random() < .3 else None, how == 1 and rng.random() < .15
    inside = 1 if planar else samples
    row = (tw * bits * inside + 7) // 8
    parts = []
    for _ in range((samples if planar else 1) * -(-h // th) * -(-w // tw)):
        rows = th if tiled else min(th, h - len(parts) % -(-h // th) * th)
        raw = rng.randbytes(row * rows)
        if fmt == 3:
            raw = struct.pack(f"{e}{row // 4 * rows}f", *(rng.random() * 300 - 20 for _ in range(row // 4 * rows)))
        elif bits > 8 and photo < 2 and rng.random() < .7:
            raw = b"".join(rng.randrange(400).to_bytes(bits // 8, "little" if e == "<" else "big") for _ in range(row // (bits // 8) * rows)) if bits != 12 else raw
        parts.append(zlib.compress(raw) if how == 8 else raw)

    def body(at):
        offsets = [at + sum(map(len, parts[:i])) for i in range(len(parts))]
        return b"".join(parts), [(324 if tiled else 273, 4, offsets), (325 if tiled else 279, 4, [len(p) for p in parts])]
    tags = [(256, 4, [w]), (257, 4, [h]), (258, 3, [bits] * samples), (259, 3, [how]), (262, 3, [photo]), (277, 3, [samples]),
            (284, 3, [2 if planar else 1]), (339, 3, [fmt] * samples)]
    tags += [(322, 4, [tw]), (323, 4, [th])] if tiled else [(278, 4, [th])]
    tags += [(338, 3, list(extra))] if extra else []
    tags += [(320, 3, [rng.randrange(65536) for _ in range(3 << bits)])] if photo == 3 else []
    tags += [(530, 3, [1, 1])] if photo == 6 else []
    tags += [(274, 3, [turn])] if turn else []
    tags += [(266, 3, [2])] if reverse else []
    tags += [(317, 3, [2])] if how == 8 and bits in (8, 16) and rng.random() < .5 else []
    name = f"made {'<' if e == '<' else '>'} photo {photo} bits {bits} x{samples} {extra} fmt {fmt}{' planar' if planar else ''}" \
           f"{' tiled' if tiled else ''}{' reversed' if reverse else ''}{' deflate' if how == 8 else ''}"
    return name, pack(e, tags, body)


def passing(rng):
    im = picture(rng, size_of(rng), "RGB")
    kind = rng.randrange(6)
    if kind == 0:
        return "pass jpeg", saved(im, format="JPEG", exif=exif(rng.choice([0, 1])))
    if kind == 1:                                   # an orientation of another type than the usual one
        e = rng.choice("<>")
        typ, count, raw = rng.choice([(1, 1, b"\x06"), (2, 2, b"6\0"), (4, 1, struct.pack(e + "I", 6)), (3, 2, struct.pack(e + "HH", 6, 1)), (3, 0, b""),
                                      (3, 1, b""), (6, 1, b"\x01"), (7, 1, b"\x01"), (8, 1, struct.pack(e + "h", -6)), (9, 1, struct.pack(e + "i", 8)),
                                      (11, 1, struct.pack(e + "f", 6)), (11, 1, struct.pack(e + "f", 1)), (13, 1, struct.pack(e + "I", 3)), (99, 1, b"\6"),
                                      (5, 1, struct.pack(e + "I", 26)), (5, 1, struct.pack(e + "I", 2600))])
        block = (b"II*\0" if e == "<" else b"MM\0*") + struct.pack(e + "IH", 8, 1) + struct.pack(e + "HHI", 274, typ, count) + raw.ljust(4, b"\0") + b"\0" * 4
        block += struct.pack(e + "II", rng.choice([1, 6, 12]), rng.choice([0, 1, 2]))
        block = block[:rng.choice([len(block)] * 6 + [4, 9, 20])]
        return "jpeg odd exif", saved(im, format="JPEG", exif=b"Exif\0\0" * rng.choice([1, 1, 2]) + block)
    if kind == 2:
        packet = rng.choice([XMP, b"<tiff:Orientation>%d</tiff:Orientation>", b"tiff:Orientation='%d'"]) % rng.randrange(9)
        return "jpeg xmp", saved(im, format="JPEG", xmp=packet)
    return "pass " + ["PNG", "GIF", "BMP"][kind - 3], saved(im, format=["PNG", "GIF", "BMP"][kind - 3])


def misread(name):
    """What Pillow itself reads wrongly: byte-swapped words, a fill order it forgets, planes with a stride of 3/4."""
    return name.startswith("made") and (
        "made >" in name and "deflate" in name and ("fmt 2" in name and "bits 8" not in name or "bits 32" in name)
        or "planar" in name and ("reversed" in name or "x4 ()" in name))


def group(name):
    return name.split(" photo")[0]


def compare(name, data, rust, bad, stats):
    p, r = python(data), rust.normalize(data)
    if name.startswith("made") and (p[0], r[0]) == ("refused", "converted"):
        stats[("made TIFF", "Rust only")].append((0, 0))
        return
    if misread(name) and r[0] == "converted":
        stats[("made TIFF", "misread by Pillow")].append((0, 0))
        return
    if p[0] != r[0]:
        bad[f"{name}: python {p[0] if p[0] != 'refused' else p[1]}, rust {r[0] if r[0] != 'refused' else r[1]}"] += 1
        return
    if p[0] != "converted":
        stats[(group(name), p[0])].append((0, 0))
        return
    a, b = Image.open(io.BytesIO(p[1])), Image.open(io.BytesIO(r[1]))
    if a.size != b.size or b.mode != "RGB":
        bad[f"{name}: {a.size} {a.mode} against {b.size} {b.mode}"] += 1
        return
    x, y = a.tobytes(), b.tobytes()
    if x == y:
        most = mean = 0
    else:
        d = [abs(i - j) for i, j in zip(x, y)]
        most, mean = max(d), sum(d) / len(d)
    stats[(group(name), "converted")].append((most, mean))
    if most > (LOSSY if "jpeg" in name or "lossy" in name else "photo 6" in name):
        bad[f"{name}: off by {most}"] += 1


def data_url(rng, rust, bad):
    """Base64 as clients damage it: cut, broken over lines, of the URL alphabet, with padding in odd places."""
    text = list(base64.b64encode(rng.randbytes(rng.randrange(12))).decode())
    for _ in range(rng.choice([0, 0, 1, 2, 5])):
        at = rng.randrange(len(text) + 1)
        text[at:at + rng.randrange(2)] = rng.choice(["", "=", "==", "\n", " ", "-", "_", ",", "A", "/", "é", "%3D"])
    url = rng.choice(["data:image/png;base64,"] * 9 + ["data:"]) + "".join(text)
    try:
        want = Vision.load(url).hex()
    except ValueError:
        want = None
    if rust.ask(url=url).get("hex") != want:
        bad[f"{url!r}: python {want}"] += 1


def mutate(rng, data):
    data = bytearray(data)
    for _ in range(rng.choice([1, 1, 2, 5, 30])):
        k, at = rng.random(), rng.randrange(max(1, min(len(data), rng.choice([64, 400, 1 << 30]))))
        if k < .6 and data:
            data[at] = rng.choice([0, 1, 127, 128, 255, rng.randrange(256)])
        elif k < .7:
            data[at:at + 4] = struct.pack("<I", rng.choice([0, 1, 0x7fffffff, 0xffffffff, 1 << 16, 1 << 14]))
        elif k < .8:
            del data[at:]
        elif k < .9:
            del data[at:at + rng.randrange(1, 40)]
        else:
            data[at:at] = rng.randbytes(rng.randrange(1, 40))
    return bytes(data)


def main():
    pictures, mutants, seed = (int(a) if a else d for a, d in zip([*sys.argv[1:], "", "", ""], (3000, 6000, 1)))
    rng = random.Random(seed)
    print(f"Pillow {PIL.__version__}, seed {seed}")
    makers = [jpeg, webp, tiff, made_tiff, passing]
    with tempfile.TemporaryDirectory() as tmp:
        rust, bad, stats = Rust(tmp), collections.Counter(), collections.defaultdict(list)
        for i in range(pictures):
            compare(*makers[i % len(makers)](rng), rust, bad, stats)
        for _ in range(4 * pictures):
            data_url(rng, rust, bad)
        for (name, what), d in sorted(stats.items()):
            print(f"{len(d):5} {name:42} {what:18} most {max(m for m, _ in d)}, mean {sum(m for _, m in d) / len(d):.4f}")
        for name, n in bad.most_common(60):
            print(f"  DIFFERS {n} x {name}")
        both, split = collections.Counter(), collections.Counter()
        for i in range(mutants):
            name, data = makers[i % 4](rng)
            data = mutate(rng, data)
            p, r = python(data), rust.normalize(data)
            both[f"python {p[0]}, rust {r[0]}"] += 1
            if p[0] != r[0]:
                why = " ".join(w for w in (r if r[0] == "refused" else p)[1].split() if "0x" not in w)
                split[f"{group(name)}: python {p[0]}, rust {r[0]}: {why}"] += 1
        if mutants:
            print("mutated files:", dict(both))
            for why, n in split.most_common(25):
                print(f"{n:6} {why}")
        rust.proc.stdin.close()
        assert rust.proc.wait() == 0
        print(f"the Rust reader's peak: {rust.peak} MiB")
    print("OK" if not bad else f"{sum(bad.values())} pictures differ")
    return bool(bad)


if __name__ == "__main__":
    sys.exit(main())
