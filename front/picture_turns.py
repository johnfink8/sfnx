"""Follow-up turns of a conversation with screenshots in it, timed against a running server: time to first token, and what
of it the engine says it spent. Needs Pillow.

  picture_turns.py URL [--pictures 10] [--turns 6] [--size 1512x982]"""
import argparse
import base64
import io
import json
import random
import statistics as st

from PIL import Image, ImageDraw
from replay import OPENAI_TOOL, call, own_model


def screenshot(seed, size):
    """Windows, lines of text and a noisy photo: about what a screenshot weighs as a PNG."""
    r = random.Random(seed)
    im = Image.new("RGB", size, (r.randrange(200, 255),) * 3)
    d = ImageDraw.Draw(im)
    for _ in range(6):
        x, y = r.randrange(size[0] - 300), r.randrange(size[1] - 200)
        d.rectangle([x, y, x + r.randrange(200, 700), y + r.randrange(150, 500)], fill=tuple(r.randrange(256) for _ in range(3)))
        for i in range(12):
            d.text((x + 8, y + 8 + 14 * i), " ".join(r.choice(["alpha", "beta", "gamma", "delta"]) for _ in range(12)), fill=(0, 0, 0))
    im.paste(Image.frombytes("RGB", (400, 300), r.randbytes(400 * 300 * 3)), (r.randrange(size[0] - 400), r.randrange(size[1] - 300)))
    out = io.BytesIO()
    im.save(out, "PNG")
    return "data:image/png;base64," + base64.b64encode(out.getvalue()).decode()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("url")
    ap.add_argument("--pictures", type=int, default=10)
    ap.add_argument("--turns", type=int, default=6)
    ap.add_argument("--size", default="1512x982")
    a = ap.parse_args()
    model = own_model(a.url)
    size, run = tuple(map(int, a.size.split("x"))), random.SystemRandom().randrange(1 << 30)
    ms = [{"role": "system", "content": f"You are a desktop assistant. Session {run}."}]
    for i in range(a.pictures):
        ms += [{"role": "user", "content": [{"type": "text", "text": f"Screen {i}"}, {"type": "image_url", "image_url": {"url": screenshot(run + i, size)}}]},
               {"role": "assistant", "content": "Seen."}]

    def turn(new):
        ms.extend(new)
        body = json.dumps({"model": model, "messages": ms, "tools": [OPENAI_TOOL], "max_tokens": 12, "stream": True, "temperature": 0,
                           "stream_options": {"include_usage": True}}).encode()
        status, _, raw, first, total = call(a.url, "POST", "/v1/chat/completions", body)
        assert status == 200, raw[:400]
        last = [json.loads(x[6:]) for x in raw.decode().split("\n") if x.startswith("data: {")][-1]
        ms.append({"role": "assistant", "content": "Done."})
        return 1e3 * (first if first is not None else total), (last.get("timings") or {}).get("prompt_ms"), last["usage"]["prompt_tokens"], len(body)

    def said(name, rows):
        print(f"{name}: first token {st.median(r[0] for r in rows):.0f} ms, of which the engine's read {st.median(r[1] or 0 for r in rows):.0f} ms "
              f"({rows[-1][2]:,} tokens, a body of {rows[-1][3] / 1e6:.1f} MB)")
    said(f"first read of {a.pictures} pictures", [turn([{"role": "user", "content": "Ready?"}])])
    said("follow-up, no new picture", [turn([{"role": "user", "content": f"Step {i}: one word."}]) for i in range(a.turns)])
    said("follow-up with a new picture", [turn([{"role": "user", "content": [
        {"type": "text", "text": f"Now {i}"}, {"type": "image_url", "image_url": {"url": screenshot(run + 1000 + i, size)}}]}]) for i in range(a.turns)])


main()
