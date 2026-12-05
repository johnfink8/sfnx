#!/usr/bin/env python3
"""The live-prefix clone under pool pressure: when the pages an admission reserved cannot hold a donor's whole
history at once, the clone must fall back to the normal read instead of failing the request (#28 review). Run
against serve/sfnx-live-prefix-pool.json (32k positions in the pool, 6 lanes, arena off, port 8097):

  python3 live_prefix_pool_test.py [BASE_URL] [ENGINE_LOG]

The shape: X0 (~190 tokens, max_tokens 1) lands in the first slot, calibrates the tokens-per-word ratio and holds
the one-page lane the engine deals the newcomer (best_slot takes the first idle lane on ties, and the front end
sends the newcomer to an empty slot). X1..X3 fill the pool (sized from the pool the server reported at load) and
stay idle on their lanes, holding their pages. A decodes a 1.1k-token prompt (max_tokens 6000); ~3000 tokens in,
while the donor's tail is still within the 4096 cap, B is sent: B's prompt is A's whole prompt plus its own tail,
so the shared prefix (>= 1024 tokens) and A's checkpoint inside it make A a valid donor, while A's full history
does not fit the pages B's admission reserved. B must answer. Before the fallback it died on "the K/V pool is
full" from load_state, and the front end retried the admission against the same, longer donor.

Sizes come from the server's own log (pool positions, context) and X0's prompt_tokens, so the test adapts to the
machine; when the pool is too large to fill within the context it skips (exit 0). It prints the actual token
counts, which is what to tune the constants with when a machine sits outside the window.
"""
import json
import os
import random
import re
import sys
import threading
import time
import urllib.request
from pathlib import Path

BASE = sys.argv[1] if len(sys.argv) > 1 else "http://127.0.0.1:8097/v1"
if BASE.endswith("/v1/chat/completions"):
    BASE = BASE[: -len("/chat/completions")]
elif not BASE.endswith("/v1"):
    BASE = BASE.rstrip("/") + "/v1"
ROOT = BASE.rsplit("/v1", 1)[0]
LOG = Path(sys.argv[2] if len(sys.argv) > 2 else Path(__file__).with_name("sfnx-live-prefix-pool.log"))
KEY = os.environ.get('SFNX_API_KEY') or os.environ.get('STRATA_API_KEY', '')
KVP_POS = 192   # positions per K/V page on the fnx path (src/kernels.hpp)
MAXT = 16       # tools/sfnx.cpp: rows per window, inside every admission's reservation
A_TOKENS, A_GEN_AT_B, A_MAX_NEW = 1100, 3000, 6000
B_EXTRA_TOKENS, B_MAX_NEW = 200, 8
X0_TOKENS = 190
MARGIN = 4      # pages of slack between B's reservation and the pool's free count at the clone
WORDS = ("analytic cobalt vector mosaic kernel oracle copper packet meadow cipher lattice flux binary neuron willow quartz "
         "ember circuit boreal tangent granite signal orchard vertex fractal sapphire delta harbor modular zigzag").split()
HEADERS = {"Content-Type": "application/json"}
if KEY:
    HEADERS["Authorization"] = "Bearer " + KEY


def pages_for(n):
    return n // KVP_POS + 1


def text(tag, words):
    rng = random.Random(1000 + sum(map(ord, tag)))
    return ". ".join(f"{tag} {i} " + " ".join(rng.sample(WORDS, 6)) for i in range(max(1, words // 9)))


def post(prompt, max_tokens, timeout=600):
    body = json.dumps({"model": "x", "messages": [{"role": "user", "content": prompt}], "max_tokens": max_tokens,
                       "temperature": 0, "chat_template_kwargs": {"enable_thinking": False}}).encode()
    req = urllib.request.Request(BASE + "/chat/completions", body, HEADERS)
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return json.loads(r.read())


def slots():
    req = urllib.request.Request(ROOT + "/metrics", dict(HEADERS))
    with urllib.request.urlopen(req, timeout=30) as r:
        m = json.loads(r.read())
    s = m.get("slots")
    if not isinstance(s, list):
        s = next((v for v in m.values() if isinstance(v, list) and v and isinstance(v[0], dict) and "state" in v[0]), [])
    return s


def main():
    log_text = LOG.read_text(errors="replace") if LOG.exists() else ""
    pools, ctxs = re.findall(r"(\d+) positions free", log_text), re.findall(r"context (\d+)", log_text)
    if not pools:
        print(f"FAIL: {LOG}: no 'positions free' in it: start the server with serve/sfnx-live-prefix-pool.json first")
        sys.exit(1)
    P, CTX = int(pools[-1]), int(ctxs[-1]) if ctxs else 0
    P_pages = P // KVP_POS
    log_start = log_text.count("\n")

    # X0: the one-page lane B is dealt, and the tokens-per-word calibration
    x0 = text("POOLX0", X0_TOKENS)
    d0 = post(x0, 1)
    ratio = d0["usage"]["prompt_tokens"] / len(x0.split())
    X0_pages = pages_for(d0["usage"]["prompt_tokens"])
    print(f"pool {P} positions ({P_pages} pages), context {CTX}, ratio {ratio:.2f} tokens/word, "
          f"X0 {d0['usage']['prompt_tokens']} tokens", flush=True)

    A_pages = pages_for(A_TOKENS + A_GEN_AT_B)
    need = pages_for(A_TOKENS + B_EXTRA_TOKENS + B_MAX_NEW + MAXT) + 2 - X0_pages
    X_pages = (P_pages - X0_pages - A_pages - need - MARGIN) // 3
    X_tokens = (X_pages - 1) * KVP_POS
    if X_pages < 4 or (CTX and X_tokens > CTX):
        print(f"SKIP: pool {P} positions with context {CTX} leaves no fill that puts the clone in its failing "
              f"window (the X lanes would need ~{X_tokens} tokens each)")
        sys.exit(0)

    for k in (1, 2, 3):
        d = post(text(f"POOLX{k}", round(X_tokens / ratio)), 1)
        print(f"X{k}: {d['usage']['prompt_tokens']} tokens", flush=True)
    a_text = text("POOLA", round(A_TOKENS / ratio))
    result = {}

    def run_a():
        try:
            result["a"] = post(a_text, A_MAX_NEW, timeout=1800)
        except Exception as e:  # noqa: BLE001 - reported below
            result["a_err"] = f"{type(e).__name__}: {e}"

    ta = threading.Thread(target=run_a, daemon=True)
    ta.start()
    t0 = time.time()
    triggered = False
    while time.time() - t0 < 900:
        dec = [s for s in slots() if s.get("state") == "decoding"]
        if dec and (dec[0].get("generated") or 0) >= A_GEN_AT_B:
            triggered = True
            break
        if "a" in result or "a_err" in result:
            break
        time.sleep(0.2)
    if not triggered:
        print(f"FAIL: A never reached {A_GEN_AT_B} generated tokens while decoding (it finished early or stalled)")
        sys.exit(1)
    b_prompt = a_text + "\n\n" + text("POOLB", round(B_EXTRA_TOKENS / ratio))
    t1 = time.time()
    ok = False
    try:
        db = post(b_prompt, B_MAX_NEW, timeout=300)
        u = db["usage"]
        ok = u["completion_tokens"] >= 1
        print(f"B: {u['prompt_tokens']} prompt tokens, {u['completion_tokens']} completion, "
              f"{round(time.time() - t1, 2)} s, finish={db['choices'][0].get('finish_reason')!r} -> "
              f"{'answered' if ok else 'EMPTY'}", flush=True)
    except Exception as e:  # noqa: BLE001
        print(f"B: FAILED after {round(time.time() - t1, 2)} s: {type(e).__name__}: {str(e)[:300]}", flush=True)
    with open(LOG, errors="replace") as f:
        for line in f.readlines()[log_start:]:
            if re.search(r"(cloned|reading normally|admitted: prompt)", line):
                print("LOG " + line.strip(), flush=True)
    ta.join(timeout=180)
    if "a_err" in result:
        print("NOTE: A itself failed:", result["a_err"])
        ok = False
    print("PASS" if ok else "FAIL", flush=True)
    sys.exit(0 if ok else 1)


main()
