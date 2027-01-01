#!/usr/bin/env python3
"""Regression: a prompt already live on one batch lane must not prefill again on another.

Run against a dedicated two-slot server (serve/sfnx-live-prefix.json, port 8095):
  python3 serve/live_prefix_test.py [BASE_URL] [ENGINE_LOG]
SFNX_API_KEY (or STRATA_API_KEY) when the server has one. The independent-conversation phase guards the normal
cold-read and own-lane reuse paths.
"""
import concurrent.futures
import json
import os
import random
import re
import sys
import time
import urllib.request
from pathlib import Path

import served

URL = sys.argv[1] if len(sys.argv) > 1 else "http://127.0.0.1:8095"
if not URL.endswith("/v1/chat/completions"):
    URL = URL.rstrip("/") + "/v1/chat/completions"
MODEL = served.model(URL)
LOG = Path(sys.argv[2] if len(sys.argv) > 2 else Path(__file__).with_name("sfnx-live-prefix.log"))
KEY = os.environ.get('SFNX_API_KEY') or os.environ.get('STRATA_API_KEY', '')
with open(LOG) as f:
    log_start = sum(1 for _ in f)
WORDS = ("analytic cobalt vector mosaic kernel oracle copper packet meadow cipher lattice flux binary neuron willow quartz "
         "ember circuit boreal tangent granite signal orchard vertex fractal sapphire delta harbor modular zigzag").split()


def text(tag, sentences=300):
    rng = random.Random(1000 + sum(map(ord, tag)))
    return ". ".join(f"{tag} {i} " + " ".join(rng.sample(WORDS, 6)) for i in range(sentences))


def post(prompt, max_tokens):
    body = json.dumps({
        "model": MODEL,
        "messages": [{"role": "user", "content": prompt}],
        "max_tokens": max_tokens,
        "temperature": 0,
        "reasoning_effort": "none",
    }).encode()
    headers = {"Content-Type": "application/json"}
    if KEY:
        headers["Authorization"] = "Bearer " + KEY
    req = urllib.request.Request(URL, data=body, headers=headers)
    t0 = time.monotonic()
    with urllib.request.urlopen(req, timeout=600) as r:
        data = json.loads(r.read())
    return data, round(time.monotonic() - t0, 3)


def parallel(prompts, max_tokens):
    with concurrent.futures.ThreadPoolExecutor(max_workers=2) as ex:
        fs = [ex.submit(post, p, max_tokens) for p in prompts]
        return [f.result() for f in fs]


def summarize(label, results):
    row = []
    for data, wall in results:
        u = data["usage"]
        row.append({"prompt": u["prompt_tokens"], "completion": u["completion_tokens"], "wall_s": wall})
    print(label + " " + json.dumps(row), flush=True)


same = text("SAME") + "\n\nWrite a dense technical note about local inference."
summarize("warm", [post(same, 1)])
identical = parallel([same, same], 64)
summarize("identical_concurrent", identical)
a = text("ALPHA") + "\n\nExplain alpha."
b = text("BRAVO") + "\n\nExplain bravo."
summarize("independent_cold", parallel([a, b], 8))
summarize("independent_second_turn", parallel([a, b], 8))

with open(LOG) as f:
    new_log = f.readlines()[log_start:]
admissions = []
cloned = [line.strip() for line in new_log if re.search(r"slot \d+ cloned \d+ tokens", line)]
for line in cloned:
    print("LOG " + line, flush=True)
for line in new_log:
    m = re.search(r"admitted: prompt (\d+) = (\d+) reused", line)
    if m:
        admissions.append((int(m.group(1)), int(m.group(2)), line.strip()))
        print("LOG " + line.strip(), flush=True)
failures = []
if not cloned:
    failures.append("no 'cloned' line: the second identical request did not clone the live lane")
answers = [(d["choices"][0]["message"].get("content"), d["choices"][0]["message"].get("reasoning_content")) for d, _ in identical]
if answers[0] != answers[1]:
    failures.append(f"the cloned lane's greedy answer differs from the donor lane's: {answers[0]!r} vs {answers[1]!r}")
if len(admissions) != 6:
    failures.append(f"expected 6 admissions, got {len(admissions)}")
else:
    if any(reused == 0 for _, reused, _ in admissions[:2]):
        failures.append("identical live prefix was not shared with the second lane")
    if any(reused == 0 for _, reused, _ in admissions[-2:]):
        failures.append("an independent conversation lost its own live prefix")
if failures:
    for failure in failures:
        print("FAIL " + failure, flush=True)
    sys.exit(1)
print("PASS", flush=True)
