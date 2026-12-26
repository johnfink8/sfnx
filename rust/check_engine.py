"""The engine's pure parts against front/server.py's, on random input: a request's sampling keys, DONE and BDONE lines
(whole, cut and altered: the figures or the message), and the slot a prompt goes to.

  cargo build --example engine; python rust/check_engine.py [cases] [seed]
"""
import json
import random
import subprocess
import sys
import types
from dataclasses import astuple
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path[:0] = [str(ROOT), str(ROOT / "front"), str(ROOT / "front/vendor")]
if sys.platform != "linux":            # front/lifeline.py needs Linux's prctl; nothing here starts an engine
    sys.modules["front.lifeline"] = types.ModuleType("front.lifeline")
    sys.modules["front.lifeline"].popen = None

from front import server  # noqa: E402

KEYS = ["temperature", "top_p", "top_k", "min_p", "typical_p", "presence_penalty", "frequency_penalty", "repeat_penalty",
        "repetition_penalty", "penalty_last_n", "repeat_last_n", "seed", "other"]
NUMBERS = [0, 1, -1, 2, 63, 64, 65, 4096, 4097, 2**32, 2**63, 2**64 - 1, 2**64, -2**63, 0.0, -0.0, 1.0, 0.7, 0.95, 1e-7, 1e16,
           1e22, 1.5, -0.5, 5e-324, 1.7976931348623157e308, 3.0, 64.0, float("inf"), float("-inf"), float("nan")]
OTHER = [None, True, False, "0.7", "", [], {}, "1"]
WORDS = ["0", "7", "12", "007", "1.5", "0.0", "-1", "-0.0", "+3", "1e3", ".5", "5.", "nan", "inf", "x", "stop", "length", "cancel",
         "Stop", "'", "\"", "é", "\\", "DONE", "18446744073709551615"]


def line(r):
    kind = r.choice(["DONE", "BDONE"])
    n = lambda: str(r.randrange(10 ** r.randrange(1, 9)))  # noqa: E731
    ms = lambda: f"{r.random() * 10 ** r.randrange(6):.1f}"  # noqa: E731
    fin = r.choice(server.FINISHES)
    f = [n(), n(), ms(), ms(), fin, n(), n(), n()] if kind == "DONE" else [n(), n(), fin, ms(), n(), n(), n()]
    for _ in range(r.choice([0, 0, 1, 1, 2])):
        k = r.random()
        if k < .7:
            f[r.randrange(len(f))] = r.choice(WORDS)
        elif k < .85:
            del f[r.randrange(len(f))]
        else:
            f.insert(r.randrange(len(f) + 1), r.choice([*WORDS, "é" * 180, "x'" * 90]))
    return {"what": kind.lower(), "line": " ".join([kind, *f]) + r.choice(["", "\n", " \r\n"])}


def slots(r):
    turn, out = 99, []
    chats = [[r.randrange(6) if r.random() < .8 else turn for _ in range(r.randrange(1, 12))] for _ in range(3)]
    for i in range(r.randrange(1, 6)):
        held = r.choice(chats)[:r.randrange(13)] + [r.randrange(6) for _ in range(r.choice([0, 0, 2]))] if r.random() < .8 else []
        out.append({"busy": r.random() < .3, "held": held, "used": r.randrange(1, 9) if held or r.random() < .3 else 0})
    return {"what": "pick", "slots": out, "turn": turn, "prompt": r.choice(chats) + [r.randrange(6) for _ in range(r.randrange(5))]}


def case(r):
    k = r.randrange(3)
    if k == 0:
        some = r.sample(KEYS, r.randrange(len(KEYS)))
        value = lambda: r.choice(NUMBERS) if r.random() < .8 else r.choice(OTHER) if r.random() < .5 else r.random() * 3  # noqa: E731
        return {"what": "keys", "sampling": {k: value() for k in some}}
    return line(r) if k == 1 else slots(r)


def python_side(c):
    if c["what"] == "keys":
        return server.StrataEngine.sampling_keys(c["sampling"])
    if c["what"] in ("done", "bdone"):
        try:
            return list(astuple((server.EngineDone if c["what"] == "done" else server.BatchDone).parse(c["line"])))
        except ValueError as e:
            return str(e)
    e = server.StrataEngine.__new__(server.StrataEngine)
    e.batch, e.TURN_ID = len(c["slots"]), c["turn"]
    e.slot_busy = [s["busy"] for s in c["slots"]]
    e.slot_held = [s["held"] for s in c["slots"]]
    e.slot_used = [float(s["used"]) for s in c["slots"]]
    return e.pick_slot(c["prompt"])


def main():
    count, seed = (int(a) for a in (sys.argv[1:] + ["60000", "1"][len(sys.argv) - 1:]))
    r = random.Random(seed)
    cases = [case(r) for _ in range(count)]
    p = subprocess.run([ROOT / "rust/target/debug/examples/engine"], input="".join(json.dumps(c) + "\n" for c in cases),
                       capture_output=True, text=True, check=False)
    if p.returncode:
        sys.exit(p.stderr[-2000:])
    answers = [json.loads(x) for x in p.stdout.splitlines()]
    assert len(answers) == count
    bad = 0
    kinds = {}
    for c, a in zip(cases, answers):
        want = python_side(c)
        kinds[c["what"]] = kinds.get(c["what"], 0) + 1
        if json.dumps(a) != json.dumps(want):
            bad += 1
            if bad <= 10:
                print(json.dumps(c), "\n  python", repr(want), "\n  rust  ", repr(a))
    print(f"{count} cases {kinds}, {bad} differ")
    sys.exit(bool(bad))


main()
