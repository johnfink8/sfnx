"""Preparing a follow-up turn, from the converted request to the engine's id text: Service.encode_prompt and the Rust
prompt path, on the same conversations (many short tool turns, all but the last exchange seen before).  CPU only.

  python rust/bench.py PACK      # from the checkout, with sfnx_prompt importable
"""
import json
import random
import statistics as st
import sys
import threading
import time

from check import ROOT, python_side, rust_side
from front import frontend

SIZES = ((40, 30_000), (200, 150_000), (800, 600_000), (1900, 1_300_000))     # messages, characters


def conversation(src, n_msgs, chars, quote):
    r = random.Random(3)
    per = chars // (n_msgs // 2)
    ms = [{"role": "system", "content": "You are a desktop assistant. " * 150},
          {"role": "user", "content": "Tidy my notes." + (" It printed </think> once." if quote else "")}]
    while len(ms) < n_msgs:
        i, o = len(ms), r.randrange(len(src) - 2 * per)
        ms.append({"role": "assistant", "content": "", "tool_calls": [{"id": f"c{i:08d}", "type": "function", "function": {
            "name": "tool_1", "arguments": json.dumps({"path": f"/n/{i}", "n": i})}}]})
        ms.append({"role": "tool", "tool_call_id": f"c{i:08d}", "content": src[o:o + r.randrange(per // 2, 3 * per // 2)]})
    tools = [{"type": "function", "function": {"name": f"tool_{k}", "description": "Does a thing. " * 20, "parameters": {
        "type": "object", "properties": {"path": {"type": "string"}, "n": {"type": "integer"}}}}} for k in range(12)]
    return ms, tools


def longest_stall(work):
    """The longest another Python thread waits while work() runs, in ms."""
    gaps, stop = [], threading.Event()

    def tick():
        last = time.perf_counter()
        while not stop.is_set():
            time.sleep(0.0005)
            now = time.perf_counter()
            gaps.append(now - last)
            last = now
    t = threading.Thread(target=tick)
    t.start()
    time.sleep(0.02)
    gaps.clear()
    work()
    stop.set()
    t.join()
    return 1e3 * max(gaps, default=0)


def main():
    pack = sys.argv[1]
    svc = python_side(pack)
    rs = rust_side(svc, pack)
    src = "\n".join(p.read_text() for p in sorted((ROOT / "front").glob("*.py")) if not p.name.startswith("test"))
    for t in svc.literals:
        src = src.replace(t, "TAG")

    def py_line(m, t, kw):
        ids = svc.encode_prompt(m, t, kw)
        return len(ids), ",".join(str(int(x)) for x in ids).encode()

    def rs_line(m, t, kw):
        return rs.encode_line(m, svc.profile.tools(t), svc.profile.kwargs(kw))

    print(f"{pack}: median ms per follow-up turn (first turn in brackets); stall = longest wait of another Python thread")
    for n, chars in SIZES:
        for quote in (False, True):
            ms, tools = conversation(src, n, chars, quote)
            turns = []
            for i in range(6):
                ms = ms + [{"role": "assistant", "content": f"Did step {i}."}, {"role": "user", "content": f"Now step {i}."}]
                turns.append(frontend.openai_to_messages({"messages": ms, "tools": tools}))
            svc.prompts.entries = []
            rs.forget_all()
            took, lines = {}, {}
            for name, f in (("python", py_line), ("rust", rs_line)):
                xs, lines[name] = [], []
                for req in turns[:-1]:
                    a = time.perf_counter()
                    lines[name].append(f(*req))
                    xs.append(1e3 * (time.perf_counter() - a))
                took[name] = (st.median(xs[1:]), xs[0], longest_stall(lambda: f(*turns[-1])))
            assert lines["python"] == lines["rust"], "the ids differ"
            m, t, kw = turns[-1]
            steps = [rs.encode_prompt(m, svc.profile.tools(t), svc.profile.kwargs(kw))[1] for _ in range(5)]
            p, r = took["python"], took["rust"]
            print(f"  {n:5d} msgs {lines['rust'][-1][0]:7,d} tokens {'quoted' if quote else '      '} | python {p[0]:7.1f} ({p[1]:6.0f}) stall {p[2]:6.1f}"
                  f" | rust {r[0]:6.1f} ({r[1]:5.0f}) stall {r[2]:5.1f} | {p[0] / r[0]:5.0f}x | rust steps: "
                  + " ".join(f"{k} {st.median(x):.1f}" for k, x in zip(("read", "tags", "template", "restore", "tokens"), zip(*steps))), flush=True)


if __name__ == "__main__":
    main()
