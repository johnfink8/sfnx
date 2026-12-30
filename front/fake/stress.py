"""Requests against each other, clients that leave, engines that crash or hang: a server on the fake engine must answer
every request that stays, give every slot back and mix no two replies.

  stress.py OUT_DIR --pack data/tokenizer-nano [--only WORD] [--seconds 10] -- SERVER ARGS..."""
import http.client
import json
import os
import random
import re
import signal
import subprocess
import sys
import threading
import time
import traceback
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from compare import CHAT, OPENAI_TOOL, Running, option  # noqa: E402

DEADLINE_S = 80
LONG = "long " * 9000
SLOW = " ".join(["word", "next"] * 200)


def body(marker, more="", **extra):
    return {"messages": [{"role": "user", "content": f"{more} @@{marker}@@"}], "temperature": 0, **extra}


class Client:
    """One request. `leave`: close the connection after so many seconds, or at the first text ("text")."""

    def __init__(self, server, req, leave=None, path=CHAT):
        self.t0, self.first, self.text, self.error, self.status, self.left = time.monotonic(), None, "", None, None, False
        self.conn = http.client.HTTPConnection("127.0.0.1", server.port, timeout=60)
        self.finish, self.pings = None, 0
        try:
            self.conn.request("POST", path, json.dumps({**req, "stream": True}), {"Content-Type": "application/json"})
            if isinstance(leave, (int, float)):
                time.sleep(leave)
                self.quit()
                return
            r = self.conn.getresponse()
            self.status = r.status
            if r.status != 200:
                self.error = r.read().decode()
                return
            for line in r:
                if line.startswith(b":"):
                    self.pings += 1
                if not line.startswith(b"data: {"):
                    continue
                d = json.loads(line[6:])
                if "error" in d:
                    self.error = d["error"]["message"]
                    continue
                for c in d.get("choices", []):
                    self.finish = c.get("finish_reason") or self.finish
                    t = c["delta"].get("content") or ""
                    self.text += t
                    if (t or c["delta"].get("reasoning_content")) and self.first is None:
                        self.first = time.monotonic() - self.t0
                        if leave == "text":
                            self.quit()
                            return
        finally:
            self.took = time.monotonic() - self.t0
            self.conn.close()

    def quit(self):
        self.left = True
        if self.conn.sock:
            self.conn.sock.close()


def get(server, path):
    c = http.client.HTTPConnection("127.0.0.1", server.port, timeout=30)
    c.request("GET", path)
    return json.loads(c.getresponse().read())


def together(server, *requests, gap=0.0):
    """Requests started `gap` seconds apart: [Client]."""
    with ThreadPoolExecutor(len(requests)) as pool:
        out = []
        for r in requests:
            out.append(pool.submit(lambda r=r: r() if callable(r) else Client(server, r)))
            time.sleep(gap)
        return [f.result(90) for f in out]


def quiet(server, within=5.0):
    """Nothing is running or queued any more, and no slot is held."""
    end = time.monotonic() + within
    while True:
        live = get(server, "/metrics")["live"]
        busy = [s for s in live.get("slots", []) if s["state"] != "idle"]
        if live["state"] in ("idle", "stopped") and not live["queued"] and not busy and not live.get("running") and not live.get("waiting"):
            return
        assert time.monotonic() < end, f"still busy: {json.dumps(live)[:900]}"
        time.sleep(0.05)


def answers(c, want):
    assert c.error is None and c.status == 200, (c.status, c.error)
    assert c.text == want, (c.text[:200], want[:200])


def echo(word, n=20):
    return " ".join([word] * n)


def yields_to_short(s):
    long, short = together(s, body("slow-read", LONG), body("plain"), gap=0.4)
    answers(long, "It was long.")
    answers(short, "Red, yellow and blue.")
    assert short.took < long.took - 1, (short.took, long.took)
    assert any(x.get("signal") == "BYIELD" for x in s.asked(all=True)), "no BYIELD"
    quiet(s)


def yields_beside_a_slot(s):
    bg, long, short = together(s, body("slow"), body("slow-read", LONG), body("plain"), gap=0.4)
    answers(bg, SLOW)
    answers(long, "It was long.")
    answers(short, "Red, yellow and blue.")
    assert short.took < long.took - 0.5, (short.took, long.took)
    quiet(s)


def long_long_short(s):
    for c, want in zip(together(s, body("slow-read", LONG), body("slow-read", LONG + "x"), body("plain"), gap=0.25),
                       ["It was long.", "It was long.", "Red, yellow and blue."]):
        answers(c, want)
    quiet(s)


def many_share_the_slots(s):
    words = [f"w{i}q" for i in range(24)]
    for c, w in zip(together(s, *[body(f"echo-{w}") for w in words]), words):
        answers(c, echo(w))
    quiet(s)


def a_slot_refused(s):
    bg, late = together(s, body("slow"), body("refused-slot"), gap=0.3)
    answers(bg, SLOW)
    answers(late, "I got a slot.")
    quiet(s)


def a_stop_after_a_call(s):
    """A backtick in a call's arguments opens no code span of the answer; one in the answer still does."""
    for name, want, passes in (("stop-after-call", "Saving it.", 1), ("stop-after-call-fence", "Saving it.", 1), ("literal-stop", None, 2)):
        had = len(s.asked())
        c = Client(s, body(name, tools=[OPENAI_TOOL]))
        assert c.error is None and c.status == 200, (c.status, c.error)
        assert want is None or c.text.strip() == want, c.text[:200]
        assert len(s.asked()) - had == passes, (name, len(s.asked()) - had)
    quiet(s)


def leaves(s):
    """Leaving while the prompt is read, in the answer, alone and beside another: the engine is told at once."""
    for req, leave in ((body("slow-read", LONG), 0.5), (body("slow"), "text"), (body("slow"), 1.0)):
        c = Client(s, req, leave=leave)
        assert c.left
        t = time.monotonic()
        quiet(s, 3)
        answers(Client(s, body("plain")), "Red, yellow and blue.")
        assert time.monotonic() - t < 3
        bg, gone = together(s, body("slow"), lambda: Client(s, req, leave=leave), gap=0.3)
        assert gone.left
        answers(bg, SLOW)
        quiet(s, 3)
    assert {x["signal"] for x in s.asked(all=True) if "signal" in x} & {"STOP", "BSTOP"}


def leaves_the_queue(s):
    """Without slots: one after another; one that leaves its place never reaches the engine."""
    a, b, c = together(s, body("slow"), lambda: Client(s, body("echo-gone"), leave=0.5), body("echo-stays"), gap=0.2)
    answers(a, SLOW)
    answers(c, echo("stays"))
    assert c.first > a.took - 1, "ran beside the first"
    quiet(s)
    assert len(s.asked()) == 2, [x["n"] for x in s.asked()]


def crash(s):
    """The engine dies with requests in every state: each gets an error, and the next one starts it again."""
    for marker in ("die", "die-reading"):
        got = together(s, body("slow"), body("echo-x"), body(marker), body("slow"), body("echo-x"), gap=0.15)
        assert got[2].error, "the crash was not reported"
        for i, c in enumerate(got):
            if i != 2 and c.error is None:
                answers(c, echo("x") if i in (1, 4) else SLOW)
        answers(Client(s, body("plain")), "Red, yellow and blue.")
        quiet(s)


def crash_for_good(s):
    """An engine that does not start again: every waiting request gets a 503, none hangs."""
    (s.out / "broken").touch()
    got = together(s, body("die"), body("echo-a"), gap=0.1)       # a start is tried three times, 15 s apart
    assert got[0].error
    if got[1].error is None:                                      # it was answered before the crash
        got = together(s, body("echo-b"))
    assert got[-1].error and got[-1].status in (200, 503), (got[-1].status, got[-1].error)
    (s.out / "broken").unlink()
    answers(Client(s, body("echo-c")), echo("c"))
    quiet(s)


def hangs(s):
    """An engine that says nothing and does nothing is ended, and the request gets an error."""
    c = Client(s, body("hang"))
    assert c.error, c.text
    assert c.took < 25, c.took
    answers(Client(s, body("plain")), "Red, yellow and blue.")
    quiet(s)


def chaos(s):
    """Clients of every kind for a while."""
    end, bad, done, lock = time.monotonic() + float(option("--seconds", 10)), [], [0, 0], threading.Lock()

    def client(i):
        r, n = random.Random(i), 0
        while time.monotonic() < end:
            n += 1
            w = f"c{i}n{n}"
            pad = "pad " * r.choice([0, 10, 3000, 9000])
            leave = r.choice([None, None, None, "text", 0.0, 0.02, 0.1])
            c = Client(s, body(f"echo-{w}", pad), leave=leave)
            with lock:
                done[c.left] += 1
                if not c.left and (c.error or c.text != echo(w)):
                    bad.append((w, c.status, c.error, c.text[:80]))
    with ThreadPoolExecutor(16) as pool:
        list(pool.map(client, range(16)))
    assert not bad, f"{len(bad)} wrong: {bad[:3]}"
    quiet(s, 10)
    return f"{done[0]} answered, {done[1]} left"


def stops_while_busy(s):
    """SIGTERM in the middle of an answer: the server ends, and the engine with it."""
    engine = int((s.out / "engine.pid").read_text())
    t = threading.Thread(target=lambda: together(s, *[lambda: quietly(s)] * 3))
    t.start()
    time.sleep(1)
    s.proc.send_signal(signal.SIGTERM)
    assert s.proc.wait(20) == 0, s.proc.returncode
    gone(engine)
    t.join(20)


def killed(s):
    """SIGKILL: the engine does not outlive its server."""
    engine = int((s.out / "engine.pid").read_text())
    threading.Thread(target=lambda: quietly(s)).start()
    time.sleep(0.5)
    s.proc.kill()
    s.proc.wait()
    gone(engine)


def second_stop(s):
    """A second Ctrl+C ends an engine that ignores the first."""
    engine = int((s.out / "engine.pid").read_text())
    s.proc.send_signal(signal.SIGINT)
    time.sleep(1)
    assert s.proc.poll() is None, "the engine did not ignore QUIT"
    s.proc.send_signal(signal.SIGINT)
    s.proc.wait(5)
    gone(engine)


def stops_while_loading(s):
    """A stop while the model loads waits for the engine's own end."""
    end, engine = time.monotonic() + 10, s.out / "engine.pid"
    while not engine.exists():
        assert time.monotonic() < end, "no engine"
        time.sleep(0.05)
    time.sleep(0.3)
    s.proc.send_signal(signal.SIGTERM)
    assert s.proc.wait(15) == 0
    gone(int(engine.read_text()), 0.2)
    said = (s.out / "server.log").read_text()
    assert said.rstrip().endswith("stopped") and "not start" not in said, said


def quietly(s):
    try:
        Client(s, body("slow"))
    except (OSError, http.client.HTTPException):
        pass


def gone(pid, within=5.0):
    end = time.monotonic() + within
    while time.monotonic() < end:
        state = subprocess.run(["ps", "-o", "stat=", "-p", str(pid)], capture_output=True, text=True).stdout.strip()
        if not state or state.startswith("Z"):
            return
        time.sleep(0.05)
    os.kill(pid, signal.SIGKILL)
    raise AssertionError(f"the engine (process {pid}) outlived its server")


TESTS = [(yields_to_short, 2), (yields_beside_a_slot, 3), (long_long_short, 2), (many_share_the_slots, 4), (many_share_the_slots, 0),
         (a_slot_refused, 4), (a_stop_after_a_call, 4), (a_stop_after_a_call, 0), (leaves, 4), (leaves, 0), (leaves_the_queue, 0), (crash, 4), (crash, 0), (crash_for_good, 4),
         (crash_for_good, 0), (hangs, 4), (hangs, 0), (chaos, 4), (chaos, 2), (chaos, 0), (stops_while_busy, 4), (stops_while_busy, 0),
         (killed, 4), (killed, 0), (second_stop, 4), (stops_while_loading, 4)]


def one(test, batch):
    name = f"{test.__name__}, {f'{batch} slots' if batch else 'one at a time'}"
    out = Path(sys.argv[1]) / re.sub(r"\W+", "-", name)
    env = {"FAKE_TOKEN_S": "0.002"}
    server = {"STRATA_ENGINE_STALL_S": "4"} if test is hangs else {}
    if test is second_stop:
        env["FAKE_DEAF"] = "1"
    if test is stops_while_loading:
        env["FAKE_READY_S"] = "4"
        (out / "engine.pid").unlink(missing_ok=True)
    s = Running(sys.argv[sys.argv.index("--") + 1:], out, option("--pack"), batch, {"api_monitor": True}, env, server, up=test is not stops_while_loading)
    late = threading.Timer(DEADLINE_S, lambda: os.killpg(s.proc.pid, signal.SIGKILL))
    late.start()
    try:
        said = test(s)
        assert late.is_alive(), "too slow"
        code = s.stop()
        assert code in (0, -9), f"exit {code}"
        return f"ok      {name}{f': {said}' if said else ''}", True
    except Exception:  # noqa: BLE001 - a failed test is reported with its reason
        slow = "" if late.is_alive() else f"not done within {DEADLINE_S} s; "
        s.stop()
        return f"FAILED  {name} ({slow}{out})\n{traceback.format_exc()}", False
    finally:
        late.cancel()


if __name__ == "__main__":
    todo = [t for t in TESTS if option("--only", "") in t[0].__name__]
    failed = 0
    with ThreadPoolExecutor(11) as pool:
        for f in as_completed([pool.submit(one, *t) for t in todo]):
            said, ok = f.result()
            failed += not ok
            print(said, flush=True)
    print(f"{failed} of {len(todo)} failed")
    sys.exit(1 if failed else 0)
