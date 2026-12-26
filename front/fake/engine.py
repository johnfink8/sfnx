#!/usr/bin/env python3
"""An engine without a model: it speaks tools/sfnx.cpp's protocol and answers with fake/replies.py, so a whole server can
be tested on any machine. Every request line it is sent is written to FAKE_LOG as JSON, to compare what two servers ask.

  engine.py --serve --tokenizer DIR [--batch N] [--max-context N] [--vision]

A reply's options: token_s and read_s (seconds per token, seconds to read the prompt), err (refuse with this text),
die_after (exit after so many tokens), die_reading, hang (say nothing more), refuse (that many BGENs find their slot
taken). @@echo-WORD@@ is answered with WORD twenty times. A file named broken in the working directory: it does not start.
Environment: FAKE_TOKEN_S (every token's time), FAKE_READY_S (time to load), FAKE_NO_RAW=1 (an engine without raw_ids),
FAKE_DEAF=1 (one that ignores QUIT)."""
import hashlib
import json
import os
import re
import struct
import sys
import threading
import time
from collections import deque
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from replies import STOP, replies  # noqa: E402


def arg(name, default=None):
    return sys.argv[sys.argv.index(name) + 1] if name in sys.argv else default


def byte_chars():
    own = [*range(0x21, 0x7F), *range(0xA1, 0xAD), *range(0xAE, 0x100)]
    rest = [b for b in range(256) if b not in own]
    return {b: chr(b) for b in own} | {b: chr(256 + i) for i, b in enumerate(rest)}


class Pack:
    def __init__(self, path):
        p = Path(path)
        self.ids = json.loads((p / "vocab.json").read_text())
        kinds = json.loads((p / "token_type.json").read_text())
        self.names = {i: s for s, i in self.ids.items()}
        self.mistral = "[INST]" in self.ids
        self.eos = self.ids["</s>" if self.mistral else "<|im_end|>"]
        self.turn = self.ids["[INST]" if self.mistral else "<|im_start|>"]
        special = sorted((s for s, i in self.ids.items() if i < len(kinds) and kinds[i] in (3, 4) and s), key=len, reverse=True)
        self.special = re.compile("(" + "|".join(map(re.escape, [STOP, *special])) + ")")
        self.chars = byte_chars()

    def encode(self, text):
        """Longest match first: not the model's own split, but tokens that spell the text."""
        out = []
        for part in self.special.split(text):
            if part == STOP:
                out.append(self.eos)
            elif self.special.fullmatch(part):
                out.append(self.ids[part])
            else:
                s = "".join(self.chars[b] for b in part.encode())
                while s:
                    n = next(n for n in range(min(12, len(s)), 0, -1) if s[:n] in self.ids)
                    out.append(self.ids[s[:n]])
                    s = s[n:]
        return out

    def spelled(self, ids):
        return "".join(self.names.get(t, "") for t in ids)


class Request:
    def __init__(self, seq, words, ids):
        self.seq, self.ids = seq, ids
        self.cmd = words.pop(0)
        self.slot = int(words.pop(0)) if self.cmd[0] == "B" else None
        self.max_new = int(words.pop(0))
        self.keys = [w for w in words if "=" in w]
        self.image = next((w for w in words if "=" not in w), None)


class Engine:
    def __init__(self):
        self.pack = Pack(arg("--tokenizer"))
        self.replies = {k: {**v, "ids": [self.pack.encode(s) for s in v["segments"]]} for k, v in replies(self.pack.mistral).items()}
        self.close = "[THINK]Echo.[/THINK]" if self.pack.mistral else "Echo.\n</think>\n\n"
        self.batch, self.context = int(arg("--batch", 0)), int(arg("--max-context", 65536))
        self.queue, self.cv, self.closed = deque(), threading.Condition(), False
        self.seq = self.stop = 0
        self.bstop, self.byield = {}, {}
        self.slots = {}                 # slot -> [request, script ids left, produced, options, when the next is due]
        self.sessions = []              # (name, segment, the prompt it began at)
        self.refused = 0
        self.log = open(os.environ["FAKE_LOG"], "a") if "FAKE_LOG" in os.environ else None
        self.token_s = float(os.environ.get("FAKE_TOKEN_S", 0))

    def say(self, line):
        sys.stdout.write(line + "\n")
        sys.stdout.flush()

    def note(self, **what):
        if self.log:
            self.log.write(json.dumps(what) + "\n")
            self.log.flush()

    def listen(self):
        f = sys.stdin.buffer
        while line := f.readline():
            line = line.decode().rstrip("\n")
            words = line.split()
            if not words:
                continue
            with self.cv:
                if words[0] == "QUIT":
                    if os.environ.get("FAKE_DEAF") == "1":
                        time.sleep(60)
                    break
                if words[0] in ("STOP", "BSTOP", "BYIELD"):
                    self.note(signal=words[0])
                if words[0] == "STOP":
                    self.stop = self.seq
                elif words[0] == "BSTOP":
                    self.bstop[int(words[1])] = self.seq
                elif words[0] == "BYIELD":
                    self.byield[int(words[1])] = self.seq
                else:
                    self.seq += 1
                    raw = words[-1].startswith("raw=")
                    if raw:
                        n = int(words[-1][4:])
                        data = f.read(4 * n)
                        assert len(data) == 4 * n, "the ids ended early"
                        ids = list(struct.unpack(f"<{n}i", data))
                    else:
                        ids = [int(t) for t in words[-1].split(",")]
                    r = Request(self.seq, words[:-1], ids)
                    self.queue.append(r)
                    image = hashlib.sha256(Path(r.image).read_bytes()).hexdigest() if r.image else None
                    self.note(cmd=r.cmd.lstrip("B"), max_new=r.max_new, keys=r.keys, n=len(ids), image=image,
                              ids=hashlib.sha256(struct.pack(f"<{len(ids)}i", *ids)).hexdigest()[:16])
                self.cv.notify_all()
        with self.cv:
            self.closed = True
            self.cv.notify_all()

    def script(self, ids):
        """The reply's options and the tokens still to come: the same segment's rest when the prompt is an earlier one
        and what was written of it, the next segment when the server added text of its own."""
        text = self.pack.spelled(ids[-6000:])
        name = (re.findall(r"@@([\w-]+)@@", text) or ["plain"])[-1]
        if name.startswith("echo-") and name not in self.replies:
            self.replies[name] = {"ids": [self.pack.encode(self.close + " ".join([name[5:]] * 20) + STOP)]}
        reply = self.replies.get(name) or sys.exit(f"no reply named {name}")
        best = max((s for s in self.sessions if s[0] == name and ids[:len(s[2])] == s[2]), key=lambda s: len(s[2]), default=None)
        if best is None:
            best = (name, 0, ids)
            self.sessions.append(best)
        _, k, base = best
        rest, all = ids[len(base):], reply["ids"][k]
        if all[:len(rest)] == rest:
            return reply, all[len(rest):]
        k = min(k + 1, len(reply["ids"]) - 1)
        self.sessions.append((name, k, ids))
        return reply, list(reply["ids"][k])

    def read(self, r, reply):
        """PP lines while the prompt is read; how far it got when it was ended early, else None."""
        n, chunk = len(r.ids), 512
        steps = max(1, -(-n // chunk))
        if reply.get("read_s"):
            steps = max(steps, 20)
        for i in range(1, steps + 1):
            time.sleep(reply.get("read_s", 0) / steps)
            done = n * i // steps
            if reply.get("hang"):
                time.sleep(3600)
            if reply.get("die_reading") and i > steps // 2:
                os._exit(3)
            self.say(f"PP {done} {n}")
            if self.stop >= r.seq or (r.slot is not None and self.bstop.get(r.slot, 0) >= r.seq):
                return done, None
            for slot in [r.slot] if r.slot is not None else [s for s in range(self.batch) if s not in self.slots]:
                if self.byield.get(slot, 0) >= r.seq and i < steps:
                    return done, slot
            self.decode()
        return None

    def done(self, r, generated, finish, read=None, ms=1.0):
        self.say(f"DONE {generated} {len(r.ids) if read is None else read} 2.0 {ms:.1f} {finish} 0 0 0")

    def start(self, r):
        reply, script = self.script(r.ids)
        if len(r.ids) + r.max_new + 8 > self.context:
            return self.say(f"ERR {r.cmd}: prompt + max_new exceed the context")
        if reply.get("err"):
            return self.say("ERR " + reply["err"])
        if r.slot is not None and (r.slot in self.slots or r.slot >= self.batch or self.refused < reply.get("refuse", 0)):
            self.refused += r.slot not in self.slots
            return self.say(f"ERR BGEN: no such free slot {r.slot} (--batch {self.batch})")
        if got := self.read(r, reply):
            read, slot = got
            if slot is not None:
                self.say(f"YIELDED {slot} {read}")
            self.done(r, 0, "cancel", read)
            if r.slot is not None:
                self.say(f"BADM {r.slot} 0")
            return
        if r.slot is not None:
            t = script.pop(0) if script else self.pack.eos
            self.say(f"T {t}")
            more = t != self.pack.eos and r.max_new > 1
            self.done(r, 1, "length" if t != self.pack.eos else "stop")
            self.say(f"BADM {r.slot} {int(more)}")
            if more:
                self.slots[r.slot] = [r, script, 1, reply, 0.0]
            return
        self.say("RESUME 0")
        n, finish = 0, "length"
        while n < r.max_new:
            if self.stop >= r.seq:
                finish = "cancel"
                break
            time.sleep(reply.get("token_s", self.token_s))
            t = script.pop(0) if script else self.pack.eos
            self.say(f"T {t}")
            n += 1
            if n == reply.get("die_after"):
                os._exit(3)
            if t == self.pack.eos:
                finish = "stop"
                break
        self.done(r, n, finish, ms=max(1.0, n))

    def decode(self):
        """One token for every slot that is due."""
        now = time.monotonic()
        for slot, s in list(self.slots.items()):
            r, script, n, reply, due = s
            finish = "cancel" if max(self.bstop.get(slot, 0), self.stop if self.stop == self.seq == r.seq else 0) >= r.seq else None
            if finish is None and now >= due:
                t = script.pop(0) if script else self.pack.eos
                self.say(f"BT {slot} {t}")
                s[2], s[4] = n + 1, now + reply.get("token_s", self.token_s)
                if s[2] == reply.get("die_after"):
                    os._exit(3)
                finish = "stop" if t == self.pack.eos else "length" if s[2] >= r.max_new else None
            if finish:
                del self.slots[slot]
                self.say(f"BDONE {slot} {s[2]} {finish} {float(s[2]):.1f} 0 0 {s[2] - 1}")

    def serve(self):
        if Path("broken").exists():
            sys.exit("broken")
        Path("engine.pid").write_text(str(os.getpid()))
        time.sleep(float(os.environ.get("FAKE_READY_S", 0)))
        slots = f" batch_slots={self.batch} slot_cache=1" if self.batch else ""
        raw = "" if os.environ.get("FAKE_NO_RAW") == "1" else " raw_ids=1"
        self.say(f"INFO engine=sfnx version=0.2 spec=3 conversation_cache_mib=1024 turn={self.pack.turn}{raw}{slots}")
        self.say(f"READY {self.context} stop")
        threading.Thread(target=self.listen, daemon=True).start()
        while True:
            with self.cv:
                if not self.queue and not self.closed:
                    self.cv.wait(0.001 if self.slots else None)
                r = self.queue.popleft() if self.queue else None
                if r is None and self.closed:
                    return
            if r:
                self.start(r)
            else:
                self.decode()


Engine().serve()
