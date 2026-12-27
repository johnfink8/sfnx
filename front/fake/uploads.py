#!/usr/bin/env python3
"""Uploaded pictures (/v1/files) on the scripted engine: a picture named by its id must reach the engine exactly as the
same picture sent whole, in every API, and an id that names nothing must be refused.

  uploads.py OUT_DIR --pack data/tokenizer-nano -- bin/sfnx-front"""
import http.client
import json
import shutil
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE)]
from compare import CHAT, MESSAGES, RESPONSES, Running, call, option  # noqa: E402
from replay import ANTHROPIC_TOOL, OPENAI_TOOL  # noqa: E402

CLAUDE = {"anthropic-version": "2026-10-21"}


def picture(word):
    return b"\x89PNG\r\n\x1a\n" + word.encode()


def ask(s, method, path, body=None, headers=None):
    c = http.client.HTTPConnection("127.0.0.1", s.port, timeout=60)
    c.request(method, path, body, headers or {})
    r = c.getresponse()
    out = r.status, json.loads(r.read())
    c.close()
    return out


def upload(s, data, headers=None, **fields):
    fields = fields or ({} if headers else {"purpose": "vision"})
    lines = [f'--XX\r\nContent-Disposition: form-data; name="{k}"\r\n\r\n{v}\r\n'.encode() for k, v in fields.items()]
    lines += [b'--XX\r\nContent-Disposition: form-data; name="file"; filename="shot.png"\r\nContent-Type: image/png\r\n\r\n', data, b"\r\n--XX--\r\n"]
    return ask(s, "POST", "/v1/files", b"".join(lines), {"Content-Type": "multipart/form-data; boundary=XX", **(headers or {})})


def requests(chat, block, item):
    """The same three turns in each API, a picture given as `chat`, `block` or `item`: from the user and from a tool."""
    calls = [{"id": "c1", "type": "function", "function": {"name": "run_command", "arguments": "{}"}}]
    return {
        "chat": (CHAT, {"messages": [{"role": "user", "content": [{"type": "text", "text": "What?"}, chat]}]}),
        "chat tool": (CHAT, {"tools": [OPENAI_TOOL], "messages": [
            {"role": "user", "content": "Look."}, {"role": "assistant", "content": None, "tool_calls": calls}, {"role": "tool", "tool_call_id": "c1", "content": [chat]}]}),
        "anthropic": (MESSAGES, {"max_tokens": 500, "messages": [{"role": "user", "content": [block, {"type": "text", "text": "What?"}]}]}),
        "anthropic tool": (MESSAGES, {"max_tokens": 500, "tools": [ANTHROPIC_TOOL], "messages": [
            {"role": "user", "content": "Look."}, {"role": "assistant", "content": [{"type": "tool_use", "id": "t1", "name": "run_command", "input": {}}]},
            {"role": "user", "content": [{"type": "tool_result", "tool_use_id": "t1", "content": [block]}]}]}),
        "responses": (RESPONSES, {"input": [{"role": "user", "content": [{"type": "input_text", "text": "What?"}, item]}]}),
    }


def whole(word):
    from base64 import b64encode
    data = b64encode(picture(word)).decode()
    url = "data:image/png;base64," + data
    return requests({"type": "image_url", "image_url": {"url": url}}, {"type": "image", "source": {"type": "base64", "media_type": "image/png", "data": data}},
                    {"type": "input_image", "image_url": url})


def by_id(i):
    return requests({"type": "file", "file": {"file_id": i}}, {"type": "image", "source": {"type": "file", "file_id": i}}, {"type": "input_image", "file_id": i})


def sent(s, path, body):
    """The answer, and what the engine was asked; the pictures' file has another name each time."""
    had = len(s.asked())
    status, _, raw, _, _ = call(s.url, "POST", path, {"temperature": 0, "seed": 1, **body})
    lines = [{k: v for k, v in x.items() if "path" not in k and k != "images"} for x in s.asked()[had:]]
    return status, json.loads(raw), lines


def asked(s, all):
    """What the engine is asked for each request; its lines hold a hash of the encoded pictures."""
    out = {}
    for name, (path, body) in all.items():
        status, answer, out[name] = sent(s, path, body)
        assert status == 200 and out[name] and out[name][0]["image"], (name, status, answer, out[name])
    return out


def journal(s):
    return (s.out / "server.log").read_text()


def refused(s, i, first="chat"):
    for name, (path, body) in sorted(by_id(i).items(), key=lambda r: r[0] != first):
        status, answer, lines = sent(s, path, body)
        e = answer["error"]
        assert not lines and i in e["message"], (name, answer)
        if path == MESSAGES:
            assert (status, e["type"]) == (404, "not_found_error"), (name, status, answer)
        else:
            assert (status, e["code"]) == (400, "file_not_found") and e["param"].endswith("file_id"), (name, status, answer)


def main():
    command, out = sys.argv[sys.argv.index("--") + 1:], Path(sys.argv[1]).resolve()
    pack = option("--pack")
    shutil.rmtree(out / "files", ignore_errors=True)
    vision = {k: str(HERE / "vision.py") for k in ("exe", "cpu_exe")} | {k: str(Path(pack).resolve() / "vocab.json") for k in ("mmproj", "model")}
    start = lambda **more: Running(command, out, pack, 2, {"vision": vision, **more})  # noqa: E731

    s = start(files={"dir": "files", "max_mib": 1})
    try:
        ids, want = {}, {}
        for word, headers in (("cat", None), ("dog", CLAUDE)):
            status, f = upload(s, picture(word), headers)
            assert status == 200, f
            ids[word], want[word] = f["id"], asked(s, whole(word))
            assert asked(s, by_id(f["id"])) == want[word], word
        assert want["cat"] != want["dog"]
        status, page = ask(s, "GET", "/v1/files")
        assert status == 200 and {f["id"] for f in page["data"]} == set(ids.values()), page
        # the encoder takes it only when a prompt names it: a user's is refused then, a tool's becomes a note
        bad = upload(s, picture("BADPIC"))[1]["id"]
        codes = {name: sent(s, *r)[0] for name, r in by_id(bad).items()}
        assert codes == {"chat": 400, "chat tool": 200, "anthropic": 400, "anthropic tool": 200, "responses": 400}, codes
        assert upload(s, b"%PDF-1.7")[0] == 400
        status, e = upload(s, picture("x" * (1 << 20)))
        assert (status, e["error"]["code"]) == (400, "storage_limit_exceeded"), e
        refused(s, "file-" + "0" * 24)
        refused(s, "../config.json")
    finally:
        assert s.stop() == 0

    s = start(files={"dir": "files", "max_mib": 1})
    try:
        # this server's encoder has seen neither: it reads them from the disk
        for word, i in ids.items():
            assert asked(s, by_id(i)) == want[word], word
        assert ask(s, "DELETE", f"/v1/files/{ids['cat']}")[0] == 200
        refused(s, ids["cat"])
        assert "404 invalid request: no uploaded file" in journal(s) or "404 invalid request: messages" in journal(s), journal(s)
        assert not [f for f in (out / "files").iterdir() if f.name.startswith(".new-")]
    finally:
        assert s.stop() == 0

    s = start(files={"dir": "files", "max_mib": 1})
    try:
        stored = out / "files" / ids["dog"]
        data = stored.read_bytes()
        stored.unlink()
        stored.mkdir()
        for name, (path, body) in by_id(ids["dog"]).items():
            status, answer, lines = sent(s, path, body)
            assert status == 503 and not lines, (name, status, answer)
        assert journal(s).count("[sfnx] the uploaded files: ") == 5, journal(s)
        stored.rmdir()
        stored.write_bytes(data[:-1] + b"?")
        refused(s, ids["dog"], first="chat tool")
        assert journal(s).count("was changed on disk") == 1, journal(s)
        assert ask(s, "GET", f"/v1/files/{ids['dog']}")[0] == 404
    finally:
        assert s.stop() == 0

    s = start(files={"dir": "files", "idle_s": 3})
    try:
        named, idle = (upload(s, picture(w))[1]["id"] for w in ("named", "idle"))
        path, body = by_id(named)["chat"]
        for _ in range(6):
            time.sleep(1.2)
            assert sent(s, path, body)[0] == 200
        assert (out / "files" / named).exists() and not (out / "files" / idle).exists()
        refused(s, idle)
        time.sleep(4.2)
        refused(s, named)
        time.sleep(2.5)
        assert not (out / "files" / named).exists()
        assert " uploaded file(s) deleted: " in journal(s).split("ready: ")[1], journal(s)
    finally:
        assert s.stop() == 0

    # one request at a time: the others wait longer behind a slow reply than a picture lasts
    s = Running(command, out, pack, 0, {"vision": vision, "files": {"dir": "files", "idle_s": 2}})
    try:
        i = upload(s, picture("waits"))[1]["id"]
        with ThreadPoolExecutor(6) as pool:
            slow = pool.submit(call, s.url, "POST", CHAT, {"messages": [{"role": "user", "content": "@@slow@@"}]})
            time.sleep(0.5)
            began = time.monotonic()
            waits = {name: pool.submit(call, s.url, "POST", path, body) for name, (path, body) in by_id(i).items()}
            got = {name: w.result()[0] for name, w in waits.items()}
            waited = time.monotonic() - began
            assert slow.result()[0] == 200 and waited > 4, waited
        assert set(got.values()) == {200}, got
    finally:
        assert s.stop() == 0

    s = start()
    try:
        assert upload(s, picture("cat"))[0] == ask(s, "GET", "/v1/files")[0] == 404
        for name, (path, body) in by_id(ids["dog"]).items():
            status, answer, lines = sent(s, path, body)
            assert status == 400 and not lines and "keeps no uploaded files" in answer["error"]["message"], (name, answer)
    finally:
        assert s.stop() == 0

    s = Running(command, out, pack, 2)
    try:
        for name, (path, body) in by_id(ids["dog"]).items():
            status, answer, lines = sent(s, path, body)
            assert status == 400 and not lines, ("no encoder", name, status, answer)
    finally:
        assert s.stop() == 0
    print("ok: uploaded pictures")


if __name__ == "__main__":
    main()
