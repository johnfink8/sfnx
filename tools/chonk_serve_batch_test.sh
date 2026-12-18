#!/usr/bin/env bash
# Two concurrent clients against bin/chonk_serve's two batch slots, through front/server.py (the engine protocol's only
# client): tools/chonk_serve.cpp's --batch 2.  Both requests must complete, no protocol error may reach the log, and
# the run reports each request's wall time and the pair's aggregate tokens/s -- the two slots share one sequence, so
# the aggregate is one request at a time's rate (a fair FIFO: request A, then request B), not twice it.
#
#   tools/chonk_serve_batch_test.sh                 (PORT=8099, CARDS=1,2, TOKENS=24)
#   PORT=8097 TOKENS=64 tools/chonk_serve_batch_test.sh
#   PYTHON=python3 tools/chonk_serve_batch_test.sh  (an interpreter with front/server.py's packages)
set -euo pipefail

ROOT=$(cd "$(dirname "$0")/.." && pwd)
# front/server.py's packages (pyproject.toml); PYTHON=... names another interpreter that has them
PYTHON=${PYTHON:-$ROOT/.venv/bin/python}
[ -x "$PYTHON" ] || PYTHON=python3
PORT=${PORT:-8099}
TOKENS=${TOKENS:-24}
CARDS=${CARDS:-1,2}
MODEL=${MODEL:-/home/joe/models/nemochonk/NemoChonk-Nano-95B-A7B-Preview-MXFP4_MOE-00001-of-00002.gguf}
TMP=$(mktemp -d /tmp/chonk-serve-batch.XXXXXX)
CFG=$TMP/config.json
LOG=$TMP/engine.log
SRV=$TMP/server.log
SRV_PID=

cleanup() {
    if [ -n "$SRV_PID" ]; then
        kill "$SRV_PID" 2>/dev/null || true
        wait "$SRV_PID" 2>/dev/null || true
    fi
    if [ "${KEEP:-0}" = 1 ]; then
        echo "kept: $TMP (engine log $LOG, server log $SRV)"
    else
        rm -rf "$TMP"
    fi
}
trap cleanup EXIT

[ -x "$ROOT/bin/chonk_serve" ] || { echo "no bin/chonk_serve: make FNX_MODEL=chonk FNX_NCARD=2 bin/chonk_serve" >&2; exit 2; }
[ -f "$MODEL" ] || { echo "no model at $MODEL (MODEL=... names one)" >&2; exit 2; }

# one Forward mallocs 26.83 GB on each of the cards: wait (10 min) for a tenant of this shared box to finish
for _ in $(seq 1 60); do
    free=$(nvidia-smi --query-gpu=index,memory.free --format=csv,noheader,nounits |
           awk -F', ' -v cards=",$CARDS," 'index(cards, "," $1 ",") {if (m=="" || $2<m) m=$2} END {print m+0}')
    [ "$free" -ge 27500 ] && break
    echo "cards ${CARDS}: ${free} MiB free at most; waiting for the cards ..."
    sleep 10
done

# the engine's cards as CUDA_VISIBLE_DEVICES; --gpus is then numbered inside that (0,1 = the two cards given here)
cat >"$CFG" <<EOF
{
 "exe": "$ROOT/bin/chonk_serve",
 "args": ["$MODEL", "--gpus", "0,1", "--max-context", "262144", "--batch", "2"],
 "cwd": "$ROOT",
 "tokenizer": "data/tokenizer-chonk",
 "model_name": "nemochonk-95b",
 "log": "$LOG",
 "port": $PORT,
 "gpu": [$CARDS]
}
EOF

# STRATA_BATCH_TRACE: the front's own send/read of BGEN, BADM, STOP (checked below); the engine's lines stay out of it
(cd "$ROOT" && STRATA_BATCH_TRACE=1 exec "$PYTHON" -m front.server --engine sfnx --config "$CFG") >"$SRV" 2>&1 &
SRV_PID=$!

echo "loading $MODEL (cards 1,2; the engine is READY before /health answers) ..."
ready=no
for _ in $(seq 1 900); do
    if ! kill -0 "$SRV_PID" 2>/dev/null; then
        echo "the server died while loading:" >&2
        tail -40 "$SRV" >&2
        exit 1
    fi
    if [ "$(curl -s -o "$TMP/health.json" -w '%{http_code}' "http://127.0.0.1:$PORT/health" || true)" = "200" ]; then
        ready=yes
        break
    fi
    sleep 1
done
[ "$ready" = yes ] || { echo "no READY from the engine after 900 s" >&2; tail -40 "$SRV" >&2; exit 1; }

# POST one chat completion; writes <prefix>.body, <prefix>.code, <prefix>.ms (milliseconds around the whole call)
ask() { # prompt prefix
    local t0
    t0=$(date +%s%N)
    curl -sS --max-time 600 -o "$2.body" -w '%{http_code}' \
        -H 'Content-Type: application/json' \
        -d "{\"messages\":[{\"role\":\"user\",\"content\":\"$1\"}],\"max_tokens\":$TOKENS,\"temperature\":0}" \
        "http://127.0.0.1:$PORT/v1/chat/completions" >"$2.code"
    echo $(( ($(date +%s%N) - t0) / 1000000 )) >"$2.ms"
}

# a warm-up (kernels, page faults) and a single request for the one-at-a-time rate
ask "Reply with one short sentence about the sea." "$TMP/warm"
ask "Reply with one short sentence about the mountains." "$TMP/single"

# the two clients: launched together, each on its own slot
t00=$(date +%s%N)
ask "Reply with one short sentence about a lighthouse." "$TMP/a" &
pid_a=$!
ask "Reply with one short sentence about a forest." "$TMP/b" &
pid_b=$!
wait "$pid_a" 2>/dev/null || true
wait "$pid_b" 2>/dev/null || true
PAIR_MS=$(( ($(date +%s%N) - t00) / 1000000 ))

STATUS=0
"$PYTHON" - "$TMP" "$TOKENS" "$PAIR_MS" <<'PY' || STATUS=$?
import json, sys
tmp, tokens, pair_ms = sys.argv[1], int(sys.argv[2]), int(sys.argv[3])
bad = []
def read(name):
    try:
        body = open(f"{tmp}/{name}.body", encoding="utf-8").read()
        code = int(open(f"{tmp}/{name}.code", encoding="utf-8").read().strip())
        ms = int(open(f"{tmp}/{name}.ms", encoding="utf-8").read().strip())
    except (OSError, ValueError) as e:
        bad.append(f"{name}: no response ({e})")
        return None
    if code != 200:
        bad.append(f"{name}: HTTP {code}: {body[:300]}")
        return None
    try:
        j = json.loads(body)
        choice = j["choices"][0]
        text, finish = choice["message"]["content"], choice["finish_reason"]
        got = int(j["usage"]["completion_tokens"])
        t = j.get("timings") or {}
        decode_tok_s = t.get("predicted_per_second")
    except (KeyError, IndexError, ValueError, TypeError) as e:
        bad.append(f"{name}: malformed response ({e}): {body[:300]}")
        return None
    if not text.strip():
        bad.append(f"{name}: an empty answer")
    if not 0 < got <= tokens:
        bad.append(f"{name}: {got} completion tokens of at most {tokens}")
    if finish not in ("length", "stop"):
        bad.append(f"{name}: finish_reason {finish!r}, neither 'length' nor 'stop'")
    return ms, got, finish, decode_tok_s

one = read("single")
a, b = read("a"), read("b")
if one:
    ms, got, _, d = one
    print(f"single:   {got} tokens in {ms} ms = {got * 1000 / ms:.1f} tok/s"
          + (f" (the engine's decode: {d:.1f} tok/s)" if d else ""))
for name, r in (("client A", a), ("client B", b)):
    if r:
        ms, got, _, d = r
        print(f"{name}: {got} tokens in {ms} ms = {got * 1000 / ms:.1f} tok/s"
              + (f" (the engine's decode: {d:.1f} tok/s)" if d else ""))
if a and b:
    total = a[1] + b[1]
    print(f"pair:     {total} tokens, both done {pair_ms} ms after launch = {total * 1000 / pair_ms:.1f} tok/s aggregate")
    if one:
        print(f"          aggregate is {(total * 1000 / pair_ms) / (one[1] * 1000 / one[0]):.2f}x the single request's "
              f"whole-call rate ({one[1] * 1000 / one[0]:.1f} tok/s); the two requests share one sequence, so the slots "
              "alternate requests, they do not decode at once")
for line in bad:
    print("FAIL: " + line)
sys.exit(1 if bad else 0)
PY

# the batch path was actually used (BGEN admitted, not two solo GENs), and nothing failed on the way
if ! grep -q 'send> BGEN' "$SRV"; then
    echo "FAIL: no BGEN in the front's trace: the requests did not use the batch slots" >&2
    STATUS=1
fi
if ! grep -q 'BADM' "$SRV"; then
    echo "FAIL: no BADM in the front's trace: no admission was answered" >&2
    STATUS=1
fi
if grep -nE 'EngineDied|SlotLost|GpuBusy|Traceback|ERR |the engine refused|went to another request|unknown config key' "$SRV" >&2; then
    echo "FAIL: protocol errors in the server log (above)" >&2
    STATUS=1
fi
if [ "$STATUS" = 0 ]; then
    echo "OK: both requests completed through the two batch slots; $(grep -c 'send> BGEN' "$SRV") BGEN admissions, no protocol errors"
fi
exit "$STATUS"
