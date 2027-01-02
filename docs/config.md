# Configuration

Two layers: the front end's JSON config names the engine, its arguments and its files; the engine reads the rest from
its environment. Prod's settings are the code's defaults — an env var exists to try a better one, and a new behaviour
lands off by default until the GPU checks pass ([docs/verification.md](verification.md)).

## Config files

| File | What it is |
| --- | --- |
| `serve/sfnx.json` | prod: Qwen4-35B-A3B Q8_0, for the default build ([Model](#model)): 262,144 context, 6 lanes, int8 K/V and the arena, every expert in VRAM, its own draft layer (`--mtp nextn`), `--spec 6`, `--lookup 15`, conversation cache 131072 MiB, vision on card 2. The unit runs it on port 8080. `models` must point at the folder holding `Q8_0/Qwen4-35B-A3B-Q8_0-00001-of-00002.gguf` and its `mmproj-F16.gguf` |
| `serve/sfnx-fnx.json` | Qwen3.8-Flash-Next UD-Q4_K_XL, for an engine built with `make FNX_MODEL=fnx`: 262,144 context, 6 lanes, int8 K/V and the arena, conversation cache 131072 MiB, vision on card 2, port 8095. `models` must point at the folder holding Flash-Next's `UD-Q4_K_XL/` and its `mmproj-F16.gguf`. The configs below up to the 27B's are Flash-Next's too, for the same build |
| `serve/sfnx-q8.json` | Flash-Next's Q8_0: 58 GiB of experts in RAM, int8 K/V, a 64 GiB conversation cache ([docs/memory.md](memory.md)) |
| `serve/sfnx-gap.json` | a check config: prod's 262k context with a 440-page own pool (`FNX_ARENA_BASE_PAGES`), so reads and decodes lend |
| `serve/sfnx-pool.json` | a check config: 32k context, `--spec 4`, `--lookup 7`, no env of its own — the arena is on, only the context is small |
| `serve/sfnx-2card.json` | two cards (`"gpu": [0, 1]`), for an engine built with `make FNX_NCARD=2`: prod's settings without vision, a 32 GiB conversation cache, port 8095. The engine puts as many experts in RAM as the cards need at start; fp16 sums between the cards, slightly over the exactness bar (code KL 7.5e-4 against 6.1e-4, edit 7.1e-6 against 5.2e-6; the same top-1 as fp32) on two (`FNX_RING_F32=1`: fp32, within it and ~30% slower; [docs/benchmarks.md](benchmarks.md#two-cards-and-one-card)) |
| `serve/sfnx-4card.json` | four cards (`"gpu": [0, 1, 2, 3]`), for an engine built with `make FNX_NCARD=4`: prod's settings with vision on card 3, a 32 GiB conversation cache, port 8095. Untested on hardware ([Card count](#card-count)) |
| `serve/sfnx-27b.json` | Qwen3.8-27B (dense) Q8_0, for an engine built with `make FNX_MODEL=27b` ([Model](#model)): 262,144 context, 6 lanes, f16 K/V, its own draft layer (`--mtp nextn`), `--spec 4`, vision on card 2 with 2.5 GiB a card kept from the K/V pool for it (`FNX_KV_RESERVE_MIB`), port 8096. `models` must point at the folder holding `Q8_0/Qwen3.8-27B-Q8_0.gguf` and its `mmproj-F16.gguf` |
| `serve/sfnx-nano.json` | Mistral 5 Nano UD-Q4_K_XL on three V100s, for an engine built with `make FNX_MODEL=nano` ([Mistral 5 Nano](#mistral-5-nano)): 1,048,576 context, 6 lanes, f16 split K/V, its Q8_0 draft block (`--mtp`), `--spec 3`, `--lookup 15`, overlapping prefill and decode, every layer of Pixtral split across the three cards (`bin/sfnx-vision-nano`) with 2 GiB a card kept from the K/V pool (`FNX_KV_RESERVE_MIB`), port 8080. `models` must point at the directory containing `NemoChonk-Nano-95B-A7B/` |
| `serve/sfnx.service.in` | the systemd unit's template: `make install` fills in the checkout (`@ROOT@`), the config (`@CONFIG@`: `serve/sfnx.json`, or `make install CONFIG=path`) and whoever runs it (`@USER@`, `@GROUP@`) and writes `/etc/systemd/system/sfnx.service`. It overrides the config's port with `--port 8080` |
| `serve/run.sh [CONFIG]` | the same as a transient unit on the config's own port (8095 for `sfnx.json`), with `LimitMEMLOCK` raised |

Every path in these configs is relative to the checkout — `cwd` is `.`, the engine is `bin/sfnx`, the log is
`serve/sfnx.log` — so a second worktree serves from its own tree. The GGUFs come through a `models` link in the
checkout, pointing at the model's folder (its quants' folders, `Q8_0/` and the others, and its `mmproj-F16.gguf`):
one model a checkout, the one it was built for.

**Your own config.** Keep it outside the checkout (`/etc/sfnx/sfnx.json` or `~/sfnx.json`, any path the service's
user can read), starting from a copy of `serve/sfnx.json`: its relative paths still resolve against the checkout,
wherever the file lives, so a pull never conflicts with it. `serve/run.sh /etc/sfnx/sfnx.json` tries it;
`make install CONFIG=/etc/sfnx/sfnx.json` makes it the service's from its next restart
(`sudo systemctl restart sfnx`), after checking it as a start would before touching the cards: its JSON and keys, the
sampling values, and the tokenizer, engine and vision files it names (`bin/sfnx-front --check-config FILE` runs the same
check alone). A link stays a link, so repointing it switches configs at the next restart. The path may hold letters,
digits and `. _ / + -` only, as the unit's `ExecStart` takes it as is. The repository's configs are this
box's prod and the checks'.

Engine arguments in the JSON: `--native` (the model's first shard), `--mtp` (the draft layer's runtime files),
`--draft-vocab`, `--max-context`, `--spec` (draft tokens a round), `--lookup` (the longest n-gram draft), `--batch`
(lanes), `--conversation-cache-mib`, `--vision`.

The front end reads these keys and stops at start on any other, naming it: `exe`, `args`, `cwd`, `env`, `lib_dirs`,
`log`, `gpu` (the cards, as `CUDA_VISIBLE_DEVICES`), `parallel`, `engine_silence_s`, `vision`, `files`, `upstreams`, `tokenizer`,
`model_name`, `host`, `port`, `api_key`, `allowed_hosts`, `api_monitor`, `sampling`, `reasoning_effort`,
`reasoning_budget_tokens`, `reasoning_close_retry`, `answer_room`, `fit_max_tokens`, `repeat_stop_tokens`,
`anthropic_thinking`. Each has one type, as in the shipped configs: a value of another one (`"true"` for `true`, `100.0`
for a count, a number in `env`) stops the start too. The `vision` section takes `exe`, `cpu_exe`, `mmproj`, `model`,
`gpu`, `threads`, `max_tokens`, `min_tokens`, `cuda_device`, `cache_mib`, and needs `--vision` in `args`. Unknown `sampling` keys stop the start too.

`vision.cache_mib` (default 256, 0 = off) is the RAM that may hold recent prompts' pictures between turns, ready for the
engine: 12 MB a picture of ~1,000 tokens on Nano, at most 64 prompts. A prompt that isn't there costs ~7 ms a picture to
put together again; its pictures aren't encoded again while the encoder has them (its last 64).

`files` turns on uploads (`/v1/files`), so a client sends a picture once and names it by its id in every later turn:
`{"dir": "~/.local/state/sfnx/files", "max_mib": 10240, "idle_s": 3600}`. `dir` keeps them across restarts (a relative
one is the `cwd`'s, so keep it outside a release that is replaced); one server uses it at a time. `max_mib` (default
10240) is what they may hold in all: an upload beyond it is refused, and nothing is deleted to make room. A picture
that no prompt has named for `idle_s` (default 3600, an hour) is deleted, restarts or not. OpenAI's and Anthropic's
servers keep files until they are deleted; `expires_at` says when this one would go, and moves each time a prompt
names it. A client's own `expires_after` or `expires_in_seconds` can only end it sooner. One found damaged at the
start is named in the journal and left for you to remove; it does not count. `files` needs the `vision` section, as
only pictures are taken: an upload is judged by its first bytes, and the encoder reads it when a prompt first names
it. Anyone who may use the server may use, list and delete every file.

```bash
curl -F purpose=vision -F file=@shot.png http://localhost:8080/v1/files     # {"id": "file-…", …}
```

| API | a picture by its id |
|---|---|
| Responses | `{"type": "input_image", "file_id": "file-…"}` |
| Messages | `{"type": "image", "source": {"type": "file", "file_id": "file-…"}}` |
| Chat Completions | `{"type": "file", "file": {"file_id": "file-…"}}` |

`/v1/files` answers in Anthropic's words when the request has an `anthropic-version` header, else in OpenAI's. An id that
names no picture (any more) is a 404 in Messages, and in the other two a 400 with the code `file_not_found` that names the
field: upload the picture again.

### Other model servers

`upstreams` puts other model servers behind this one's address, such as an embedding model on llama-server:

```json
"upstreams": {"embeddinggemma": {"url": "http://127.0.0.1:8097"}}
```

- Each key is the name requests use. `url` is the server's address without a path, `http://` only; `api_key` is optional
  and sent to it as a bearer token.
- A POST under `/v1/` that names such a model, in its JSON or in a form's `model` field, goes to that server with its
  path and body as they came, and the answer comes back as it is made. sFNX knows nothing of the endpoint, so
  embeddings, reranking, transcription or another chat model need only an entry here. A client that leaves ends the
  request there too.
- **With one or more upstreams, every POST that runs a model must name one that is here**, as OpenAI's API has it: no
  name is a 400, an unknown one a 404 (`model_not_found`). This server's own is `model_name`. Without upstreams any name,
  or none, is answered by the engine.
- `GET /v1/models` lists them after the engine's model. It does not ask whether they are up: a request to one that is
  not gets a 503 that names it, and the journal a line. One that refuses the `api_key` here (401) is a 502.
- This server's own API key and host checks come first, and its key is not passed on.
- sFNX does not start or stop these servers, and their requests are not in the Monitor tab.

`SFNX_UPSTREAMS` names a file with the same object (`{"embeddinggemma": {...}}`) for a box whose config is a shipped
one; its entries are added to the config's.

### What a request may hold

A body of 256 MiB (`STRATA_MAX_BODY_MIB`) with at most 5 million JSON values nested fewer than 128
deep; pictures as JPEG, PNG, WebP, GIF or BMP; a JSON Schema without `unevaluatedProperties` or `unevaluatedItems`
on a `$ref` that leads back to itself. Anything else is a 400 or 413 that says so.

A field of the wrong type or out of its range is a 400 that names it, on every API: nothing is converted (`"5"` is no
number, `"false"` no boolean). So are the things the server has no way to do: `n` above 1, `logprobs`, a `tool_choice` no
tool answers, `functions`, audio answers, `previous_response_id` and stored prompts, a picture in the system message, Anthropic's `output_config.format` and its own client
tools (`bash_…`, `text_editor_…`: send them with an `input_schema`). A field no API knows is ignored. What differs from
OpenAI's and Anthropic's servers without a refusal:

- files, PDFs and audio aren't read: the prompt says in their place that they were left out;
- a chat completions `file` part whose `file_id` names an uploaded picture is that picture: OpenAI's own `image_url` part
  takes no id;
- an upload cannot be downloaded again, on OpenAI's `/v1/files` either;
- `strict` on a chat completions tool is accepted and not enforced; the Responses API checks a strict tool's arguments;
- `store: true` is accepted and nothing is kept: the answer says `store: false`;
- `/v1/messages` works without `max_tokens`: the reply may then fill the context;
- a tool result with `is_error` says to the model that the call failed;
- hosted tools (web search and the like) are left out of the prompt, and the journal says so;
- `parallel_tool_calls: false` ends the reply after its first call;
- a JSON answer that fails its schema is a 502; one cut off by the token limit comes back as it is, `finish_reason`
  `length`;
- Anthropic's deferred tools are shown to the model where a tool result refers to them.

An engine that has said nothing for `STRATA_ENGINE_STALL_S` (90) and used no CPU, disk or GPU is ended, with `--batch`
too; `engine_silence_s` counts only without it. A client that takes or sends nothing for 5 minutes is let go.

The front end's own environment (names kept from Strata): `STRATA_API_KEY` and `STRATA_ALLOWED_HOSTS` (as the config's
keys), `STRATA_DEBUG=1` (each reply's raw text in the journal; the unit sets it), `STRATA_LITERAL_STOP=0` (a stop token
quoted in a code span ends the reply after all), `STRATA_PARALLEL_SOLO=0` (a lane left alone stays in its batch slot),
`STRATA_KEEP_EMPTY_TURNS=1` (keep empty assistant turns in the prompt), `STRATA_ENGINE_READY_S`,
`STRATA_ENGINE_STALL_S`, `STRATA_VISION_READY_S`, `STRATA_VISION_ENCODE_S` (watchdogs, 0 = off),
`STRATA_MAX_BODY_MIB` and `STRATA_HTTP_BACKLOG` (default 256, at least 1), `STRATA_BATCH_TRACE=1` (batch-slot trace).

## Card count

`FNX_NCARD` is a build setting: `make FNX_NCARD=n` builds for n cards (default 3, prod), and the engine refuses to start
unless exactly n cards are visible (the config's `"gpu"`). `build/ncard` records the count `build/` was made for; a
make with another count rebuilds everything. The Makefile and `src/card_split.hpp` accept 2, 3, 4, 6 and 8: the
counts that divide the 24 query heads and 48 recurrent value heads evenly, leave every card at least one 32-value block
of each expert's FF width, and need at most eight CUDA peers a card. Every layer splits by one rule
(`src/card_split.hpp`), which a static check holds to the two- and three-card splits the bases were made with:

| Cards | Recurrent heads a card (value / key) | Experts' FF slices | Query heads a card | Status |
| --- | --- | --- | --- | --- |
| 2 | 24 / 8 | 320 each | 12 | measured ([docs/benchmarks.md](benchmarks.md#two-cards-and-one-card)) |
| 3 | 16 / 6 (key heads 5 and 10 on two cards) | 224, 224, 192 | 8 | prod |
| 4 | 12 / 4 | 160 each | 6 | builds; untested on hardware |
| 6 | 8 / 3 or 4 (key heads 2, 5, 10 and 13 on two cards) | 128, 128, 96 x 4 | 4 | builds; untested on hardware |
| 8 | 6 / 2 | 96 x 4, 64 x 4 | 3 | builds; untested on hardware |

K/V is dealt by position (blocks of 4 positions, card j % n) and the vocabulary in ranges of ceil(vocab / n) tokens, the last card's
shorter, on every count.
Validating a count: [docs/verification.md](verification.md#other-card-counts).

## Model

`FNX_MODEL` is a build setting like `FNX_NCARD`: `make` (`FNX_MODEL=35b`, the default, prod) builds for
Qwen4-35B-A3B (below), `make FNX_MODEL=fnx` for Qwen3.8-Flash-Next, `make FNX_MODEL=27b` for Qwen3.8-27B, the dense model of the same family (64 layers, 48 recurrent and 16 attention,
width 5120, a 17,408-wide FFN, Q8_0 only). `build/model` records which `build/` was made for; another rebuilds
everything. Every model runs on one Engine (`src/engine_common.cu` for what they share, `src/engine_parts.hpp` for what
each brings); the 27B's layers and prompt path are `src/s27_engine.cu` and `src/s27_prefill.cu`, and its differences
in other shared files sit in `#if FNX_27B` blocks. So `bin/sfnx`, the front end, `bin/batch_test`, `bin/sample_test`
and `bin/fnx_run` serve and check it unchanged; the lab holds Flash-Next or the 35B (the 27B loads plain, ~30 s).

How the 27B splits, on two, three or four cards (`FNX_NCARD`; the Makefile refuses another count for it, as a card's
query heads would read unequal numbers of KV heads). Two and three are measured, four builds and has never run:

| What | How |
| --- | --- |
| Recurrent layers | by heads, as Flash-Next (same 16 key / 48 value heads) |
| Attention | by heads: 12, 8 or 6 query heads a card and the 2, 2 or 1 KV heads they read, K/V for every position on the card that reads them; no exchange until the output projection's sum |
| FFN | by FF width, in 32-value blocks (272 a card on two, 182 / 181 / 181 on three, 136 on four) |
| Output head | its share of the vocabulary per card |
| Draft layer | the GGUF's own nextn block (`--mtp nextn`), split as a trunk layer; its head the draft vocabulary's rows |
| Sums | three fp16 values a word around the ring (`src/s27_ring3.cuh`) |

Its settings: `FNX_KV_RESERVE_MIB` (default 1024: VRAM kept from the K/V pool for graphs, cuBLAS and the lanes' tables;
the pool takes the rest, ~490k positions at 1024), `FNX_KV_PAGES` (a pool of that many 256-position pages instead),
`FNX_PF_ROWS` (prompt chunk rows, as Flash-Next), `FNX_PF_SCORE_MIB` (the prompt attention's scores' room a card,
default 256), `FNX_PF_SCORES` (those scores as `f16`, the default, or `f32`: [docs/benchmarks.md](benchmarks.md#qwen38-27b)),
`FNX_RING_F32=1` (decode's sums as fp32 through Flash-Next's ring; it measured no closer to llama.cpp,
[docs/verification.md](verification.md#the-27b)), `FNX_PF_WINDOWS=1` (a check: a prompt through decode windows). Its
K/V is f16 (llama.cpp's default): `FNX_KV8=1` is refused, as is any of Flash-Next's settings for what the 27B has
not (experts, the arena, hyper-connections, QSA, that prompt path's knobs).

**The 35B** (`make`, `serve/sfnx.json`; prod) is Qwen4-35B-A3B at Q8_0: Flash-Next's layers at
smaller shapes (40 layers, width 2048, 256 experts a layer of FF 512, top 8; 32 value heads in the recurrent layers,
16 query heads in attention). It is Flash-Next's engine and lab, with its differences behind `#if FNX_35B`; every
Flash-Next setting applies. What differs:

- **Its draft layer is the GGUF's own** (`blk.40`, `--mtp nextn`), with Flash-Next's draft vocabulary. Its hidden input
  is normalized one hyper-connection stream at a time, as llama.cpp does for this model.
- **Its splits are uneven on three cards**: value heads 11 / 11 / 10, query heads 6 / 5 / 5 for the attention's merge
  and output projection, the experts' FF width in 32-value blocks (6 / 5 / 5). Two and three cards are measured; four,
  six and eight build and have never run.
- **Its quants**: Q8_0 (the config's: within its exactness bar on every prompt, and within 11% of UD-Q4_K_XL's
  decode), UD-Q6_K_XL and UD-Q4_K_XL (point `--native` and the vision `model` at the other's GGUF, e.g.
  `models/UD-Q4_K_XL/Qwen4-35B-A3B-UD-Q4_K_XL-00001-of-00002.gguf`), each with its own exactness bar. On two cards
  only UD-Q4_K_XL has run: Q8_0's 56 GB would leave ~2 GB a card for K/V and scratch with every expert in
  VRAM (an estimate), so it likely needs some in RAM (`FNX_EXPERT_RAM_GIB`) or a shorter context; unmeasured.
  A GGUF that stores its dense matrices (the hc reads, the mixers' projections, the shared expert, the head) in 16 bits,
  such as Unsloth's UD-Q8_K_XL, runs them as stored: F16 as is, BF16 held as F16 (exact for every value in F16's normal
  range; a value past 65504 refuses the file, values under 2^-14 round to F16's subnormals and the load line counts
  them), read on f32 activations in decode and on f16 in prompt reading (as llama.cpp's cuBLAS path); each matrix by its
  own type, so a Q8_0 hc down beside a BF16 hc up (as in the UD-Q8_K_XL) runs too. Those matrices are read in full every
  token, so such a file decodes slower than Q8_0 (the UD-Q8_K_XL: 356 / 167 / 138 tok/s on the edit, code and prose,
  against Q8_0's 487 / 244 / 187). Its draft layer's experts, if 16-bit, are rounded to Q8_0 (the draft only picks which
  tokens are tried; the main layers check them). F32 dense matrices are refused. Other types are refused as they load,
  naming what they hold that the engine cannot run (`src/moe_types.hpp` lists the experts' types). The 27B runs Q8_0
  only.
- **Its experts' down matrices** (Q5_K and Q6_K in the UD-Q4_K_XL) are repacked at load into split-friendly layouts of
  the same values (`tools/ks_check.cpp` checks the repack against the GGUF's own dequantization).
- **Every expert sits in VRAM by default** (`FNX_EXPERT_RAM_GIB` defaults to 0 here: Q8_0 takes ~11 GiB of experts a card
  on three, UD-Q4_K_XL ~7). A box with less VRAM can put the coldest in RAM, ranked by
  `data/expert-routes-35b.bin`: the 35B's routing tallied while it served 61 changesets of the code-review panel
  behind Flash-Next's profile, each as a review request (their patch and reviews read, a 1,536-token reply).
- **Its references** come from llama.cpp a274a3948 or later, the first with its fused tensors and its `qwen4`
  pre-tokenizer: the reference tools and the picture encoder link `llama.cpp-qwen4/` (`make LLAMA_REF=path` for
  elsewhere), while the engine's kernels keep a37cc46's headers. The front end's tokenizer is `data/tokenizer-35b`,
  packed from the GGUF (`tools/tokenizer_pack.py`).
- **The front end** knows the 35B's chat template (its tool-call ids, its `xhigh` reasoning effort) and refuses a
  template it does not know.

### Mistral 5 Nano

`make FNX_MODEL=nano` (`serve/sfnx-nano.json`; NemoChonk-Nano-95B-A7B, GGUF architecture `nemochonk`) runs on the
shared engine with layers of its own (`src/nano_*`). Its shapes and how it divides over the cards are
`src/nano_model.hpp`: 40 blocks, 32 of them GDP (a gated delta rule of 3 updates a token, 24 heads, split by heads) and
8 MQA (16 query heads over one K/V head of 256, no rope, an indexer keeping 2,048 positions; query heads split, the K/V
replicated or split by layer), 28 with 512 experts (top 10, MXFP4, in a 768-wide latent; each expert's FF width split)
and 4 with a dense FFN, three residual streams of 3072. The build makes `bin/sfnx`, `bin/sfnx-vision-nano` (the picture
encoder), `bin/sfnx-vision` (its CPU fallback), `bin/fnx_run`, its contract's programs and tests, and refuses every other
program by name.

Point `models` at the directory containing `NemoChonk-Nano-95B-A7B/` (holding the `UD-Q4_K_XL/` shards,
`mtp-…-Q8_0.gguf` and `mmproj-F16.gguf`) and link an unmodified llama.cpp checkout at `3ea58b12` as `llama.cpp-nano/`.
`bin/sfnx-vision` stages a patched copy of `llama.cpp-nano/tools/mtmd` into `build/` via
[vision/split/mtmd.patch](../vision/split/README.md) and compiles it against that checkout's llama and ggml libraries
without modifying `llama.cpp-nano/`. On three V100s (the defaults, `ARCH=70 FNX_NCARD=3`) and on two (`FNX_NCARD=2`),
`make FNX_MODEL=nano` builds the V100 kernels and prompt schedule in `src/nano_v100/`; three cards add its compiled row
graph and window sums, and link cuBLASLt. Other architectures and card counts build the portable Nano kernels, as
`FNX_NANO_PORTABLE=1` does on V100s (to test them there).

```sh
PATH=/usr/local/cuda/bin:$PATH make -j32 FNX_MODEL=nano
serve/run.sh serve/sfnx-nano.json        # port 8080
make FNX_MODEL=nano install              # installs the systemd unit for serve/sfnx-nano.json
```

`make install CONFIG=serve/sfnx-nano.json` selects `FNX_MODEL=nano` automatically; for a renamed config, pass
`FNX_MODEL=nano` (and `FNX_NCARD=2` for two cards). The config specifies a CPU fallback if GPU encoder startup fails (set `vision.gpu` to `false` and
`vision.exe` to `bin/sfnx-vision` in a copy of the config to force CPU encoding). On two cards, or on cards other than
V100s, start from a copy without the three-card V100 flags (`FNX_NANO_MIX` and its two companions,
`FNX_NANO_SHARED_ROWS`) and size `--max-context` to the cards' VRAM. Two V100-32GB (`FNX_NCARD=2`, `"gpu": [0, 1]`) hold
262,144 positions beside the picture encoder with `FNX_EXPERT_RAM_GIB=8`, `FNX_KV_RESERVE_MIB=1024` and no
`FNX_NANO_DENSE_CACHE`. The encoder splits over the cards it sees (two cards measured, other archs never run);
`vision.cuda_device` puts it on one.

**Nano settings** (`serve/sfnx-nano.json` enables all but the stage sizes):

- `FNX_NANO_DENSE_CACHE=1`: keeps dense weights converted for prompt products; with split K/V the owner caches all query
  rows and output slices for each attention layer while verification-only copies stay Q8_0. `FNX_NANO_SHARED_ROWS=1`
  divides full chunks of the shared FFN by token row (requires the three-card `sm_70` build and `FNX_NANO_DENSE_CACHE=1`).
- `FNX_NANO_KV_SPLIT=1`: stores each attention layer's K/V on one card (two or three cards). Set it to 0 to replicate K/V
  for faster long-prompt prefill with a smaller pool ([docs/benchmarks.md](benchmarks.md#mistral-5-nano)).
- `FNX_NANO_SEGMENTS=1`: one captured graph a row count serves every split of a batched window's rows among the lanes.
  Unset, each split has a graph of its own (up to 32 held, a capture for each new one). On three V100s with split K/V it
  also lets the engine copy a long lane's pages to the other cards for parallel verification when the reply budget pays
  for it, reclaiming those copies under pressure.
- `FNX_NANO_MIX=1`: reserves separate prompt buffers so active lanes can decode during a prompt pass (three-card `sm_70`
  build, resident experts only). `FNX_NANO_MIX_WINDOWS=12` sets the decode window budget per 4,096-token pass;
  `FNX_NANO_MIX_PRIORITY=1` puts decode streams at higher CUDA priority. `FNX_PROMPT_CHECKPOINT=1` keeps a rolling
  checkpoint just before the prompt's last token for rewritten tool calls.
- `FNX_NANO_DRAFT_BATCH=1` batches draft predictions by depth across lanes, `FNX_NANO_SAMPLE_BATCH=1` extends it to
  sampled lanes, and `FNX_NANO_LANE_GRAPHS=1` captures CUDA graphs for additional lanes.
- `FNX_NANO_RING_PULL=0|1` (two cards): which way a window's sums cross between the cards: SM stores into the
  peer's BAR1 (`0`, the push ring) or each card reading the other's buffer (`1`, the pull ring, `k_nano_ring_pull`).
  Unset, the engine chooses from the start-up peer probe: pull when the slower direction's kernel stores measure
  under 2 GB/s, push otherwise (prod's cards: push, 5.4–7.7 GB/s; the Intel root-complex box above: pull). Pull
  does not wait on stores to a peer's BAR1, so it is several times cheaper there for wide windows, and the tokens
  are identical either way (measured 30.1 → 20.5 ms at 16 rows and 10.2 → 9.3 ms at 4 rows on the slow-store box).
  A box whose stores run at the link's rate keeps push (default); pull has not been measured on one.
- `FNX_NANO_STAGE_MIB=N` and `FNX_NANO_STAGE_BUFS=2..4`: the VRAM that prompt passes copy experts in RAM through
  (below), at most N MiB a buffer (at least 8; 0: none). With neither set, three buffers of the size the experts in RAM
  need, or as much as fits beside the context's K/V and `FNX_KV_RESERVE_MIB`. A size set by hand gets two buffers (or as
  many of `FNX_NANO_STAGE_BUFS` as fit) and is never shrunk: one too large leaves no room for the K/V, and the engine
  refuses to start. Refused by the three-card V100 build, which has none.

`SFNX_VISION_SPLIT=1` is for llama.cpp's encoder on the GPUs (`vision.exe` as `bin/sfnx-vision`): it puts Pixtral's 30
layers 9 / 9 / 12 on GPUs 0, 1 and 2 (requires `vision.cuda_device` unset so the encoder sees all three GPUs).

- **What it runs**: Unsloth's UD-Q4_K_XL (dense matrices Q8_0, experts MXFP4) with its draft block from
  `mtp-…-Q8_0.gguf` (`--mtp`), f16 K/V (`FNX_KV8` refused), fp16 sums. Two and three cards are measured; 4, 6 and 8
  build and have never run. A file whose dense matrices are not Q8_0, or whose experts are not MXFP4, is refused as it
  loads, naming the tensor.
- **Its prompt path** reads passes of two 2,048-row chunks (2,560 on two cards), the second on buffers of its own, each
  layer's sums on the copy engines so one chunk's sum runs beside the other's compute. `FNX_NANO_STAGES=1` times a
  window's or a chunk's stages on card 0 (chunks then run one at a time).
- **Draft prefill** with `--mtp` fills the draft K/V and indexer keys on each chunk's stream. The two projections
  keep the window's integer products. Only [the cache check](verification.md#mistral-5-nano) runs full draft windows
  over the prompt to verify those values.
- **Experts in RAM**: `FNX_EXPERT_RAM_GIB=G` (default 0: every expert in VRAM) keeps the coldest G GiB in page-locked RAM,
  ranked by `FNX_EXPERT_PROFILE` (default `data/expert-routes-nano.bin`: Nano's picks over 45 code-review requests of this
  repository's own files). A window copies the experts it picks into VRAM slots first (the shared CLOCK cache). A prompt
  pass of more than 256 rows copies each layer's into staging buffers while the layers before compute; shorter passes, the
  three-card V100 build and an engine with no room for the buffers (it says so as it starts) read them in place, which is
  slower. A card whose weights do not fit says so and names this setting. `FNX_ARENA` is refused (the K/V pool does not
  borrow expert slots).
- **Pictures**: `--vision` with a `vision` section naming `mmproj-F16.gguf` (Pixtral): each picture is a run of `[IMG]`
  cells, the encoder's rows with an `[IMG_BREAK]` row between rows, then `[IMG_END]`. `serve/sfnx-nano.json` runs
  `bin/sfnx-vision-nano`, every layer split across the cards ([vision/nano/](../vision/nano/README.md); it refuses
  `vision.min_tokens`), and keeps 2 GiB a card beside the K/V pool (`FNX_KV_RESERVE_MIB`).
- **The front end** knows Nano's chat template (mistral_common v15): no way to turn thinking off (a client's "none" gets
  its low level), the effort in `[MODEL_SETTINGS]`, its `[TOOL_CALLS]name[ARGS]{…}` calls, and the GGUF's sampling
  (temperature 1.0, min_p 0.005) when nothing else sets one.
- `bin/nano_probe MODEL.gguf [DRAFT.gguf]` holds a file to the contract on the CPU (every tensor's type and shape,
  every key the engine reads, a tensor it does not know refused) and prints the blocks and each card's share. Unsloth
  ships the draft block as a GGUF of its own: its output head and embeddings must be the main file's byte for byte.
  ggml-org's MXFP4 GGUF carries the draft block inside. `bin/nano_contract_test` runs the contract on the layouts of
  those files (`data/nano-layout/*.txt`, written by `tools/gguf_layout.py`) on every card count, and on copies broken
  one way at a time.
- Its references come from llama.cpp 3ea58b12 or later (Nano's support and its draft block in the GGUF): the
  reference tools link `llama.cpp-nano/`. Its tokenizer is llama.cpp's, so a prompt is `llama-tokenize -m MODEL
  --ids -p TEXT` through `tools/ids_prompt.py`: `ref/nano1.bin` (21 tokens of plain text, no chat template),
  `ref/nano_edit1.bin` (a code edit in its chat template, 641 tokens) and `ref/nano_long6k.bin` (5,999 tokens). The checks: [docs/verification.md](verification.md#mistral-5-nano).

## Engine settings

The ones that change results or are worth knowing. The rest are kernel-level tuning knobs — `grep -rn 'FNX_' src tools`
— and each throws on a value outside its range rather than clamping it.

**Experts and the arena**

| Setting | Effect |
| --- | --- |
| `FNX_ARENA=0` | turn the arena off: the pool is fixed and conversations park instead of borrowing expert memory. On unless set — prod sets nothing for it, `serve/sfnx-q8.json` sets 0 |
| `FNX_ARENA_RESERVE_MIB=N` | VRAM held back for what is allocated after the arena: the window graphs captured at first use, cuBLAS's workspaces, the lanes' page tables. The decode and prompt buffers and the draft layer are allocated before the arena is sized, so they need no share of it. Default 512: those took ~270 MiB a card on three cards and ~340 on two, through one to six lanes with batched drafts and a 114k prompt |
| `FNX_ARENA_BASE_PAGES=N` | the pool's own pages, fixed — for the checks |
| `FNX_EXPERT_RAM_GIB=N` | keep the coldest N GiB of experts in page-locked RAM. Needs `FNX_EXPERT_PROFILE` |
| `FNX_EXPERT_PROFILE=FILE` | the routing profile ranking expert coldness (`data/expert-routes.bin`; the 35B's `-35b`, Nano's `-nano`) |
| `FNX_ROUTE_COUNT=1`, `FNX_ROUTE_FILE=FILE` | tally routing to write a profile: decode and prompt picks weighted equally per byte |

**The n-gram table** (`per_layer_token_embd`: 28.8 GB in Q4_K_XL, 54.4 GB in Q8_0 builds; [docs/memory.md](memory.md#the-n-gram-table-on-disk))

| Setting | Effect |
| --- | --- |
| `FNX_NGRAM=ram` or `disk` | `ram` (default, prod): the table locked in RAM. `disk`: left on the disk and its rows read as windows need them, for a box whose RAM is short: 26.8 GiB less locked with Q4_K_XL, 50.7 with Q8_0, for ~1% of decode and ~7% of a cold prompt read on this box's NVMe, the logits byte for byte RAM mode's ([docs/memory.md](memory.md#the-n-gram-table-on-disk)). Refused on a rotational disk; the start-up log measures the disk's random reads |
| `FNX_NGRAM_CACHE_MIB=N` | `disk`: the row cache, default 256 (2.98M rows of Q4_K_XL's 90 bytes, 1.58M of Q8_0's 170). 0 turns it off, and decode's read-ahead with it (the read-ahead reads into the cache). A new prompt's rows are ~45% new to it; text that continues earlier text finds 40–50% of its new rows there |
| `FNX_NGRAM_THREADS=N` | `disk`: reads in flight, default 32 (1 to 256). On this box's NVMe a prompt's reads reached 76k/s at 32 against 66k at 16 and 83k at 128; a decode round wakes only as many as it has reads (waking all 32 for its handful cost prose ~2.5%) |

**K/V, drafts and batching**

| Setting | Effect |
| --- | --- |
| `FNX_KV8=1` | K/V rows as int8 (q8_0 groups; pooled QSA keys stay f16): ~450k positions in the f16 pool's bytes |
| `FNX_BATCH_DRAFTS=0\|lookup\|1` | what a batched window carries besides each lane's next token: one row a lane, lookup drafts only, or lookup plus the draft layer (default). The plan is `src/batch_plan.hpp` |
| `FNX_MTP_EXPERTS=q2_0` | the draft layer's experts as Strata's Q2_0 build instead of the Q4_0 made from the BF16 checkpoint: 59% of new code's drafts accepted against 63% |

**The prompt path**

| Setting | Effect |
| --- | --- |
| `FNX_PF_ROWS=N` | a prompt's rows per chunk: a multiple of 16 up to 8,192, default 4,096 (prod). ~20% faster than 1,024 past 1k tokens, for ~1.1 GiB more a card |
| `FNX_PF_PASS=N` | chunks of 1,024 rows through each layer before the next: default 4 with an expert cache, 2 without, at most 8 |
| `FNX_PF_STAGE_MIB=N` | each of the two VRAM stages that hold a layer's experts not in a slot while the layer before computes (default 384) |
| `FNX_PF_STAGE_ROWS=N` | reads shorter than this take the experts in place instead of staging them (default 2,048) |

**Sums between the cards**

| Setting | Effect |
| --- | --- |
| `FNX_RING_F32=0` or `1` | decode's sums between cards as fp16 pairs (0) or fp32 (1); the prompt path's stay fp16. Default 0 on every count: fp32 costs ~30% of one request's decode on two cards (lab: new code 141 → 98 tok/s, prose 113 → 90). fp32 is the more exact: on three cards it takes the code prompt's KL from 5.75e-4 to 4.38e-4, both within the bar; on two, fp16 pairs leave code and edit slightly over the exactness bar (code KL 7.5e-4 against 6.1e-4, fp32 5.7e-4; edit 7.1e-6 against 5.2e-6, fp32 3.1e-6), with the same top-1 as fp32 on every prompt, so `exact base` there passes only with 1. Four, six and eight are unmeasured; each hop rounds a partial sum to f16 again, so their KL with 0 is the first thing to check |

**Context past the trained 262,144**

| Setting | Effect |
| --- | --- |
| `FNX_ROPE_SCALE=S` (`--rope-scale S` in a config's args) | YaRN over the trained length, as llama.cpp's: `--max-context` may reach the GGUF's `context_length` (262,144) × S, and the engine refuses more — and more than 262,144 unscaled. Off by default (1 is off too). It changes the rotary at every position, so it costs some quality on every request, short ones included ([docs/verification.md](verification.md#rope-scaling)): set it only when the length is needed. The K/V pool does not grow with it ([docs/memory.md](memory.md)) |
| `FNX_YARN_ORIG_CTX=N` | the trained length YaRN scales from in place of the GGUF's `context_length`; only with `FNX_ROPE_SCALE` |
| (the GGUF's own YaRN) | a model whose GGUF sets `rope.scaling.type` yarn runs scaled by its `factor` from its `original_context_length` with no setting, as llama.cpp runs it; `FNX_ROPE_SCALE` and `FNX_YARN_ORIG_CTX` may repeat those values and are refused if they differ (`FNX_YARN_ORIG_CTX` past the trained length is refused too). A rotary sFNX cannot follow is refused at load (`src/rope_gguf.hpp`, tested by `bin/gguf_test`): another scaling type with a factor that scales — a factor with no type included, which llama.cpp takes as linear — llama.cpp's other rope keys at values that are not its defaults, a section order other than tyxz, a `rope_freqs` table |

**The lab**

| Setting | Effect |
| --- | --- |
| `FNX_LAB_TIMEOUT=N` | a command's watchdog in seconds (default 600) |
| `FNX_LAB_GDB=1` | run the worker under gdb |

**Start-up checks**

| Setting | Effect |
| --- | --- |
| `FNX_SKIP_BAR1_CHECK=1` | do not refuse a card whose BAR1 is smaller than its memory ([Boot requirement](#boot-requirement)): for a card whose peer access needs no BAR1 that large |

## Boot requirement

The engine checks every card as it loads, before it places anything on one (`src/card_check.hpp`, tested by
`bin/card_check_test` against real cards' numbers and sysfs), so a card it cannot use stops the load in seconds,
naming the card, rather than after the weights are on the cards.

The ring writes between cards, so every card's IOMMU group must be an identity domain. The engine refuses to run
otherwise: *`the ring's writes between cards need identity domains; boot with iommu=pt`*.

Every card must also be a CUDA peer of every other, not only of its ring neighbours: the prompt path's attention
exchange copies into every card and sets flags there. The engine enables peer access for every pair at start and stops
with `peer access` if one is refused (`nvidia-smi topo -p2p r` shows which pairs can). On this box (two sockets, the
cards on separate root ports) every pair can, with `iommu=pt`.

CUDA allowing peer access does not prove a link carries data, so before the first window the engine writes 512 KiB
from each card into a buffer on every other card, by a kernel's stores as the ring makes them (timed) and once by the
copy engines as the prompt path copies (not timed), and watches for every word on the receiving card
(`src/peer_probe.cu`; first it checks on each card that its watcher can fail, against words nobody wrote). A pair whose
words do not all arrive within a second (lost, misplaced, or under 0.5 MB/s) stops the engine with a line naming the
pair and how it was written, and how to leave the card out. A link that wedges a card can still leave it hung or, as
one did at a tester's, reset the host; when the probe sees a card still running or faulted it prints that and ends
the process at once, as nothing on the card can be freed safely. Otherwise the engine prints one line with the kernel
stores' rates (*`fnx: kernel stores between the cards: N pairs, A to B GB/s (512 KiB a pair)`*) and a warning for each
pair under 1 GB/s: the engine still runs, the tokens the same but slower, and the warning names the link to check.
On prod's V100s (PCIe Gen3) the probe measures 5.4 to 7.7 GB/s a pair, 68–97 µs per 512 KiB: 31 lab starts on
2026-10-28, the same band before its waits were bounded (16, 5.4–7.7) and after (15, 5.7–7.7), and 6.8 to 7.3 at
prod's first start on the probe's build (`c486d82`). On a tester's RTX 3090s (Gen4) `tools/p2p_store.cu` measured
~47 µs, ~11 GB/s. What the probe proves is that the words arrive, at its own buffers: not the flag-after-data
ordering the ring also relies on, and not the ring's addresses, so a fault that depends on either can still pass.

**Slow kernel stores into a peer's BAR1 on some root complexes.** One box (a 2018 Xeon W-2145, two V100-32GB cards on
separate Sky Lake-E root ports, Gen3 x16, `iommu=pt`, identity domains, 32 GiB BAR1, peer access OK, `nvidia-smi topo
-p2p r` all OK) measured 0.59–0.91 GB/s sustained for SM kernel stores into a peer's memory (1.2 GB/s for the probe's
512 KiB; `tools/p2p_store` 429–452 µs) while peer **reads** (`ld`/`__ldcg` from the other card's memory) and
copy-engine `cudaMemcpyPeerAsync` both ran at **~10 GB/s** on the same pairs. Plain and volatile stores, 16-byte
stores, `st.global.wt`, grids 40–320 all measured the same 0.6–0.9 GB/s; clearing the root ports' ACS redirect /
upstream-forward bits (and restoring them) changed nothing, so this is the platform's peer-store path, not the code.
It sits just above the probe's 1 GB/s warning, so the probe reports the slow rate and the engine still runs. The
push ring waits on those stores, so a wide window costs far more than its bytes: on that box `fnx_run rows` gave
30.1 ms for 16 rows and 10.2 ms for 4, against 20.5 ms and 9.3 ms with peer reads (`FNX_NANO_RING_PULL=1`; tokens
the same). On boxes whose stores run at the link's rate (prod's 5.4–7.7 GB/s) the push ring should be the faster of
the two and the default stays push (not measured on prod's box). To tell a link's store path from its read path on a
box that measures low, time the probe's stores against `tools/p2p_store`/`cudaMemcpyPeerAsync`: equal readings mean
the link itself.

Every card's BAR1 must cover all its memory: the ring's stores into a card go through it. The engine reads each card's
BAR1 from `/sys/bus/pci/devices/<bdf>/resource` (readable by anyone on a standard kernel; one that hides it stops the
load at that path) and refuses a smaller one, naming the card and both sizes. A V100-32GB's BAR1 is 32 GiB, all of
it, so prod's cards pass. `FNX_SKIP_BAR1_CHECK=1` skips this check alone, and the engine says so as it loads.

## Other GPUs

`ARCH` is a build setting like `FNX_NCARD`: the compute capability the kernels are built for, default 70 for prod's
V100s, and `build/arch` records the one `build/` was made for (another rebuilds everything).

| `ARCH` | Cards | Status |
| --- | --- | --- |
| 70 | V100 | prod |
| 86 | RTX 3090, A6000, A40 | run on RTX 3090s at a tester's; logits not yet checked ([docs/verification.md](verification.md#rtx-3090s)) |
| 80, 89, 90, 100, 120 | A100; RTX 4090, L40S, RTX 6000 Ada; H100; B200; RTX 5090, RTX PRO 6000 Blackwell | every object compiles (nvcc 12.9); never run |
| 75 | Turing | refused: the prompt path's recurrent kernel takes ~73 KB of shared memory a block, Turing gives 64 |

What a card must be beyond its arch is checked when the engine starts, not at build. As the model loads, the engine
refuses a card that is not the build's arch exactly (the driver would otherwise compile the kernels' PTX for it at
load, unchecked); before the first window it tries every link ([Boot
requirement](#boot-requirement)). On the arches that never ran, the one Volta-tuned instruction the experts use
(`mma.sync.m8n8k4`, `src/moe_mma.cuh`) compiles, and NVIDIA's PTX documentation says it runs on later arches,
possibly much slower: speed there is unknown until measured. llama.cpp's libraries are built for the same arch, and a
make of the encoder or the reference tools stops if `llama.cpp/build/bin/libggml-cuda.so` holds kernels for another
arch or llama.cpp was configured with another nvcc version. `CUDA=/opt/cuda-12.9` takes nvcc, CUPTI and llama.cpp's compiler from a toolkit
somewhere other than `/usr/local/cuda`; `build/cuda` records the nvcc and its version, so another rebuilds everything.

RTX 3090s have run sFNX at a tester's (four cards, PCIe Gen4, AMD EPYC; [docs/verification.md](verification.md#rtx-3090s)).
What they needed:

- **Peer access.** GeForce drivers refuse it between cards; the tester ran the open kernel modules with the community
  P2P patch (aikitoria's fork of open-gpu-kernel-modules, driver 595.84).
- **Resizable BAR at full size on every card.** The patch maps a pair only when both cards' BAR1 covers their memory.
  With a smaller one `cudaDeviceCanAccessPeer` still says 1 and `nvidia-smi topo -p2p` still says OK, but stores
  between the cards are lost: the ring hung, and a probe through such a mapping reset the tester's host. The engine's
  BAR1 check (above) refuses such a card. `nvidia-smi -q | grep -A3 "BAR1 Memory"` shows the size; if
  `lspci -vvv -s <bus>`'s Resizable BAR lists nothing as large as the memory, no BIOS setting fixes it: the card
  needs a ReBAR VBIOS from its maker (one of the tester's four did).
- **CUDA 12.9.** With 12.8 and driver 595 the engine hung in `cudaGraphInstantiate` at start.
- **Fewer experts in VRAM.** 24 GB cards hold less than 32 GB ones: `FNX_EXPERT_RAM_GIB` with
  `FNX_EXPERT_PROFILE` ([docs/memory.md](memory.md)); 28 GiB on three cards, 12 GiB on four at 262,144 context with
  `FNX_KV8=1`. More is not always better: a card needs at least 2 x 16 x 10 = 320 resident slots a pool, so 42 GiB in
  RAM on three cards was refused. At 131,072 context on three cards a window graph ran out of memory at its first
  capture; the tester fixed the K/V pool's own pages instead (`FNX_ARENA_BASE_PAGES=366`). The setting for that is a
  larger `FNX_ARENA_RESERVE_MIB` (512 was measured on V100s, not on 3090s); `FNX_ARENA_BASE_PAGES` is for the checks.

Such a box's config belongs outside the checkout (above: *Your own config*), with its `"gpu"` list and, for a
toolkit outside the library path, `"lib_dirs"`.

## Where this API differs from Strata's

- `logit_bias` is refused — the engine does not offer it, so the front end refuses the request.
- Not there: disk sessions (`POST /slots/0?action=save|restore`), `POST /v1/vram`, image generation, the MCP
  endpoint, Prometheus metrics, load/unload and idle unloading, model aliases, CORS, the settings view (`/config`).
  `GET /metrics` is the Monitor tab's JSON.
- The monitor's times (`/api-monitor`, `GET /api/requests`) count from the request's first byte. `request_s` ends when
  the last of the model's output was handed to the network, and is null when none was or the client left before it;
  `/metrics` has it for each finished request while the monitor is on.
- A request's `strata_prefix`, `strata_tune` and `experimental_speed_projection` are not read.
- An engine that crashes is started again by the next request; there is no other loading or unloading.
