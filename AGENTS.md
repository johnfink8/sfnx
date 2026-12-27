# sFNX development

sFNX is a from-scratch CUDA inference engine for one family of models (Qwen4-35B-A3B at Q8_0 in prod, the default
build; Qwen3.8-Flash-Next, the engine's first; Qwen3.8-27B) on one kind of box: three Tesla V100-32GB cards on PCIe
Gen3 with no NVLink (sm_70, CUDA 12.9, gcc 14). It splits **every layer** across all three
cards (experts by FF width, recurrent heads, K/V by position, the vocabulary) so one request uses all three cards'
memory bandwidth at once, with a PCIe ring in place of NVLink, and serves the model through its own OpenAI/Anthropic
front end. `README.md` is the short version; `docs/` holds the design, the memory layout, the measurements,
the verification and the settings.

## Layout

- **`src/`**: the engine. CUDA kernels and headers (`.cuh`), `engine.cu`, `prefill.cu`, `model.cpp`, `session.cpp`,
  `batch.cpp` (batched windows with drafts), `batch_plan.hpp` (their row plan), `card_split.hpp` (how a layer
  divides over the cards, for any supported count), `pf_ring_plan.hpp` (the prompt path's ring steps),
  `card_check.hpp` (what a card must be for the build: arch, BAR1, checked as the model loads),
  `peer_probe.cu` / `.hpp` (every link written and watched before the engine uses it, and the report and failure text
  it prints). `kernels.cu`
  compiles as nine objects (`-DFNX_KPART=0..8`), each holding its share of the launchers.
- **Three models, one Engine** (`engine.hpp`): `engine_common.cu` holds what does not depend on the model (lanes and
  pages, windows over one lane or many, commits, saved states, the draft layer's window, the sampler's candidates, the
  window graphs), written against `engine_parts.hpp`; each model brings its per-card buffers and the few helpers that
  header names (`engine_impl.hpp` for Flash-Next and the 35B, `s27_impl.hpp` for the 27B), its layers and embeddings (`engine.cu`,
  `s27_engine.cu`) and its prompt path (`prefill.cu`, `s27_prefill.cu`; their shared checks and ring conversions in
  `pf_common.cuh`). `owned.hpp` is the release list every engine registers on. A third model is a third header and
  engine file.
- **The 35B** (`make`, the default and prod; Qwen4-35B-A3B, docs/config.md "Model"): Flash-Next's engine and lab at the
  35B's shapes, its differences in `#if FNX_35B` blocks (its draft layer from the GGUF, uneven splits on three cards,
  the Q5_K / Q6_K down matrices repacked at load: `quant_host.hpp`, checked by `ks_check`). Its references come from
  llama.cpp a274a3948 (`llama.cpp-qwen4/`, `LLAMA_REF`), its front-end tokenizer from `tokenizer_pack.py`.
- **The 27B** (`make FNX_MODEL=27b`, Qwen3.8-27B dense, docs/config.md "Model"): `s27_attn.cuh` (head-split paged
  attention), `s27_ring3.cuh` (its sums); its differences in shared files (the loader, the kernels, the planner) sit
  in `#if FNX_27B` blocks. Its tools: `s27_run` (a prompt and greedy decode with drafts), `s27_ring_test` (its sums,
  timed and checked), `s27_probe` / `s27_bw_probe` (the weight-reading floor), `s27_cmp.py` (a layer dump against
  llama.cpp's), `s27_detok.py`, and `s27.sh` (runs any of them, and the checks, with the memlock limit).
- **Mistral 5 Nano** (`make FNX_MODEL=nano`, `serve/sfnx-nano.json`, docs/config.md "Model"): the shared engine with
  Nano's layers. `nano_engine.cu` (its windows, lanes and draft block: `nano_layers` enqueues a window or a prompt
  pass), `nano_prefill.cu` (passes of two 2,048-row chunks, the second on the twin buffers `cbh_`, sums by
  `pf_ring_run`), `nano_kernels.cu` (GDP, MQA and its indexer, the MXFP4 experts, the radix top-2,048),
  `nano_ring.cuh` (a window's sums), `nano_impl.hpp` (a card's buffers); `nano_model.hpp` / `nano_model.cpp` (its
  shapes, every tensor and key it reads, the card split), `nano_layout.hpp`. Its tools: `nano_probe` (a real file on
  the CPU), `nano_contract_test` (`data/nano-layout/`, whole and broken), `nano_top_test` (the top-2,048 against a
  sort), `fnx_run prompt` (prompt reading speed), `ids_prompt.py` (a prompt from `llama-tokenize --ids`, as its
  tokenizer is llama.cpp's); `FNX_NANO_STAGES=1` times the stages. Its references link `llama.cpp-nano/` (3ea58b12 or
  later); `ref/nano_*.bin` are its prompts, `serve/solo_decode.sh` takes a Qwen GGUF for the Qwen-token bench prompts.
- **`tools/`**: `sfnx.cpp` is the engine process (a line protocol on stdin, `sfnx_input.hpp`); `fnx_run.cpp` is the
  lab harness; `fnx_hold` / `fnx_lab` + `lab.sh` are the lab; the `*_test` programs and `*_check.sh` scripts are the
  checks (they share `labenv.sh`); the `*_probe` / `*_bench` programs measured the hardware the design rests on.
- **`front/`**: the server, `bin/sfnx-front` (chat completions, responses, `/v1/messages`, tools, pictures in): a thread a
  request, async only in `http.rs` (hyper); `service.rs` runs a request, `engine/` holds the engine process and its
  slots. `fake/` is a scripted engine with the checks that need one; `web/` is the web UI, compiled in. Ported
  from Strata's `serve/` (MIT, `front/LICENSE`).
- **`serve/`**: configs (`sfnx.json` is prod; `sfnx-q8.json`, `sfnx-gap.json`, `sfnx-pool.json` for the checks), the
  systemd unit, run scripts and served tests.
- **`vision/`**: the picture encoder process, on llama.cpp's mtmd.
- **`ref/`**: reference prompts (`*.bin`, token ids), the llama.cpp reference tools and their comparison scripts.
- **`data/`**: the tokenizer, the draft vocabulary, and `expert-routes.bin` (expert use tallied over an agentic
  code-review panel; it ranks which experts go to RAM; `expert-routes-35b.bin` the 35B's, over the same panel's
  changesets; `expert-routes-nano.bin` Nano's, over 45 code-review requests of this repository's files),
  `tokenizer-35b/` and `tokenizer-nano/` those models' tokenizers and templates, `nano-layout/` Nano's GGUF layouts.

## Who uses it, and what it may assume

The box serves a trusted LAN: pi sessions, review panels, one operator. **No auth, no sandbox, no untrusted input**:
the GGUFs, configs and prompts all come from the operator. Missing authentication or input validation is not a
finding; a hidden *failure* is.

The bar is correctness first: logits match llama.cpp to the same tolerance as llama.cpp's own CPU backend, on text and
pictures, at temperature 0, and in distribution when sampled with drafts. For the 27B, whose two llama.cpp backends
agree 5–30x more closely than Flash-Next's, the tolerance is the widest of llama.cpp's own ways of running it (its
CPU backend, its CUDA with and without int8 products of quantized activations: docs/verification.md, "The 27B"), and
the 35B's the same way ("The 35B"). `docs/benchmarks.md` is the contract; a
change that silently moves them is a regression. Prod's settings are the code's defaults; environment settings exist
to try better ones, and a new behaviour lands off by default until the GPU checks below pass.

## Building

```sh
PATH=/usr/local/cuda/bin:$PATH make -j32 lab bin/sfnx   # ~2 min from scratch
make -j32 test-bin                                     # the test programs
make ref                                               # llama.cpp's reference tools
make trace                                             # the CUPTI tracer (tools/trace/) for lab.sh trace
```

- Every path in `serve/*.json`, the scripts and the unit is the checkout's (a config's relative `cwd` is the
  checkout, its other paths are `cwd`'s). The GGUFs come through `models`, a link to the built model's folder (its
  quants' folders and `mmproj-F16.gguf`). `tools/model_path.sh` names the build's model and default GGUF (`build/model`): the lab
  and `solo_decode.sh` load that GGUF unless told another; `labenv.sh` and the scripts sourcing it are Flash-Next's and
  refuse another build. Flash-Next is `make FNX_MODEL=fnx` with
  `serve/sfnx-fnx.json` and the other Flash-Next configs.
- llama.cpp at a37cc46 lives in `llama.cpp/` (a checkout or a link; `make LLAMA=path` for elsewhere), built with
  CUDA for the build's `ARCH` by the Makefile on first use. It supplies ggml headers, the picture encoder's libraries and the
  reference tools.
- `ARCH=86` builds for RTX 3090s and `CUDA=path` takes another toolkit (`docs/config.md`, "Other GPUs"); prod is the
  default 70. An sm_86 build has run only at a tester's, its logits unchecked (`docs/verification.md`, "RTX 3090s");
  80, 89, 90, 100 and 120 build and have never run; 75 is refused.
- The engine programs and the lab's library link one set of position-independent objects in `build/`.
- **Building writes `bin/sfnx` in place: stop the service first** (`sudo systemctl stop sfnx`), or build in another
  worktree.
- A change to the loader (`model.*`, `card_split.hpp`, `gguf.*`, `store.*`, `tools/lab_proto.hpp`) changes the lab's
  wire stamp: the running holder refuses new workers until `tools/lab.sh unload` + `start`.
- Made locally, not in git: `models` and `llama.cpp` (links), `data/mtp-rt/` (the draft layer's runtime files,
  `tools/mtp_experts.py` from the BF16 checkpoint), `ref/lgr/` (llama.cpp's logits, `make ref` then
  `ref/fnx_logref`), `.venv` (the helper scripts'). A second worktree links all five from the main checkout.

## The GPUs: one user at a time

The service holds nearly all VRAM. **While it serves, nothing else may open a CUDA context**: no `bin/*` programs, no
`tools/lab.sh`, no `kbench` or `ncu`. Compiling, reading `/metrics` and logs, and CPU tests are fine. Stop the service
for GPU work and start it again when the work is done.

The lab (`tools/lab.sh`, usage at its top) holds the model once (`fnx_hold`, which leaves the n-gram table on the disk
for its workers to place by their own `FNX_NGRAM`, so a model on a spinning disk is refused at the holder) and runs `fnx_run`'s commands in a
worker, so a code change costs a library rebuild and `cmd reload`, not a model load. `set VAR=value` / `unset VAR`
start a new worker with the setting, kept for its replacements. `lab.sh cmd` (and so `exact`, `batch`, `decode`, `trace`)
exits with the worker's result code. The lab shows the build as many cards as it was made for (`build/ncard`). For
another count n (2 measured; 4, 6, 8 build but have never run, `docs/verification.md` says how to validate them):
`make FNX_NCARD=n lab` and a lab directory of their own (`FNX_LAB_DIR=/tmp/fnx-lab-$UID-${n}card` on every `lab.sh`
call), since their bases differ from three cards'; switching counts rebuilds everything.

Measure speed with `lab.sh decode` (edit1 and code1 greedy, prose2 and code1s with prod's sampling, seeds fixed) and
`lab.sh batch`; trace with `lab.sh trace`. A `kbench` win is not a win until the real window shows it. Sample GPU
utilization and power in every speed run. Mid perf push, measure speed only; run the exactness checks once the push is
done.

The 27B (`make FNX_MODEL=27b`, its own worktree: switching models rebuilds everything) has no lab: its checks load it
plain (~30 s) through `tools/s27.sh` (the memlock limit the loader needs, and this shell's `FNX_*` settings):
`tools/s27.sh bin/fnx_run models/Q8_0/Qwen3.8-27B-Q8_0.gguf exact` (and `decode`), `tools/s27.sh bin/batch_test MODEL
nextn data/draft_vocab_en.bin 64 ref/long2.bin ref/code1.bin ref/long2.bin`, `SAMPLE_TEST_LANES=3 tools/s27.sh
bin/sample_test MODEL nextn data/draft_vocab_en.bin ref/open1.bin 600 24`; serving through `serve/sfnx-27b.json`.
Its llama.cpp references (docs/verification.md, "The 27B") are made locally like the rest of `ref/lgr/`.

## The checks (on the GPU, before merging engine changes; the full inventory: `docs/verification.md`)

| Check | What it proves | How it fails |
| --- | --- | --- |
| `lab.sh exact` | logits within the bar against llama.cpp CUDA (code, edit, a 62k prompt, the logo picture), byte for byte against the base, 1 / 2 / 3 / 11 / 16-row windows identical to 5-row ones. Two cards' default fp16 sums are slightly over the bar on code and edit: judge a two-card build with `tools/lab.sh start "" "-E FNX_RING_F32=1"`. With `FNX_ROPE_SCALE` the llama.cpp comparison is against a scaled teacher and measured, not held to the bar (docs/verification.md, "Rope scaling") | `FAIL: ...`, exit 1 |
| `lab.sh exact base` | writes a new base, only when every prompt passes; `MODEL-base.id` records the build | `NOT written`, exit 1 |
| `lab.sh batch` | batched windows (with their drafts) give each lane its tokens alone | MISMATCH, exit 1 |
| `bin/sample_test` | speculative sampling matches plain sampling in distribution | MISMATCH, exit 1 |
| `bin/topk_test`, `bin/batch_plan_test`, `bin/sfnx_input_test`, `bin/picture_rows_test`, `bin/pf_ring_plan_test`, `bin/rope_test`, `bin/card_check_test`, `tools/build_guards_check.sh` | the top-k ties, the batched row planner, the engine's stdin handling, the file a prompt's pictures come in, the prompt path's ring steps on every supported count, YaRN's constants against ggml's, the card checks at load against real cards' numbers and sysfs, the link probe's report and failure text, the Makefile's checks of ARCH and FNX_NCARD (the last seven programs CPU only) | non-zero exit |
| `bin/ple_test MODEL.gguf ref/long64.bin ref/edit1.bin` | `FNX_NGRAM=disk`'s rows against the mapping's, byte for byte (CPU, beside a serving engine) | `MISMATCH`, exit 1 |
| `serve/api_smoke.py`, `serve/image_test.py` | the API surface and pictures through the front end | `N failed` |
| `cargo test --manifest-path front/Cargo.toml -- --include-ignored`, `front/fake/stress.py` | the server (CPU only) | non-zero exit |

CI (`.github/workflows/ci.yml`, every PR and push to main, no GPU) builds `lab bin/sfnx test-bin` for sm_70 on every
card count, sm_86 on three and four and every other arch on three, the 35B on sm_70 and every card count, the 27B's
programs (`make FNX_MODEL=27b`) on sm_70 and two, three and four cards, and runs the CPU-only checks above and the server's tests. The GPU rows stay the author's and the lead's to run.

Bases live in `/tmp/fnx-lab-$UID`, which a reboot empties: regenerate them with the previous build before judging a
new one.

## Deploying

The service runs from this checkout (`serve/sfnx.json`, `serve/sfnx.service.in`, port 8080; `make install` installs the
unit, `make install CONFIG=path` with another config, kept outside the checkout). After merging to main: stop the unit, `make -j32 lab bin/sfnx`, start it (~60 s warm), then
`serve/api_smoke.py http://127.0.0.1:8080`, `serve/image_test.py http://127.0.0.1:8080/v1` and
`serve/solo_decode.sh`. Rollback: the previous main commit, rebuilt the same way.

## Conventions

- Commits: one terse, informal line that hints at the move, no trailers.
- Code reads like the code around it: comments say why (with measurements), never history. Fail loudly: no silent
  defaults, skips or swallowed errors; a fused or fast path checks its preconditions on the host and throws outside
  the shapes it was compiled for.
- No `.bak` copies (git is the rollback). Never `rm` a path built from a variable: delete by literal path (`unlink`
  for one file). Never `pkill -f` with the pattern on your own command line.
- Parallel agents work in separate git worktrees on their own branches, each told which files the others own; the
  lead merges, runs the checks above, and only then moves master and restarts the service.
- Docs: plain words and measured numbers, with what they were measured on. Nothing new named "strata".
