# sFNX

<p align="start"><img src="front/web/sphynx.svg" width="96" alt="sFNX"></p>

**Qwen4-35B-A3B at 497 tokens a second on a code edit, for $1,800 of used GPUs.**

Three Tesla V100-32GB cards at ~$600 each, on PCIe Gen3 with no NVLink. Six conversations at once, each holding the
full 262,144-token context, served by sFNX's own OpenAI chat and responses, Anthropic messages, tools and picture
front end (`front/`). Unsloth's Q8_0 in prod, every expert in VRAM. sFNX was built for Qwen3.8-Flash-Next, which
still runs on the same engine ([below](#flash-next)); the 35B is its architecture at smaller shapes.
sFNX also runs [Mistral 5 Nano](#mistral-5-nano) (1,048,576 context, overlapping prompt reads and decode, split picture encoder).

**Every layer is split across all three cards**, so one request reads weights from all three cards' memory at the same
time. Splitting by layers — llama.cpp's default — passes one small activation per card boundary and works over any
link, but for one request the cards take turns: two of three idle. Splitting every layer buys all three cards'
bandwidth and costs a sum across them twice per layer, which NCCL cannot pay for over PCIe. So sFNX does the sums
itself: GPU threads storing into the next card's memory inside the window's CUDA graph, around a ring. Engines that
split tensors assume NVLink, and split attention by heads, which needs 2, 4 or 8 cards — not 3.

| What it splits | How |
| --- | --- |
| Experts (256 a layer; Flash-Next's 512) | each expert's FF width, in 32-value blocks: 6 / 5 / 5 (Flash-Next's a third each) |
| Recurrent (Gated DeltaNet) layers | value heads: 11 / 11 / 10 (Flash-Next's 16 a card) |
| Attention K/V | by position: blocks of 4 dealt round-robin, partial results merged |
| Output head | a third of the vocabulary per card |
| Copied on every card | hyper-connection mixes, router, embeddings |

## Speed

Q8_0 at prod's config (`serve/sfnx.json`), one request through the server (`serve/solo_decode.sh` on prod) unless the
row says otherwise. Every run behind these numbers, with its method:
[docs/benchmarks.md](docs/benchmarks.md#qwen4-35b-a3b).

| Workload | |
| --- | --- |
| Code edit, greedy | 491–497 tok/s |
| New code, greedy | 239–242 tok/s |
| Prose, prod's sampling | 184–191 tok/s |
| Six conversations decoding at once, with drafts (`tools/lab.sh batch`) | 387 tok/s combined |
| Prompt reading: 8k / 32k / 62k tokens (`tools/lab.sh read`) | 5,994 / 5,941 / 5,695 tok/s |

llama.cpp decodes the 35B at 76 tok/s on these cards (UD-Q4_K_XL, its layer split, no drafts). Q8_0's logits are
within the widest gap between llama.cpp's own ways of running it on every prompt of the checks
([docs/verification.md](docs/verification.md#the-35b)). Its other quants: [below](#the-35bs-quants). The headline's 497 is the top of
three greedy code-edit runs; a range is the spread across runs, not a confidence interval.

**Follow-up turns.** The server is Rust (`front/`), which matters most to agents that send many small turns over a long
cached conversation. On Mistral 5 Nano, the first token of such a turn comes after 106 ms at 30k tokens and 126 ms at 74k;
the Python server before it took 219 and 378 ms ([docs/benchmarks.md](docs/benchmarks.md#cached-follow-ups-and-the-servers-own-time)).

**Coming from Flash-Next:** `make` builds the 35B and `serve/sfnx.json` serves it. Flash-Next is
`make FNX_MODEL=fnx` with `serve/sfnx-fnx.json` (`make install CONFIG=serve/sfnx-fnx.json` for the unit); the
`q8`, `2card`, `4card`, `gap` and `pool` configs are its too. A build loads only its own model's GGUFs, and says so.

## Flash-Next

Qwen3.8-Flash-Next UD-Q4_K_XL at its config (`serve/sfnx-fnx.json`, prod until 2026-12-04), one request through
the server unless the row says otherwise ([docs/benchmarks.md](docs/benchmarks.md)). The sections after it, up to the
27B's, measure Flash-Next.

| Workload | |
| --- | --- |
| Code edit, greedy | 367–382 tok/s |
| New code, greedy | 200–229 tok/s |
| Prose sampled at temperature 1.0 | 139 tok/s |
| Six conversations decoding at once (1k-word prompts) | 280–291 tok/s combined, ~47 each |
| The same six with ~160k tokens of context each | 237.6 tok/s combined, ~40 each |
| 114k-token prompt, cold read | 3,373 tok/s |
| Warm turn (+2k on a 30k conversation), first token | 0.95 s median |

A range is the spread across runs, not a confidence interval; 382 is the top of three greedy code-edit runs.
The gap between the first row and the third is the drafts: one verify window costs about the same
whether it accepts one token or sixteen, and code drafts where prose does not.

## Fewer cards

Three cards are what sFNX is made for. It also builds for **two** (`make FNX_NCARD=2`, `serve/sfnx-2card.json`): each
layer split in halves, a third of the experts in RAM, chosen by the engine at start. Ahead of Strata on the same two
cards, by less than on three. Its sums between the cards are fp16 by default, as on three, which leaves the code and
edit prompts slightly over the exactness bar (code KL 7.5e-4 against 6.1e-4, edit 7.1e-6 against 5.2e-6; the same top-1 as fp32) on two; `FNX_RING_F32=1` sends fp32, within the bar but with a ~30% penalty on
one request's decode:

| One request, two cards | sFNX (fp16 sums) | sFNX, fp32 sums | Strata |
| --- | --- | --- | --- |
| Code edit | 209–211 tok/s | 153–154 | 131–135 |
| New code | 137–163 tok/s | 107–112 | 94–99 |
| Prose, prod's sampling | 109–119 tok/s | 90–94 | 65–68 |
| 114k-token prompt, cold read | 42.1 s | 42.7 s | 53.7 s |

Two cards hold a third of the experts in RAM, and every expert keeps a pinned copy there, so RAM can be the limit
before VRAM: `FNX_NGRAM=disk` leaves the model's 28.8 GB n-gram table (54.4 GB in Q8_0 builds) on an SSD instead of
locked in RAM, for ~1% of decode and 7–12% of a cold prompt read here, the logits unchanged. Q8_0 as
`serve/sfnx-q8.json` serves it goes from 173 GiB resident to 123
([docs/memory.md](docs/memory.md#the-n-gram-table-on-disk)).

For **one** card, use Strata: it computes part of the experts a card cannot hold on the CPU, and was 2–3x sFNX's
decode and 4–5x its prompt reading there. Both, with the method: [docs/benchmarks.md](docs/benchmarks.md#two-cards-and-one-card).

## More cards (untested on hardware)

It also builds for **four, six or eight** cards (`make FNX_NCARD=4`; `serve/sfnx-4card.json` for four): every layer in
quarters, sixths or eighths by the same rule as two and three. Those are the counts the model's shapes allow: the
attention's 24 query heads and the 48 recurrent value heads divide evenly, every card keeps at least one 32-value block
of each expert's FF width, and every card can be a CUDA peer of every other (eight peers a card at most). Five and seven
are refused at build time; twelve would leave some cards a single FF block and needs more peers than CUDA gives;
twenty-four would leave some cards none.

**Nobody has run these counts.** They compile, and two checks run on the CPU: the split rule reproduces the two- and
three-card splits exactly and covers every head and FF block on every supported count (static checks in
`src/card_split.hpp`), and the prompt path's ring plan matches the two- and three-card step sequences and completes
consecutive sums on every supported count (`bin/pf_ring_plan_test`). Decode's sums go between cards as fp16 pairs on every count;
`FNX_RING_F32=1` sends fp32, more exact and ~30% slower on one request ([docs/config.md](docs/config.md#card-count)). How to validate a count:
[docs/verification.md](docs/verification.md#other-card-counts).

## Other GPUs (RTX 3090s at a tester's; the rest never run)

`make ARCH=86` builds for RTX 3090s (compute capability 8.6); the default, 70, is this box's V100s. `ARCH=80`, `89`,
`90`, `100` and `120` (A100, Ada, H100, Blackwell) build too, but nobody has run them; Turing (75) is refused, short of
the shared memory a prompt kernel takes ([docs/config.md](docs/config.md#other-gpus)). A tester runs three and four RTX
3090s on PCIe Gen4 with no NVLink and reports ~178 tok/s for one request on three, 152–200 on four, their own measurements on their own
prompts ([docs/verification.md](docs/verification.md#rtx-3090s)). `lab.sh exact` has not run there, so an sm_86
build's logits are not yet held to the bar.

Splitting every layer needs every card to write into every other, and GeForce drivers refuse that. The tester's box
runs a community patch of NVIDIA's open kernel modules that allows it, with Resizable BAR at full size on every card
(the patch needs it; one card needed its maker's ReBAR VBIOS), CUDA 12.9 (12.8 hung at start) and some experts in RAM
on 24 GB cards. Workstation and datacenter cards generally allow it with NVIDIA's own driver (`nvidia-smi topo -p2p r`
says for a given box). There is no fallback for a box without it: a layer split, as Strata does, runs anywhere.

The engine checks each card as it loads, before anything is placed on it, and refuses one that is not the build's arch,
sits in a translated IOMMU domain or has a BAR1
smaller than its memory. Before the first window it writes across every link between the cards and stops, naming the
pair, if anything does not arrive; a link under 1 GB/s gets a warning. What a box needs and what each refusal says: [docs/config.md](docs/config.md#other-gpus).

## The 27B (dense)

`make FNX_MODEL=27b` builds sFNX for Qwen3.8-27B, the family's dense model, at Q8_0 (`serve/sfnx-27b.json`): the same
front end, lanes, drafts, conversation cache and pictures, from an engine of its own behind the same interface
([docs/config.md](docs/config.md#model)). Every layer splits across the three cards as Flash-Next's does, except
attention, which splits by heads: the 27B's 4 KV heads let each card keep the K/V of the heads it reads.

| Workload, one request through the lab's runs unless the row says otherwise | |
| --- | --- |
| Code edit, greedy | 318 tok/s |
| New code, greedy | 157 tok/s |
| Prose, prod's sampling | 114 tok/s |
| Six conversations decoding at once, with drafts | 224 tok/s combined (`bin/batch_test`, `ref/long2` and `ref/code1`) |
| Prompt reading: 8k / 32k / 62k / 114k tokens | 2,435 / 2,264 / 1,965 / 1,602 tok/s |

Its logits are held to the widest gap between llama.cpp's own ways of running the 27B (its CPU backend, its CUDA
with and without int8 products of quantized activations), a bar 4–30x tighter than Flash-Next's. Code, the edit and
the picture are within it, with top-1 agreement of 100% / 100% / 99.5%; the 62k prompt agrees on every top-1 and sits
at 1.27x its KL. llama.cpp decodes the 27B Q8_0 at ~24 tok/s on this box, one request. On two of these cards
(`make FNX_MODEL=27b FNX_NCARD=2`) sFNX decodes the code edit at 255, new code at 133 and prose at 88 tok/s.
1Cat-vLLM run on the same two cards with the same prompts and its DFlash2 drafts gives 224, 150 and 69 on Qwen's FP8
(the bytes of Q8_0), 252, 184 and 78 on NVFP4 (31% fewer), and reads a 62k prompt at 1,421–1,470 tok/s against
sFNX's 1,511. Without drafts the two engines are within 7% (38.9 against 41.8 tok/s). Details:
[docs/benchmarks.md](docs/benchmarks.md#qwen38-27b), [docs/verification.md](docs/verification.md#the-27b).

## The 35B's quants

The default build (`make`) runs Qwen4-35B-A3B at Unsloth's Q8_0 (`serve/sfnx.json`), UD-Q6_K_XL or UD-Q4_K_XL (point
`--native` and the vision `model` at theirs): Flash-Next's layers at smaller shapes, on Flash-Next's engine, with its
own draft layer from the GGUF and every expert in VRAM ([docs/config.md](docs/config.md#model)).

| Workload, one request through the lab's runs unless the row says otherwise | UD-Q4_K_XL, three cards | UD-Q4_K_XL, two cards | UD-Q6_K_XL, three cards | Q8_0, three cards |
| --- | --- | --- | --- | --- |
| Code edit, greedy | 540–557 tok/s | 540 tok/s | 535 tok/s | 494 tok/s |
| New code, greedy | 240–264 tok/s | 252 tok/s | 250 tok/s | 242 tok/s |
| Prose, prod's sampling | 195–200 tok/s | 193 tok/s | 191 tok/s | 187 tok/s |
| Six conversations decoding at once (`tools/lab.sh batch`), with drafts | 408 tok/s combined | | 403 tok/s combined | 387 tok/s combined |
| Prompt reading: 8k / 32k / 62k tokens | 6,400 / 6,336 / 6,064 tok/s | 5,483 / 5,396 / 5,185 tok/s | 6,074 / 5,922 / 5,684 tok/s | 5,994 / 5,941 / 5,695 tok/s |

Flash-Next measured the same day on the same cards: 378, 203 and 139 tok/s; llama.cpp decodes the 35B UD-Q4_K_XL at
76 tok/s there (its layer split, no drafts). Its logits are held to the widest gap between llama.cpp's own ways of
running the 35B, one bar a quant, 16-20x wider than Flash-Next's because those ways disagree that much. Q8_0 is
within its bar on all four prompts. At UD-Q4_K_XL code, the edit and the picture are within it; the 62k prompt is at
1.19x its KL, and sits closest to llama.cpp's own f16-activation path. Q8_0's 13 GB of weights a card (UD-Q4_K_XL's:
8) cost it up to 11% of the decode speed (the code edit; new code is within the spread). UD-Q6_K_XL is within its bar
on code, the picture and the 62k prompt; its code edit is at 2.4x its KL, sitting by llama.cpp's own f16-activation
path (`FNX_PF_MOE_Q8=1` brings it within, at 2.6x slower prompt reading). A GGUF whose dense matrices are F16 or BF16
(UD-Q8_K_XL, reported by FearL0rd) runs them as stored, BF16 held as F16 (exact in F16's normal range): Unsloth's
UD-Q8_K_XL is within Q8_0's bars against llama.cpp on that file on all four prompts, at 26-31% less decode speed
([docs/config.md](docs/config.md#model)). Other quants are refused as they load, naming the tensor and the type the
kernels lack.
Two cards need the fp32 sums (`FNX_RING_F32=1`, 25% slower) for UD-Q4_K_XL's edit to pass, as Flash-Next's two-card
build does; Q8_0 has not run on two. Details: [docs/benchmarks.md](docs/benchmarks.md#qwen4-35b-a3b),
[docs/verification.md](docs/verification.md#the-35b).

## Mistral 5 Nano

`make FNX_MODEL=nano` builds sFNX for Mistral's NemoChonk-Nano-95B-A7B at Unsloth's UD-Q4_K_XL (`serve/sfnx-nano.json`,
port 8080, 1,048,576 context): its dense matrices Q8_0, its 14,336 experts MXFP4 as shipped, with its Q8_0 draft block.
It runs on the shared engine (six lanes, drafts from its draft block, lookup drafts, the conversation cache, pictures
through its Pixtral mmproj), with Nano's layers of its own: three residual streams, a gated delta rule of three updates
a token, single-K/V-head attention with an indexer that keeps 2,048 positions past 2,048, and experts in a 768-wide
latent ([docs/config.md](docs/config.md#mistral-5-nano)). On two or three `sm_70` cards the build selects the V100 kernels
and prompt schedule in `src/nano_v100/` automatically; other architectures and card counts use the portable Nano kernels.

| Workload, through the server unless the row says otherwise | three cards (`serve/sfnx-nano.json`) | two cards (262,144 context, 8 GiB of experts in RAM) |
| --- | --- | --- |
| Code edit, greedy | 597–618 tok/s | 459–508 tok/s |
| New code, greedy | 252–290 tok/s | 216–237 tok/s |
| Prose, the model's sampling | 194–214 tok/s (225.4 on `nano_pair`, seeds 1–5) | 158–176 tok/s |
| Six conversations decoding at once (`serve/peak_rate.py 6`) | 752 tok/s combined (825 best 3 s) | 544 tok/s combined (681 best 3 s) |
| One token a window, no drafts (`fnx_run rows`) | 6.24 ms (160 tok/s) | 6.88 ms (145 tok/s); 7.74 ms with 8 GiB of experts in RAM |
| Prompt reading with drafts, 8k / 32k / 64k / 114k / 131k (`fnx_run prompt_mtp`) | 6,690 / 6,282 / 6,030 / 5,596 / 5,473 tok/s | 5,227 / 5,117 / 4,950 / 4,624 / 4,564 tok/s; 4,606 / 4,713 / 4,673 / 4,420 / 4,356 with 8 GiB of experts in RAM |
| Prompt reading with drafts, replicated K/V (`FNX_NANO_KV_SPLIT=0`), 8k / 32k / 64k / 114k / 131k | 7,131 / 6,980 / 6,823 / 6,613 / 6,549 tok/s | |
| Prompt reading with drafts through the API, ~8.6k / ~37.4k | 5,983–6,069 / 6,083–6,176 tok/s | |

`serve/sfnx-nano.json` splits both K/V (`FNX_NANO_KV_SPLIT=1`) and Pixtral (every layer across the three cards,
[vision/nano/](vision/nano/README.md): a 1080p page is encoded in 180 ms, 1,366 ms with llama.cpp's encoder), leaving
**1,107,200 K/V positions** free at startup across all six lanes at a 1,048,576-token
per-request limit (a cold 1,047,942-token HTTP request read in 619.2 s and generated 94 tokens in 0.87 s). With
`FNX_NANO_MIX=1`, active lanes keep decoding during a long prompt pass (up to 12 decode windows per 4,096-token pass)
instead of waiting for the pass to finish. Nano fills the draft cache during prefill and starts predicting drafts at
decode; [docs/benchmarks.md](docs/benchmarks.md#mistral-5-nano) has every run, the paired comparison against main
(4,096-token prefill 6,788 → 6,856 tok/s, sampled prose 208.4 → 225.4 tok/s) and the image timings.

Nano always thinks, and the server's thinking budget splits a request in two engine calls: the new-code and prose rows
are the engine's rate over both. Its logits sit within the gap between llama.cpp's CPU and CUDA backends on Nano (the
bar) on a code edit and a 6k prompt, on three cards and on two, the prompt read by the prompt path and the reply in
windows ([docs/verification.md](docs/verification.md#mistral-5-nano)). With less VRAM, `FNX_EXPERT_RAM_GIB` keeps the
coldest experts in RAM by `data/expert-routes-nano.bin`: on two cards, 8 GiB out costs a one-token window 12% and a long
prompt 5–12%, as passes copy the experts to the cards ahead of the layers that use them, and the 6k prompt's logits stay
within the same bar.

## Running it

Needs CUDA 12.9 (`make CUDA=path` for a toolkit other than `/usr/local/cuda`), g++-14, llama.cpp at a37cc46 checked
out (or linked) as `llama.cpp/` (`make LLAMA=path` for elsewhere) and, for the 35B's picture encoder and references,
llama.cpp a274a3948 or later as `llama.cpp-qwen4/` (`make LLAMA_REF=path`), Rust 1.88 or later
(the server; see [front/README.md](front/README.md)), and a `models` link to the model's folder: the 35B's
`Q8_0/` (Unsloth's `Qwen4-35B-A3B-GGUF`) and its `mmproj-F16.gguf`. Flash-Next also needs its draft layer's files in
`data/mtp-rt/`, and its own folder as `models`.
For Nano, point `models` at the directory containing `NemoChonk-Nano-95B-A7B/` and link llama.cpp `3ea58b12` as
`llama.cpp-nano/` (Nano's encoder takes the picture decoder from its `vendor/`, and the CPU fallback stages a patched
copy of its `tools/mtmd` into `build/` via [vision/split/mtmd.patch](vision/split/README.md); `llama.cpp-nano/` itself is
left untouched). Build with
`make FNX_MODEL=nano -j32`, then `serve/run.sh serve/sfnx-nano.json` or `make FNX_MODEL=nano install`
([docs/config.md](docs/config.md#mistral-5-nano)).

Every path in the configs and scripts is relative to the checkout. The cards' IOMMU groups must be identity domains
and every pair of cards must be CUDA peers: the ring writes between cards, and the engine checks the cards and their
links at start and refuses to run otherwise ([docs/config.md](docs/config.md#boot-requirement)).

```bash
ln -s /path/to/Qwen4-35B-A3B models
make -j32                    # bin/sfnx, the picture encoder and the server; ~5 min from scratch on this box, the server ~4 of them
make install                 # the systemd unit for this checkout and user: port 8080, enabled at boot
sudo systemctl start sfnx    # ~80 s to load; the API is on port 8080
```

`serve/run.sh` runs the same config as a transient unit on port 8095. Flash-Next: `make FNX_MODEL=fnx -j32`, then
`serve/run.sh serve/sfnx-fnx.json`, or `serve/sfnx-q8.json` for its Q8_0. For Flash-Next on two cards: `make FNX_NCARD=2 -j32 bin/sfnx`, then `serve/run.sh serve/sfnx-2card.json`; for four,
`FNX_NCARD=4` and `serve/sfnx-4card.json` (a build refuses to start on any other number of cards). For RTX 3090s,
`make ARCH=86` (llama.cpp's build too: a make stops if `llama.cpp/build` was made for another arch). A config of your own lives outside the checkout:
`make install CONFIG=/etc/sfnx/sfnx.json` (or `~/sfnx.json`, any path) makes it the service's. Engine settings,
and the files they read: [docs/config.md](docs/config.md).

## Other models beside it

An embedding model, a reranker or a small chat model can answer at sFNX's address too, each on a server of its own such
as llama-server. Name it in the config and restart; there is nothing to rebuild:

```json
"upstreams": {"embeddinggemma": {"url": "http://127.0.0.1:8097"}}
```

```bash
curl http://localhost:8080/v1/embeddings -H 'Content-Type: application/json' \
  -d '{"model": "embeddinggemma", "input": "hello"}'
```

A request goes by the `model` it names: any POST under `/v1/`, its body unchanged, its answer streamed back.
`/v1/models` lists them all. Alone, sFNX answers to any model name; **with one or more upstreams every request must name a
model that is there**, and gets a 404 listing them otherwise. sFNX does not start or stop these servers
([docs/config.md](docs/config.md#other-model-servers)).

## Layout

| | |
| --- | --- |
| `src/` | the engine: kernels (`.cuh`), `engine_common.cu` (what every model shares), each model's layers and prompt path (`engine.cu` and `prefill.cu` for Flash-Next and the 35B, `s27_engine.cu` and `s27_prefill.cu` for the 27B, `nano_engine.cu` and `nano_prefill.cu` for Nano), `model.cpp`, `session.cpp`, `batch.cpp`; the start-up checks (`card_check.hpp`, `peer_probe.cu`) |
| `tools/` | the engine process, the lab harness, the checks, probes and benchmarks |
| `front/` | the server (`bin/sfnx-front`) and its web UI (from Strata's `serve/`, MIT) |
| `serve/` | configs, the systemd unit's template, run scripts, served tests |
| `vision/` | the picture encoders: on llama.cpp's mtmd, and [Nano's own](vision/nano/README.md), every layer split across the cards |
| `ref/`, `data/` | reference prompts and llama.cpp's tools; tokenizer, draft vocabulary, routing profile |

## Limits

- Four models (the 35B, the default, at Q8_0, UD-Q6_K_XL or UD-Q4_K_XL, on two or three cards (UD-Q4_K_XL only on
  two so far); Flash-Next as a build of its own; the 27B as a build of its own, at Q8_0 only, on two or three cards;
  Mistral 5 Nano as a build of its own, at UD-Q4_K_XL, on two or three cards; four build and are untested), measured on one box: three `sm_70` cards (or two; four, six or eight build but are untested). RTX 3090s
  (`ARCH=86`) run at a tester's, not yet checked against llama.cpp; 80, 89, 90, 100 and 120 build but have never run,
  and Turing is refused. No FP8, and no CUDA 13 (it drops `sm_70`).
- Every pair of cards must be CUDA peers over PCIe: GeForce cards need a community driver patch and full Resizable BAR
  for that, and there is no fallback for a box without it.
- Not tied to one quantization, but a GGUF has to keep its embeddings, shared expert and draft-layer projections at
  Q8_0, and its routed experts in a type the kernels have ([docs/design.md](docs/design.md)); anything else throws at
  load. Each quant is held to its own exactness bar ([docs/verification.md](docs/verification.md)).
- Flash-Next's VRAM is essentially full at idle: 238 MiB free on cards 0 and 1, 2,492 MiB on card 2 beside the
  picture encoder. The 35B Q8_0 leaves 13–15 GiB a card.
- Prompts are read one at a time; the other lanes keep decoding between a read's chunks (and during a pass on Nano with
  `FNX_NANO_MIX=1`).
- Six lanes of temperature-1.0 prose decode ~5% under one-row-a-lane batching (`FNX_BATCH_DRAFTS=0`).
- A prompt re-read on a lane that held another conversation can differ in its last bits (~1e-4 first-token KL), and
  greedy text can part at a near-tie. Not traced; two fresh engines agree exactly.

## Docs

| | |
| --- | --- |
| [docs/design.md](docs/design.md) | the split, the ring, decode, the prompt path, the conversation cache, pictures |
| [docs/memory.md](docs/memory.md) | the K/V arena, experts in RAM, what Q8_0 costs, and the n-gram table on disk for boxes short of RAM |
| [docs/benchmarks.md](docs/benchmarks.md) | every speed measurement, with its method |
| [docs/verification.md](docs/verification.md) | exactness against llama.cpp, the test inventory, the lab |
| [docs/config.md](docs/config.md) | engine settings, config files, where this API differs from Strata's |
