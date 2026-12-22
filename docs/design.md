# Design

How the model sits on three cards, and what each part of a request costs. Measured on the reference box — three
V100-32GB cards on PCIe Gen3, no NVLink — unless a line says otherwise.

## Splitting every layer

Strata and llama.cpp's layer split give each card a third of the layers. For one request the cards take turns; with
several requests in flight each card can hold a different one (Strata's `--batch-groups 3`). sFNX gives every card a
third of **every** layer:

- **Experts.** Each of the 512 experts per layer has a third of its FF width on each card. All 24,576 experts are in
  VRAM until the conversations need room for K/V ([docs/memory.md](memory.md)).
- **Recurrent (Gated DeltaNet) layers.** 16 value heads per card.
- **Attention.** The K/V cache is split by position: blocks of 4 positions dealt to cards 0, 1, 2 in turn, a third
  each. Every card attends over its own positions and the partial results merge. Thirds rather than halves for card 2
  read 30k tokens 2.5% faster.
- **Output head.** A third of the vocabulary per card.
- **Copied on every card.** The hyper-connection mixes, the router, the embeddings.

That is three cards. The split follows one rule for any count the build allows (`src/card_split.hpp`; 2, 3, 4, 6 or 8,
[docs/config.md](config.md#card-count)): the value heads in key-head order dealt in equal runs, a key head on two cards
when a run starts inside its value heads; the FF width in 32-value blocks, the first cards one block more when the
count does not divide 20; the query heads and K/V blocks 1/n each, the vocabulary in ranges of ceil(vocab / n), the last shorter. Only two
and three cards have run.

Between the cards: two sums per layer, 96 per window, passed around a ring as fp16 pairs. On n cards a sum takes n - 1 hops
to reduce and n - 1 to spread. A value past fp16's range is an error, never a silent overflow. `FNX_RING_F32=1` sends
decode's sums as fp32, at ~30% of one request's decode: KL 5.75e-4 → 4.38e-4 on the code prompt on three cards, and on
two it is what brings code and edit within the exactness bar.

Decode moves the sums with the GPU's own threads; prompts move them with the copy engines. The ring kernels take ~4.5 ms
of a 22.5 ms six-row window on card 0, waiting for the slowest card included.

## Why not NCCL, and why not tensor parallel

Serving engines that split tensors (vLLM, SGLang, TensorRT-LLM) assume NVLink, and split attention by heads, which
needs a head count the card count divides — 2, 4 or 8 cards, not 3. Over PCIe, NCCL costs ~85–110 µs per small
all-reduce on this box: ~10 ms a token in sums alone, for 96 of them.

So the sums are GPU threads storing into the next card's memory inside the window's CUDA graph. No kernel boundary, no
collective, no library in the way. The price is that the design is specific to this model and this box.

## Decode

One verify window per round checks up to 16 rows. Drafts come from two places:

- **The model's MTP draft layer** drafts a chain of `--spec` tokens (prod 6). Its routed experts are Q4_0 made from the
  BF16 checkpoint (`tools/mtp_experts.py`); Strata's Q2_0 build (`FNX_MTP_EXPERTS=q2_0`) gets 59% of new code's drafts
  accepted against 63%.
- **N-gram lookup** in the context drafts as many tokens as the match is long, 3 to 15. It pays on text that repeats:
  code edits.

A window costs about the same however many drafts survive — ~13 ms at 3 rows, ~16 at 5, ~28 with 16 — so acceptance
sets the speed. Code and edits draft well; prose drafts poorly: 47% of drafts accepted at prod's sampling (temperature
0.6), 34% at temperature 1.0.

Temperature, top-p, top-k, min-p and the repeat, frequency and presence penalties are applied as Strata does. Sampled
drafts are accepted by rejection sampling, so the output distribution is the model's
([docs/verification.md](verification.md)).

## Six conversations at once

K/V lives as int8 in a paged pool, 192 positions a page, shared by six lanes. The decoding lanes share each window,
each lane with its own drafts; a prompt being read lets the others decode between its chunks. The pool grows into the
coldest experts' VRAM when the conversations need it, so all six can hold their full 262,144-token context at once
([docs/memory.md](memory.md)).

**Batched drafts.** A plan sizes every lane's drafts by that lane's measured acceptance, the rows' cost at that lane
count, and whether the window's layout has a graph held (`src/batch_plan.hpp`). On a review-panel replay it gives 7–9%
more output than one row a lane; on mixed traffic — an edit beside prose — it beats any fixed count of drafts a lane by
4–43%, and lands within 3% of the best fixed count at 2–5 lanes. Where it loses: six lanes of temperature-1.0 prose,
whose drafts stand ~70% of the time at one a lane, sit at the edge where the plan's cost model (~8% low on wide
windows) picks drafts that do not quite pay — 5% under one row a lane. `FNX_BATCH_DRAFTS=0` gives one row a lane, whose
draft layer then never sees batched tokens.

## The prompt path

Prompts are read in chunks of 4,096 rows (`FNX_PF_ROWS`, a multiple of 16 up to 8,192): ~20% faster than 1,024 on
anything longer than 1k tokens — 2,486 against 2,065 tok/s on 8k — for ~1.1 GiB more per card. 8,192 rows measures
2,539.

Experts run on the tensor cores (f16 dequantization plus `mma.m8n8k4`); dense matrices are f16 cuBLAS GEMMs. The rest
of the speed on long prompts comes from doing the attention exchange in pieces and deferring its merge, keeping the
recurrent core in chunks, attention tiles of 32 positions, and QSA in groups.

To fit 4,096 rows at 262k, prod starts with the coldest 3 GiB of experts in RAM (`FNX_EXPERT_RAM_GIB=3`, ~1 GiB a
card), so the expert cache's kernels run in every window — about 2% of decode. On Q8_0, whose experts already sit
behind the cache, the larger chunk costs nothing extra.

## The conversation cache

Checkpoints at message boundaries and before late notes (`keep=N`), and every 4,096 tokens inside a long first message.
A system prompt changed near its end — an edited `AGENTS.md` — is read again only from the last checkpoint before the
change. Conversations that leave a lane, or would lose 2,048 tokens or more to the next prompt on it, are parked in
host memory (128 GiB), least recently used out first. Parked conversations live in pageable memory: page-locked memory
costs 2 MiB of every card's VRAM per GiB. A batch request whose prompt shares nearly all of a sequence still live on
another lane clones that committed state through a transient host copy instead of reading the prompt again; the donor
resumes decoding after the copy, and short shared prefixes stay on the normal read path.

## Pictures

`bin/sfnx-vision` encodes pictures using mtmd and the model's mmproj. For Nano, the build stages a patched copy of
`llama.cpp-nano/tools/mtmd` into `build/` ([vision/split/README.md](../vision/split/README.md)); with
`SFNX_VISION_SPLIT=1` (`serve/sfnx-nano.json`), it places Pixtral's 30 layers 9 / 9 / 12 across GPUs 0, 1 and 2 so
only activations cross the two layer boundaries. Other configs run the encoder on GPU 2, and the front end falls back
to CPU encoding if GPU startup fails.

The Qwen engines use interleaved M-RoPE positions. Nano uses Pixtral rows with `[IMG_BREAK]` and `[IMG_END]` tokens.
The cache matches a picture by its hash.

## Quants

The engine is built per model, not per quantization: it reads the GGUF's tensor types and dispatches on them. Two sets
matter.

- **Routed experts:** Q4_0, Q4_K, Q5_1, Q5_K or Q8_0 decode; the prompt path's tensor-core kernel takes Q4_K, Q5_K,
  Q5_1 or Q8_0. The kernels are templated per type — anything else throws
  (`moe: expert type N not handled`) rather than dequantizing generically.
- **Dense matrices:** Q4_K, Q5_K, Q5_1, Q6_K or Q8_0 (`mmvq: weight type N not handled`).

Some tensors are read by a kernel written for one layout, so a GGUF must keep them at Q8_0: **token embeddings**, the
**shared expert**, and the **draft layer's projections**. Splitting an expert by FF width also needs 32-value blocks.
Unsloth's UD-Q4_K_XL and the Q8_0 build both satisfy this; those two are what runs and what the checks hold
([docs/verification.md](verification.md)). A quant that does not is a new kernel, not a config change — and it fails
at load, naming the tensor.

## The 27B

Qwen3.8-27B is the family's dense model (`make FNX_MODEL=27b`, [docs/config.md](config.md#model)): 27B weights read
whole every window, against Flash-Next's ~3B active. One request is bandwidth-bound on 9.2 GB a card at 880 GB/s, so
decode is ~3x slower a row than Flash-Next's and the drafts carry it the same way.

- **Attention by heads, not by position.** 24 query heads over 4 KV heads: each card takes 8 query heads and the 2 KV
  heads they read (query head h reads KV head h / 6, so a KV head straddling two cards' heads is kept on both). K/V
  stays on the card that reads it; no partials cross the cards before the output projection's sum. Flash-Next splits
  K/V by position because its 2 KV heads do not divide by three cards.
- **The FFN by FF width**, 17,408 in 32-value blocks, as Flash-Next's experts.
- **Sums**: two a layer, 128 a window, three fp16 values a word around the ring (`src/s27_ring3.cuh`): a third fewer
  words than two a word, 4-row windows 19.4 → 18.5 ms. Storing straight to both peers instead of the ring was slower at
  every window size (28.9 against 19.4 ms at 4 rows): GPU 0 sits on the other socket from 1 and 2.
- **Matvecs**: the 27B's matrices all go through q8s (Q8_0 only, the loader refuses another type). Its window is 257
  dependent matrices, and their boundaries cost ~2.3 ms of a 4-row window against the same bytes in a few big
  matrices; a persistent launch with a grid barrier between matrices measured the same, prefetching the next rows into
  L2 slower.
- **One Engine for both.** Lanes, pages, windows over one lane or several, commits, saved states, the draft layer's
  window, the sampler's candidates and the window graphs are `src/engine_common.cu`'s, the same code in either build.
  A model brings its per-card buffers and a handful of helpers named in `src/engine_parts.hpp` (its residual's width,
  the histories a commit copies besides the recurrent states, the draft layer's source rows, its error bits), and its
  layers, embeddings and prompt path. Flash-Next's are `engine.cu`, `engine_impl.hpp` and `prefill.cu`; the 27B's
  `s27_engine.cu`, `s27_impl.hpp` and `s27_prefill.cu`.
- **The prompt path** (`src/s27_prefill.cu`): chunks of 4,096 rows, every Q8_0 matrix dequantized to f16 and multiplied
  with cuBLAS on the tensor cores, the recurrent layers through Flash-Next's `gdn_prompt`, attention per head as two
  cuBLAS products around a causal softmax (the scores in blocks of queries that fit 256 MiB), the sums on the copy
  engines with each half's sum crossing the links while the pass's other chunk computes.

## Mistral 5 Nano

On three V100s the build selects the schedule in `src/nano_v100/`. The loader
repacks MXFP4 experts once from the original GGUF. During prefill, expert
computation can run alongside the reduction of the mixer outputs across PCIe.
The draft block stores the cells needed for the first reply without predicting
tokens the client already supplied.

### Overlapping prompt reads and replies

Suppose one lane starts a long tool result while two others are writing replies.
Normally the two writers get a decode window between prompt passes. With
`FNX_NANO_MIX=1`, the reader has separate buffers and the server can also
submit decode windows between layers of the same pass. The writers share each
window and keep their own drafts. The server returns to the reader's lane and
checks its position before submitting more prompt work.

The supplied settings allow up to 12 windows during a full 4,096-token pass.
Shorter passes get fewer opportunities. The server can skip a window when
pages are scarce or a lane is paused. Before each window it reserves the
remaining pages for the admitted prompt and its first reply, then checks
that each writer can grow by a page. The limit counts windows, not tokens.
See [Nano settings](config.md#mistral-5-nano) and [K/V placement](memory.md#nano-kv-placement).

### Reusing a rewritten turn

With `FNX_PROMPT_CHECKPOINT=1`, a lane keeps a checkpoint just before the
prompt's final token. If the client rewrites a tool call, the next request can
resume there. Nano seeds each draft cell with the following token, so the
checkpoint records that token too. If it changed, the engine falls back to
an earlier matching checkpoint or reads the prompt again. The same check
applies to live lanes, clones and conversations restored from host memory.
The last window fills draft cells even when generation ends there. Two parked
histories with different following tokens stay separate. A long Nano system
or tools prefix can resume at 4,096-token boundaries before the first user turn.

## Hardware

The cards are used datacenter V100s: `sm_70`, no CUDA 13, no FP8, capped at 200 W each (110–150 W each sampled in the
speed runs). That is why an engine like this had to be written for them, and it is what makes ~$3,000 of cards run a
model this size out of VRAM.
