# NemoChonk (Mistral 5 Nano) — port notes

`FNX_MODEL=chonk` is planned for **Mistral 5 Nano Preview**, released 2026-12-17 as
`mistralai/NemoChonk-Nano-95B-A7B-Preview` (95.2B total, 6.7B active, 1M context). This page is the
evidence gathered before any engine code, so the port starts from the GGUF and not the model card.

Sources: the release's `params.json`; the GGUF metadata and tensor list of
`AtomicChat/NemoChonk-Nano-95B-A7B-Preview-GGUF`, `MXFP4_MOE` shard 1 (read over HTTP ranges,
2026-12-17); llama.cpp's merged support, `ggml-org/llama.cpp#35028` at `80ca635`.

## The geometry the GGUF carries

| | |
| --- | --- |
| architecture | `nemochonk` |
| blocks | **40** |
| layer kinds | 4 dense (FF 12288), 28 MoE, 8 attention, 8 mixer-only |
| attention layers | 3, 7, 12, 17, 22, 27, 32, 36 (8 of 40) |
| dense FFN layers | 0, 1, 38, 39 |
| embedding | 3072 |
| experts | 512 a layer, top-10, expert FF 4096, **latent 768**, one shared expert |
| routing | sigmoid, normalized, scale 3.16, score-space bias |
| attention | 16 q heads, **1 KV head**, 256-dim |
| indexer | 4 heads × 128, top-2048 |
| recurrent | Gated Delta Product, 3 Householder updates, 24 groups × state 128, conv 4, value 64 |
| residual | 3 wide-residual streams (read/mix/write) |
| activation | squared ReLU, tanh clamp 16 |
| vocab | 262,144 (tekken) |
| context | 1,048,576 |
| MTP | 1 MoE block, separate GGUF |
| vision | 30-layer ViT, separate mmproj |

`params.json` says `n_layers: 72`; the converter folds `hybrid_layer_pattern` into 40 compute blocks.
The GGUF is authoritative for the engine.

### Tensor map

Shapes are `ne0 × ne1` (GGUF order, last dim first). The right column is the sfnx role.

| GGUF tensor | shape | role |
| --- | --- | --- |
| `token_embd`, `output` | 3072 × 262144, Q8_0 | embeddings, split vocabulary |
| `output_norm`, `hc_head_read` | 3072; 3 | final read of the 3 streams |
| `attn_norm`, `ffn_norm` | 3072 | pre-norms |
| `hc_attn_read/write`, `hc_attn_mix` | 3; 3; 3 × 3 | wide residual (read, write, mix) |
| `ffn_pre_exp_norm`, `hc_moe_read` | 3072; 3 | MoE input (the shared expert reads `ffn_norm`) |
| `ffn_gate_inp`, `exp_probs_b` | 3072 × 512; 512 | router, score-space bias |
| `ffn_latent_down`, `ffn_latent_up` | 3072 × 768; 768 × 3072 | layer-wide latent bottleneck |
| `ffn_up_exps`, `ffn_down_exps` | 768 × 4096 × 512; 4096 × 768 × 512, MXFP4 | routed experts, FF split by card |
| `ffn_up_shexp`, `ffn_down_shexp` | 3072 × 4096; 4096 × 3072, Q8_0 | shared expert, 3072-wide |
| `ffn_routed_norm` | 768 | after the experts, before `latent_up` |
| `ffn_up`, `ffn_down` (dense blocks) | 3072 × 12288; 12288 × 3072 | squared ReLU FFN |
| `attn_q/k/v`, `attn_output`, `attn_gate` (recurrent) | 3072 × 3072; 3072 × 9216; 3072 × 4608; 1536 × 3072; 3072 × 1536 | GDP projections, 24 groups, 3 updates |
| `ssm_conv1d` | 4 × 16896 | conv over q/k/v (3072 + 3×(3072+1536)) |
| `ssm_alpha`, `ssm_beta`, `ssm_a`, `ssm_dt.bias`, `ssm_norm` | 3072 × 24; 3072 × 72; 24; 24; 1536 | decay, beta, state, DT, head norm |
| `attn_q/k/v`, `attn_output` (attention) | 3072 × 4096; 3072 × 256; 3072 × 256; 4096 × 3072 | 16 q heads, 1 KV head |
| `indexer.attn_q_b`, `attn_k`, `proj`, `q_norm`, `k_norm` | 3072 × 512; 3072 × 128; 3072 × 4; 3072 + 3072; 128 + 128 | DSA mask |
| `blk.40.nextn.*` | 6144 × 3072 + norms | MTP draft head |

## Why it is not a constants change

The 35B was Flash-Next's engine with smaller constants (nine `FNX_35B` sites in five files). NemoChonk
differs in the math:

- **Layer kinds are not uniform.** `is_attn()` (`src/model.hpp:69`) is "every 4th layer"; here 4 of 40
  block kinds differ, 8 layers have no FFN, and 8 of 40 have attention.
- **The recurrent core is not GDN.** Gated Delta Product applies three Householder/delta updates a
  token with one decay on the first and the read on the last; `gdn_core.cuh` runs one delta rule.
- **The residual is not the 4-stream low-rank HC.** Three streams, a 3×3 mix, read/write vectors, and
  `hc_head_read` at the output (`hc.cuh` has the other shape).
- **The experts are latent.** A layer-wide 3072→768 down, 768→4096→768 experts, a routed norm, then
  768→3072 up; the shared expert runs 3072→4096→3072 from the FFN input. `moe.cuh` reads direct
  gate/up matrices.
- **Quantization.** The release is MXFP4 (32-value blocks, e8m0 scale); the parser now reads it
  (`src/gguf.hpp`, 39, 32/17), but no kernel does. Q4_K_M is not a way around it: its expert-down
  tensors are Q6_K, which the down dispatch does not take (`docs/design.md`, "Quants"). The Q8_0
  build is ~98 GB.
- **Tokenizer and front.** tekken (262,144) and the `[INST]` / `[MODEL_SETTINGS]` template, against
  the Qwen pack and stops the front assumes. The GGUF's tokenizer is `gpt2` + `tekken-num3` with
  532,391 merges and `ignore_merges=true`; `front/vendor/strata_tokenizer.py` now has that
  pre-tokenizer and `tools/tekken_pack.py` writes `data/tokenizer-chonk` from the GGUF (15 MB,
  round-trip and digit grouping tested in `front/test_tokenizer_chonk.py`).

The loader refuses the file at `src/model.cpp:1212` before any of this matters.

## What the port reuses

| Piece | Reuse |
| --- | --- |
| 35B attention path | 16 q heads, 256-dim; K/V split by position still works with 1 KV head |
| `qsa.cuh` | same indexer shape: 4 × 128, top-2048; new q/k norms and projections |
| `dense.cuh` / cuBLAS GEMMs | latent down/up and the shared expert are dense matrices |
| `moe.cuh` split | expert FF 4096 in 32-value blocks splits over cards; 768 latent splits too |
| 27B engine shape | a model with no PLE, its own `engine`/`prefill` and loader branch |
| fp16 sums, ring, windows, conversation cache | model-independent (`engine_common.cu`) |

New code: GDP-3 in `gdn_core.cuh`/`gdn_prompt.cuh`, a 3-stream wide residual, latent MoE with squared
ReLU and normalized-sigmoid routing, MXFP4 expert dequant, and per-layer-kind dispatch in the window
and prompt planners.

## Math notes (llama.cpp 80ca635)

- **No RoPE.** NemoChonk is in llama.cpp's no-rope list; `rope.freq_base` in the GGUF is unused. Positions enter
  only through the causal mask.
- **Attention has no q/k norms**, only `wq/wk/wv/wo`; the indexer's q/k use LayerNorm (weight and bias, eps 1e-6).
- The router and latent down read the **pre-attention** stream (`hc_moe_read`, `ffn_pre_exp_norm`); the
  shared expert reads the post-attention stream (`hc_ffn_read`, `ffn_norm`).
- Router: `p = sigmoid(Wx)`, `sel = p + b` (bias is score space), top-10 by `sel`, weights are the unbiased
  `p[id]`, normalized by `max(sum, 2^-14)`, then ×3.16.
- Activation: `relu(16·tanh(x/16))²`; plain `relu(x)²` diverges above 16.
- DSA: `score = Σ_h relu(q_h·k)·w_h + mask`, top-2048 as a set, then the mask keeps those cells (0) and drops
  the rest (-inf); each attention layer owns its indexer tensors.
- GDP: conv over `[q | k | v]` (q 24×128, k 3×24×128, v 3×24×64) with a 4-tap filter and SiLU; q/k L2 with eps
  1e-6; `g = softplus(alpha + dt) * a`, `a = -exp(A_log)`; 3 updates, state 128×128 stored transposed; V is
  zero-padded 64→128, so the read scale is 1/√128; output `o * silu(gate)` per head 64, RMSNorm eps 1e-5, then
  the 1536→3072 projection.
- The three streams start as copies of the token embedding; `read` is a weighted stream sum then one RMSNorm,
  and `write` replaces all three streams with `M·S + w⊗u`. The GGUF's `hc_*` values are already activated.

## Memory across the cards

`sfnx-q4` holds both 32 GB cards while it serves. The width split puts 26.87 GB of the MXFP4 trunk on
each 32 GB card (29.66 GB for Q4_K_M), so MXFP4 plus ~3 GB of 262k K/V fits both; Q4_K_M at 262k is
~32.2 GB and needs 128k, or MXFP4. On three cards the split is 18.2 GB a card, which the 16 GB card
cannot take: chonk runs on the two 32 GB cards.

| quant | weights | 256k KV (int8) + draft + buffers | on 2×32 GB |
| --- | --- | --- | --- |
| MXFP4 | 53 GB | ~5 GB | fits, tight; ~256k |
| Q4_K_M | 56 GB | ~5 GB | ~61 GB, and needs a Q6_K expert-down kernel |
| Q3_K_M | 47 GB | ~5 GB | comfortable, quality loss |
| Q8_0 | 98 GB | — | no |

Attention K/V (8 layers, 1 KV head, 256-dim) plus the indexer's K is ~10 KiB a token at f16, ~6 KiB
at int8; 1M tokens is 6–10 GB before weights. The GDP state is ~50 MB a lane.

## Plan

1. **Reference.** llama.cpp `80ca635` built for sm_70, MXFP4 + MTP + mmproj on two cards. Gives the
   logits oracle and a stopgap server. Needs `sfnx-q4` stopped.
2. **Loader.** Host contract done: `FNX_MODEL=chonk`, the per-layer `ff`/`eff`/`kvh` arrays, tensor map,
   type whitelist, `bin/chonk_probe`, and the per-card width split (`src/chonk_plan.*`). Still to come:
   device allocation and copying, no PLE.
3. **Math.** GDP-3, wide residual, latent MoE (latent down/up, routed norm, squared ReLU, routing),
   MXFP4 experts. Gate: per-layer logits against llama.cpp.
4. **Attention/indexer.** 16 q / 1 KV, DSA mask; gate: 62k prompt top-1.
5. **Draft and vision.** MTP layer from its GGUF, quantized experts; rebuild mtmd at `80ca635` for the
   ViT.
6. **Bar.** `lab.sh exact`, `batch`, `decode`, `serve/api_smoke.py`; numbers into `docs/benchmarks.md`.

Estimates, not measurements: the 27B engine is ~1,200 lines plus shared `#if` blocks, and this is that
size plus four new math paths. Weeks of focused work; the two risks are GDP-3 exactness and the latent
MoE's routing/normalization.

## Fetched on 2026-12-17

- `AtomicChat/NemoChonk-Nano-95B-A7B-Preview-GGUF`, `MXFP4_MOE`: 31.3 GB + 22.1 GB.
- `DevQuasar/mistralai.NemoChonk-Nano-95B-A7B-Preview-GGUF`: `mtp-*.f16.gguf` 5.1 GB,
  `mmproj-*.f16.gguf` 3.3 GB.
- All in `/home/joe/models/nemochonk/`; the tokenizer pack in `data/tokenizer-chonk`. The four
  sha256s match the Hub's LFS oids.
- llama.cpp `80ca635` in `/home/joe/llama-nemochonk`, built for sm_70 (`build/bin/llama-server`,
  `llama-tokenize`). CUDA 12.9 rejects the box's default GCC; configure with `CC=gcc-14 CXX=g++-14
  -DCMAKE_CUDA_HOST_COMPILER=/usr/bin/g++-14`.
- The pack tokenizes like llama.cpp: `llama-tokenize -m shard1 --ids --no-bos` with
  `CUDA_VISIBLE_DEVICES=""` (vocab only, no GPU context) agreed on all 16 probes — prose, code,
  digits from the right, accented and CJK text, emoji, controls, `[INST]`, `<|endoftext|>`, and
  runs of spaces.
- `src/gguf.hpp` now parses MXFP4 (39, 32 values / 17 bytes). Checked against the shards: 1048
  tensors, 53.363 GB of tensor bytes against 53.383 GB of files; 56 MXFP4 tensors, 28 MoE layers ×
  up/down, 47.92 GB of the total.
- The MTP file is 41 blocks; `blk.40` is a full block with attention, its own indexer and MXFP4
  experts, plus `nextn.eh_proj` (6144→3072) and the four nextn norms. Its name says f16; the experts
  are MXFP4.
- The mmproj is `clip`/`pixtral`: 30 blocks, 1540 px, 2048 hidden, 6144 FF, 16 heads, `use_silu`.

## Measured on the box (2026-12-17)

llama.cpp `80ca635`, sm_70, no draft, greedy, 32 tokens, one request. `-ngl 999`, `-fit off`.

| quant | cards | ctx | VRAM | decode tok/s |
| --- | --- | --- | --- | --- |
| MXFP4 (AtomicChat, 53.4 GB) | 2 × 32 GB | 8,192 | 51.7 GB | 58.6 |
| MXFP4 | 2 × 32 GB | 262,144 | 56.8 GB | — |
| Q4_K_M (59.1 GB) | 2 × 32 GB | 262,144 | 61.0 GB | 69.2 |
| Q6_K (78.3 GB) | 16 + 32 + 32 GB | 4,096 | — | OOM |

- MXFP4 loads and answers; 512k context is refused by llama.cpp's fit check (`-fit off` was not
  tried there), and 262k leaves ~7 GB free.
- Q4_K_M at 262k needs one compute-buffer retry and leaves ~3 GB free. It decoded faster than
  MXFP4 here, but the two runs are one request each, not a benchmark.
- Q6_K on all three cards with `-ts 0.18,0.41,0.41` asks 36.4 GiB on a 32 GiB card and fails; it is
  ~73 GiB of weights against 80 GiB with per-card rounding, before compute buffers. Not tried with
  layers on the CPU.
- Q8_0 is 98 GB, above the three cards' 80 GiB, and was not tried.
- The 16 GB card's services (ASR, TTS, ComfyUI, its dashboard llama-server) were stopped for the Q6
  attempt and started again after.

## Stage 1: loader probe

`make FNX_MODEL=chonk` builds `bin/chonk_probe` from `src/chonk_model.{hpp,cpp}`: the GGUF's keys, the
per-layer kinds, every trunk tensor's type and shape, and a byte-balanced, contiguous layer range per
card (`--split 16,32,32` for the box). The Flash-Next binaries refuse `FNX_MODEL=chonk`.

Checked on both published trunks:

| trunk | tensors | bytes | MXFP4 | per card, 2-card width split |
| --- | --- | --- | --- | --- |
| MXFP4 | 1048 | 53.36 GB | 56 | 26.87 GB |
| Q4_K_M | 1048 | 59.03 GB | 0 | 29.66 GB |

`src/chonk_plan.{hpp,cpp}` splits output rows (attention query heads 8/8, GDN groups 12/12, FF
2048/2048, vocabulary 131072/131072), input columns (attention output by head, GDN output by group,
FF down by 32-value blocks), the latent up projection by output rows, and copies the small tensors,
the 1-KV-head attention weights, the indexer and the latent down projection. That is the sfnx scheme,
not llama.cpp's layer pipeline.

The Q4 trunk's linears are Q4_K and its expert downs Q6_K; the probe accepts both and MXFP4, but the
device kernels so far are planned for MXFP4 and Q8_0 only.

## Stage 2: standalone forward

`bin/chonk_run MODEL.gguf --tokens data/chonk-ref/prompt-instr.bin --steps 8 --gpus 0,1 --ref
data/chonk-ref/mxfp4-greedy.lgr` runs all 40 layers on the two cards (host-staged cross-card sums,
one token at a time, <=2048 positions, no DSA) and matches llama.cpp's greedy tokens 8/8:

- top-64 overlap 61–64/64, lse within 0.01–0.35, top-1 logits within 0.02–0.16;
- 17 positions in 2.11 s (124.2 ms/token);
- layer-0 post-attention streams match llama.cpp's `node_89` exactly; the dense FF matches
  `node_102` to ~1%; final hidden within ~0.04, first logits within 0.07.

The remaining 1–2% is arithmetic: llama.cpp's CUDA Q8_0 matvecs quantize activations to Q8_1, while
this forward keeps them F32; a CPU llama.cpp run differs from its own GPU run by the same amount.
Two bugs found by the layer dumps: GDN conv/state and the K/V caches were shared across all layers
(now per layer).

## Stage 3: DSA and 262k

Past 2048 positions each attention layer runs the indexer: its key is appended (f32, 128 wide), the
scores see every cached position, the top 2048 by the deterministic radix select are gathered into a
compact f16 K/V cache, and `chonk_attn_selected` attends over exactly those. Checked with a 2050-token
prompt against llama.cpp (`ref/fnx_logref`, MXFP4): 4/4 greedy steps agree, top-64 63/64, lse within
0.03, 127.3 ms/token. A 262144-token `--max-context` allocates 2.15 GB of K/V + 1.07 GB of indexer
state per card beside the 26.83 GB of weights and loads.

## Stage 4: serve

`bin/chonk_serve MODEL --gpus 0,1 --max-context N` speaks front/server.py's protocol
(INFO/READY/GEN/T/DONE/STOP). `serve/nemochonk-2card.json` runs it on GPUs 1,2, port 8098, 262k:

    /home/joe/sfnx-q4/.venv/bin/python -m front.server --engine sfnx --config serve/nemochonk-2card.json

Measured through the OpenAI endpoint: 8.2 tok/s decode, 124 ms/token prompt, correct answer to "the
capital of France" (after the model's reasoning). The pack's template starts with a literal `<s>` (the
front renders `bos_token` as empty) and `[THINK]`/`[/THINK]` are hidden ids, as llama.cpp's detokenizer
drops its control tokens. The model reasons before answering at the template's default low effort; that
is the model, not the port (llama.cpp gives the same text).

The sequence is kept between requests: a prompt that starts with the tokens the last request left in the
state is served from it. `RESUME <n>` before the first `PP`/`T` says how many prompt tokens the engine
already holds (0: a full read; the front sets its read meter to n), `DONE`'s 8th field repeats it, and the
last prompt token is always read (its logits are the first `T`). The K/V and indexer key caches need no
copy -- every reader is bounded by the position in flight -- so a checkpoint is only the recurrent state
(40 layers of GDN state + conv windows: 36.86 MB a card with the 16384-float group, 21.1 MB with the 8192
the dead state columns leave). 8 of those, one every 256 tokens of a read and of a reply, plus one at the
prompt's `keep=` anchor, cost 331.8 MB a card (190.2 MB at the smaller group) -- 324 MiB more than the
same server without them, measured at 262k context; a prompt that leaves the held tokens restores the
newest checkpoint at or below its common prefix and reads the rest, which is the normal read. Two
requests through the pipe: a 600-token prompt reads in 2.39 s cold and extends in 23 ms (603 reused, 3
read); a prompt sharing 300 tokens restores the 256 checkpoint and reads 54 in 0.22 s; one sharing exactly
the `keep=` anchor reuses 500 in 0.09 s. Every folded-and-replayed run generated the same token ids as the
cold read of the same prompt.

Greedy requests can speculate, and the shipped config turns it off. `--lookup-k N` (default 15, 0 = off) drafts
with the Flash-Next n-gram lookup (`src/chonk_lookup.hpp`: the latest earlier occurrence of the last 3 tokens,
extended while the two places agree, 3..N drafts) and `Forward::verify` runs the pending token plus those drafts as
one 1..16-row window; the longest prefix whose rows produce their own successor stands, and the row that fails gives
the correction, so the emitted stream is sequential decode's token for token. A request's own `lookup_k=` overrides
the flag, so widths are A/B'd against one resident engine with no reload; `CHONK_SPEC_STATS=1` reports rounds,
tokens/round, drafts/round and verify milliseconds, `CHONK_SPEC_TRACE=1` every round. Sampled requests decode one
token at a time (accepting a draft there needs each row's distribution, which the forward does not put on the host).

Identity: with `--lookup-k` at 0, 2, 4, 6, 8 and 15 the same 400-token prose prompt emits **the same 160 tokens**,
as does a 12 835-token prompt at 0 vs 15, and a `RESUME 256` warm start equals the cold read at 64/64 with a k=15
arm after it. It is off in `serve/nemochonk-2card.json` because it costs time, not because it changes tokens: a
window costs 17.6-18.4 ms however many rows are offered (average 1.0-1.1 rows stood) against 9.73 ms for the one
token it replaces, while the lookup offers 0.1-0.5 drafts a round on fresh prose and 17-24% of them stand.

| k | ms/token | tok/s | tokens/round | drafts/round |
|---|---|---|---|---|
| 0 | 9.73 | 102.8 | 1.00 | — |
| 2 | 17.31 | 57.8 | 1.09 | 0.3 |
| 4 | 16.29 | 61.4 | 1.11 | 0.5 |
| 8 | 16.33 | 61.3 | 1.11 | 0.5 |
| 15 | 16.26 | 61.5 | 1.02 | 0.1 |

**The MTP draft was built, measured, and rejected.** `src/chonk_mtp_draft.cuh` implements the draft layer as
`build_mtp` does (pair `[h(p-1); e(t_p)]`, one attention block with the indexer mask, latent MoE + shared expert,
`shared_head_norm`, argmax through the trunk's tied output — verified by feeding the trunk's own read through the
draft's head path, which reproduces the trunk's token 256/256). Its token acceptance on natural text is **60.5%
top-1 (100% top-3 == top-1, so the head is confidently wrong rather than spread, and no tree gains anything)** and
the chain's expected yield is 2.08 tokens a round. Through the engine, `--mtp-k 6` measures **17.9 ms/token against
9.33 sequential (56 vs 107 tok/s) — a 1.9x loss**, with an identical token stream. The cost structure explains it:
a draft step is 1.31 ms, of which the **trunk's own head pass is 855 MB ≈ 0.95 ms** (argmax needs all 262144 rows)
against ~0.2 ms for the draft layer's own traffic, so even at 100% acceptance the cap is ~1.8-2x. MTP is dead on
this model and box; the flags stay behind `--mtp-k` for a future head that costs less.

160 greedy tokens after a 400-token prompt, two cards, one process a width, each arm a cold read. Break-even at
this window cost is ~2.5-3 tokens a round, and neither draft source this tree can offer clears it: the n-gram lookup
stands 17-24% and the MTP chain 60.5% at a step cost the head dominates (above). Speculation therefore needs either a
window whose fixed cost falls to a token's or a draft that costs less than a token — not a better lookup. The flags
and the identity proof stay in the tree for that.

## Speed

**Current (2026-12-18, both paths bit-gated):** decode **115.7 tok/s** (8.6 ms/token, 79% of the 147 tok/s stream
roofline) and prefill **1116 tok/s** on a 2418-token prompt at chunk 1024 (1183 at chunk 4096), against llama.cpp's
58.5 tok/s decode and 1318 tok/s prefill measured on this box with `80ca635`. The prefill number rests on four
structural changes, each with its own measurement in the headers: **1024-row chunks** (the union's expert traffic per
token falls with the chunk — 4096-row chunks fit and are 1183), **layer-outer/chunk-inner** passes, the **GDN pipe**
(prologue as a block per row/group, the chain a CTA per group with the state in registers and the y norms deferred:
32.5 → 7.1 ms for 32 layers × 64 rows), and the **tensor-core expert tile** (`chonk_moe_tiled.cuh`, 64-pair jobs,
weights staged to f16 in shared once per element: 13,835 → 3,685 µs per layer per card at T=1024). The tile is the one
non-bit-identical path in the tree and it is admitted by *token* identity, not logits: at chunk 1024 it generates the
same 64 tokens as the scalar chain and as llama.cpp, and against a host fp64 reference the tile is the more accurate
of the two (8.9e-8 vs 1.79e-4 of the row's L1) — `CHONK_MOE_TILED=0` restores the strict bit-identical union.

The decode path moved from the first 2-card forward's **124.3 ms/token (8.0 tok/s)** to **15.4 ms (65 tok/s)**;
the 8/8 gate is on the current code. A quiet box measured 13.7 ms (73 tok/s) on the kernel set after that
milestone; the current shared-box token is 14.5–14.6 ms (69 tok/s). The per-step table, the kernel table with each
test program's before/after microseconds, the roofline and where the 14.5 ms goes, the build and 8/8-gate and
262k-serve commands, the TTFT rows and what is not measured are in [nemochonk-speed.md](nemochonk-speed.md).

**The 900 GB/s figure these tables use is an assumption, and the cards' measured plain-stream ceiling is 810–821 GB/s**
(`gdp_proj`'s probe: a `uint4` stream of the same 30.4 MB runs at 809.9 GB/s on the PCIe-32GB card and 821.1 on the SXM2).
Every roofline below should be read as ~90% of the number shown: decode's 5.53 GB/token at 815 GB/s is **6.8 ms
(147 tok/s)**, not 6.4 ms, and the prefill floor is correspondingly ~10% higher than quoted.

The roofline on 2x V100 is 162 tok/s (5.53 GB/token at 900 GB/s); llama.cpp's 58.6 tok/s is 36% of it, and a width
split at 70% efficiency is 114 tok/s, so the remaining work is the host-issued launch stream and the ring, not more
scalar kernel tweaks. Flash-Next's 250 tok/s is batched and speculated (config `--batch 6 --lookup 15 --spec 6`), so
the single-stream target is its per-request rate (~40-60 tok/s), not 250.

Next: the Engine integration (lanes/windows/batch, ring sums, lookup/MTP speculation, graph replay).

## Open questions

- MXFP4 CUDA on sm_70: llama.cpp has the type in `ggml-cuda`; not run on these cards yet.
- Whether the indexer's per-layer sharing (the release's `sharing` pattern) is already folded into the
  GGUF tensors or needs engine logic. The GGUF carries distinct `indexer.*` tensors on each of the 8
  attention layers, so a first build can treat them as ordinary.
- Draft-layer q4_0 build: the provided MTP file is f16 (5 GB); sfnx's draft path wants its own
  quantized expert file.
- 3- and 4-card splits: 16 q heads divide by 2 and 4, not 3; 1 KV head aside, the attention split
  already refuses a count the query heads do not divide.
