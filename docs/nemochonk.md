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

Measured through the OpenAI endpoint at the stage-4 kernels (current speeds in Speed): 8.2 tok/s decode,
124 ms/token prompt, correct answer to "the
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

**Current (2026-12-18):** decode **131.9 tok/s** (7.58 ms/token, 90% of the 147 tok/s stream roofline at the cards'
measured 815 GB/s) and prefill **2497 tok/s** on a 2418-token prompt at chunk 1024 (**2825 tok/s** at chunk 4096;
opt-in B24 ring **2547 / 3001**),
against llama.cpp's 58.5 tok/s decode and 1318 tok/s prefill measured on this box with `80ca635` (`bin/chonk_bench`
25.9 s, `bin/chonk_long_chunk_test` `--prompt 2418 --chunks 1024,4096`, loadavg 1.8–2.8).

The prefill path moved 199 → 2497 tok/s at chunk 1024 (2825 at 4096) in this order, each step with its measurement
in the kernel header: layer-outer/chunk-inner passes with **1024-row chunks** and the **GDN pipe** (prologue as a
block per row/group, the chain a CTA per group, state in registers: 32.5 → 7.1 ms for 32 layers × 64 rows) → 843;
the **tensor-core expert tile** (`chonk_moe_tiled.cuh`, 64-pair `mma.sync` jobs, weights staged to f16 in shared:
13,835 → 3,685 µs per layer per card at T=1024) → 1116 / 1183; the **chunk router GEMM** (`chonk_router.cuh`, the
512 × 3072 f32 router read once a chunk instead of once a row: moe.rt 229 → 94 ms) and the **batched attention prep**
(`chonk_attn_pre.cuh`, 68,544 → 876 launches, attn.pre 200 → 71 ms) → 1327 / 1487; the **GDN projection tile**
(`chonk_gdp_proj_mma.cuh`, ten Q8 projections in one MMA launch, 2.25×, gdn.mm 302 → ~136 ms at 98% of the tile
ceiling) → 1470 / 1658; the **general Q8 projection tile** for the shared expert, dense FFN and attention
(`chonk_q8_proj_mma.cuh`) → 1528 / 1772; the **chunk-wide Q8_1 quantization** (`rows_q8_quant_kernel` 8 lanes a block,
prep.qt 26.4 → 3.9 ms, 104 → 697 GB/s) → 1573 / 1832; the **expert tile from 32 tokens** (`MOE_TILED_MIN_TOK = 32`;
the 370-row tail at chunk 1024 had cost 144.3 ms on the scalar union) → 1704 / 1808; and the **dense FFN f32 down
tile** (`chonk_dense_down_mma.cuh`, hi+lo f16 MMA, the activation no longer re-read 192×: 64.5 → 15.3 ms, 45.7 →
1.15 GB/card) → 1763 / 1903; the **GDN output and MoE latent down** on the same Q8 tile (37.0 → 11.8 ms, 19.1 →
12.7 ms) → 1798 / 1950; the **fused prep**: hc read + RMSNorm + Q8_1 quantization in one launch per site
(33.6 → 12.1 ms at 4096, launches 272 → 72, 20.6 → 8.3 GB) → 1811 / 1975; the **GDN WY sub-chunk solve default
from 128 rows** (`chonk_gdp_chunk.cuh`, the recurrence reassociated per sub-chunk; gdn 441 → 320 ms at 1024) → 2017
/ 2211; and the **router scores on hi+lo f16 tensor cores** (`chonk_router.cuh`, chunk >= 512; the f32 scores kernel
1.99 → 0.46 ms a layer at T=2418, moe 205 → 155 ms at chunk 4096) → 2064 / 2306; and the **shared expert's aligned
34-byte tile loader plus fused norm+quant, sqrelu+quant and owner-add epilogue** (`chonk_q8_proj_mma.cuh`,
69.7 → 56.5 ms at chunk 4096; `CHONK_Q8_PROJ_FUSE=0` restores the separate kernels) → 2085 / 2348; and the
**prefill attention core on the card's 8-head slice** (`chonk_attn_chunk.cuh`: 8-head dense pairs with one KV tile
per two tokens, 48 KiB swizzled shared, 2 blocks/SM, coalesced gather; at.core 51.1 → 22.6 ms, at.fold 5.2 → 2.8 ms;
`CHONK_ATTN_MMA_FAST=0` selects the exact 8-head gather) → 2134 / 2413; and the **batched attention prep**
(shared-tile DSA matvecs 32 rows x 16 tokens, per-token indexer prep + tiled Wq_b, two-row scores, one-block
top-k radix; own stages 35.7 → 10.6 ms at 4096, launches 560 → 288) → 2162 / 2464; and the **pre-converted f16
projection weight planes** (`chonk_proj_f16_stage.cuh`: per-card arena, each layer's Q8 values converted once a
pass, exact scales kept; gdn.mm 135.3 → 112.6 ms at 40.2 TFLOPS, shared 56.5 → 50.1, at.prj 16.0 → 14.4, +96
MiB/card; `CHONK_PROJ_F16=0` A/B, bit-identical) → 2188 / 2537; and the **MoE tile epilogue fused into the f16
scratch plus a 128-byte aligned h16 offset** (`chonk_moe_tiled.cuh`: the up pass writes its sqrelu result straight
into the f16 scratch, the f32 `gu` round-trip and conversion launch gone, bit-identical to the rounded f32
epilogue) → 2224 / 2580; and the **prefill chunk ring fused into the residual write and the consumer's norm/q8**
(`chonk_ring_chunk.cuh` `k_fuse` / `push_fuse`, `chonk_rows.cu`: one launch does the 3072-wide exchange, the
`rows_hc_write` update and `rows_hc_norm_q8` / `rows_hc_norm2_q8`, bit-identical to the reference kernels; the 144
write and 144 prep launches per pass are gone, ~286 launches fewer; `CHONK_RING_FUSE=0` falls back) → 2366 / 2712;
and the **GDN WY solve rewrite** (`chonk_gdp_chunk.cuh`: float4 prep/state, parallel pair dots, warp-column D solve
with the CTA-barrier partial fallback; `chonk_gdp_chunk_test` max abs y 4.8e-6, state 1.7e-6 vs the per-row step)
→ 2423 / 2833; and the **MoE router select/job table** (select 3.15 → 1.10 ms, job table 2.16 → 0.55 ms) plus the
**dense FFN double-buffered hi+lo tile** (dense 31.1 → 27.5 ms) → **2497 / 2825**; opt-in **B24 compressed ring**
(`CHONK_RING_F16=b24`, 3.125 B/value, ring 341 → 301 ms) → **2547 / 3001**. The shared ring slots now use a fixed N stride in the token path (`hc_write_ring`,
`hc_write_read_ring`, `moe_part2`), fixing a rare race where LAT=768 slot 1 overlapped N slot 0. At 4096 the
2418-token prompt is one chunk; at 1024 it is 1024 + 1024 + 370. Decode's router scores got the same header's
prefetch/stream form (20.4 → 13.2 µs a layer, 0.57 → 0.37 ms/token).

Eight non-bit-identical paths (five tensor-core kernels, the GDN WY solve, the decode attention fast kernel and the
opt-in compressed prefill ring) are admitted by *token* identity against llama.cpp on the 2418-token prompt at chunk
1024 (default: generated tokens 2..32 equal llama.cpp's, 31 tokens, with token 1 the leading-whitespace near-tie 1266
against 2733; with `CHONK_ATTN_MMA_FAST=0` the first 32 tokens are identical, 1..32) and `--ref` 8/8, not by logits;
against a host fp64 reference they are the same class or closer than the chain they replace:

| path | switch back to dp4a / scalar | accuracy vs host fp64 |
|---|---|---|
| expert tile, default from 32 tokens (`CHONK_MOE_TILED_MIN`) | `CHONK_MOE_TILED=0` | 8.9e-8 vs scalar 1.79e-4 of the row's L1 |
| GDN projections (`chonk_gdp_proj_mma.cuh`) | `CHONK_GDP_PROJ_MMA=0` | max \|diff\| 2.86e-6 vs dp4a; 2e-8 of L1 |
| Q8 projections: shared, dense, attention (`chonk_q8_proj_mma.cuh`) | `CHONK_Q8_PROJ_MMA=0` | ≤ 1.6e-8 of L1 (dp4a ≤ 8.6e-9) |
| dense FFN f32 down hi+lo (`chonk_dense_down_mma.cuh`) | `CHONK_DENSE_DOWN_MMA=0` | 2.0–2.25e-8 of L1 (f32 chain 5–8e-9) |
| GDN WY sub-chunk solve, default at chunk ≥ 128 (`chonk_gdp_chunk.cuh`) | `CHONK_GDN_WY=0` | mixer y within 3.8e-5 of the bit-identical chain (state 2.1e-6); logits max \|dlogit\| 8.5, token identity holds at 128..4096 |
| router scores hi+lo f16 MMA, chunk ≥ 512 (`chonk_router.cuh`) | `CHONK_ROUTER_MMA=0` | 1e-6 of the row's L1; 0 expert-id slots differ over 143k at width 256 and 287k at 1024; max wt diff 1.3e-6 |
| decode attention fast 8-head split kernel (`chonk_attn_mma.cuh`) | `CHONK_ATTN_MMA_FAST=0` | ≤ 2.1e-6 vs the exact kernel (large-logit stress 1.4e-5 < 2e-5); the exact 8-head range path is bit-identical |
| compressed prefill ring, opt-in B24 (`CHONK_RING_F16=b24`, `chonk_ring_chunk.cuh`) | `CHONK_RING_F16=0` | block-scaled 24-bit fixed point (32 values/float scale): max err 1.68e-7 of block max, rms rel 1.4e-7; token identity at chunk 4096 exact 32/32, chunk 1024 matches llama.cpp 32/32 (2733 34...2731; default's leading near-tie is 1266), chunk 256 exact, chunk 370 only token 1 near-tie, chunk 128 leading near-tie with the offset-1 chain; ring 341 → 301 ms at chunk 4096 |

Strict bit-identity (`--check` 1024/1024 rows at `0.000e+00`, 32/32 tokens) is
`CHONK_MOE_TILED_MIN=371 CHONK_MOE_TILED=0 CHONK_GDP_PROJ_MMA=0 CHONK_Q8_PROJ_MMA=0 CHONK_DENSE_DOWN_MMA=0
CHONK_GDN_WY=0 CHONK_ROUTER_MMA=0 CHONK_ATTN_MMA_FAST=0`. With these paths on, `--check` at chunk 1024 is not
bit-identical by design (with `CHONK_MOE_TILED=0`, the rest on: 1014/1024 top-1, max |dlogit| 8.679).

Decode moved from the first 2-card forward's **124.3 ms/token (8.0 tok/s)** through 11.32 ms (88.3) to **8.04–8.10 ms
(123.5–124.3 tok/s; ring-fused write+read `k_write_read_ring` does the publish/consume plus the consumer's norm and
q8_1 quant in one launch, `attn_mix`/`gdp_mix`/`dense_ffn`/`moe_part1`/head take pre-quantized inputs, gdp_hist and
the history copies gone, launches 655 → 478), and **wo's q8_1 quantize fused into the GDN step epilogue plus
step kernel tuning** (`chonk_gdp_subwarp.cuh` `y_q8`, conv preload, warp-parallel gate, spread rescale; the
separate gdp_yq launch gone) → 7.89–7.90 ms (126.6–126.7 tok/s), and **decode attention: KV append fused into the
attention launch, fast 8-head gather and single-launch DSA decode index+top-k** (`chonk_attn_mma.cuh`,
`chonk_attn_gather_fused.cuh`, `chonk_attn_pre.cuh`: append 8 launches -> 0, DSA 7 -> 4 launches a layer, gather
20.7 -> 15.7 us at 2048 columns; prompt-2418 decode 8.99 -> 8.59 ms) → 7.80–7.81 ms (128.1–128.2 tok/s), **decode
matvec variants + token-overhead cuts** (fused qkv, conflict-free persistent quant+matvec, NV loads; ring peer loads
hoisted, pinned logits staging, no start-of-token drain) and **long-context attention** (DSA index A split, fast
top-k row, wider gather launch; prompt-2418 decode 8.59 → 8.24 ms) → **7.58–7.59 ms (131.8–131.9 tok/s)**: decode attention's 8-head fast split kernel (each card computed all 16 heads from zero query rows
before; 25.0 → 11.2 µs a call at valid 512, 23.2 → 14.2 at 2048, ~0.22 ms/token), the DSA gather kernels'
8-head range path (`chonk_attn_gather_fused.cuh`, bit-identical owned heads: 30.0 → 21.5 µs at cache 2048, 34.4 →
24.9 at 4096; 2418-context decode 106.1 → 106.4-106.7 tok/s), the router's prefetch/stream form
(20.4 → 13.2 µs a layer), the MoE fused block (routed up 406 → 480 GB/s with the chunk union's four-row geometry and the Q8
reader's U16 tail gone), gdp_proj at 91% of the stream, head at 96% of DRAM. 147 tok/s is the stream roofline at
5.53 GB/token and 815 GB/s. The per-step tables from the earlier milestones, the roofline arithmetic and the
commands are in [nemochonk-speed.md](nemochonk-speed.md); the prefill stage profile is below and in the commit
messages. The playbook for porting the next model (loop, gates, agent brief, patterns, negatives) is
[port-playbook.md](port-playbook.md).

**The 900 GB/s figure these tables use is an assumption, and the cards' measured plain-stream ceiling is 810–821 GB/s**
(`gdp_proj`'s probe: a `uint4` stream of the same 30.4 MB runs at 809.9 GB/s on the PCIe-32GB card and 821.1 on the SXM2).
Every roofline below should be read as ~90% of the number shown: decode's 5.53 GB/token at 815 GB/s is **6.8 ms
(147 tok/s)**, not 6.4 ms, and the prefill floor is correspondingly ~10% higher than quoted.

Decode at 7.58 ms is 90% of the 147 tok/s stream floor; what remains is the fused MoE (routed up/down ~600 GB/s
after the shared-up fold and tail quantize), gdp_proj at 91% of stream, the exchange latency (ring stages
~1.2 ms/card before the overhead cuts) and the MoE router/matvec stages. The
prefill pass at chunk 4096 (wall ~856 ms default; ~806 ms with B24): ring ~341 ms default / ~301 ms B24 (PCIe;
opt-in `CHONK_RING_F16=b24`; f16 compression fails token identity at chunk 128/370), gdn (gdn.mm 112.6 at 40 TFLOPS
after f16 preconversion; WY solve rewritten; wo 10), moe ~129 ms (expert tile ~100 ms at 35 TFLOPS / 388 GB/s;
router+latent after their tiles), attn ~52 ms (core 22.6 + fold 2.8 + prep 26.6), shared ~50, dense 27.5, prep ~2,
write 0 (fused), conv 8.1. Flash-Next's 250 tok/s is
batched and speculated (config `--batch 6 --lookup 15 --spec 6`), so the single-stream target is its per-request
rate, not 250.

Next: the running prefill/decode speed loop; then the Engine integration (lanes/windows/batch, ring sums,
lookup/MTP speculation, graph replay).

## Open questions

- 3- and 4-card splits: `chonk_plan` takes any count up to 8 with uneven runs (`run_lo`: 6/5/5 q heads, 8/8/8 GDP
  groups, 43/43/42 FF blocks) and `chonk_forward` derives each card's slices from the plan. The exchange is written
  for two cards only: `sum_across` (`chonk_forward.cu:874`), `ring_fused()` (`:950`), the fused `elem_*_ring` kernels
  and prefill `sum_rows` (`chonk_rows.cu:970`) check `nc == 2` and otherwise fall back to a pinned-host D2H/add/H2D
  sum (correct, slow). A third card needs both peers' partials per card (2N bytes; or a ring reduce-scatter at 4/3 N,
  two serial hops).
- The K/V cache and the DSA indexer key are replicated on every card (`attn_k/v` are COPY, `chonk_forward.cu:484-494`;
  the 1 KV head is shared by each card's q heads), so only the weights shrink with card count: 26.87 GB -> ~17.9 GB a
  card for MXFP4 at 3 cards (Q4_K_M 59 GB -> ~19.7 GB).
- Draft-layer q4_0 build: the provided MTP file is f16 (5 GB); sfnx's draft path wants its own quantized expert
  file. Vision (mmproj) is not wired into the speed path.
