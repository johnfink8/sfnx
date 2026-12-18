# NemoChonk decode: the measured record

The numbers behind [nemochonk.md](nemochonk.md)'s Speed section: what each step changed, what the kernel tests
measured before and after, the roofline, and where a token's 14.5 ms goes. One request, greedy, one token a time,
no draft/MTP, positions below 2048 unless a row says otherwise. The runs are this checkout's, 2026-12-17 20:30 to
2026-12-18 02:10 local (the 8.0 tok/s baseline is the first of them).

Throughout, **measured** means a program in this checkout printed it and the command is named; **counted** means
arithmetic on the GGUF's tensor shapes (the model's own bytes), not a runtime sample; **computed** means arithmetic
on measured or counted values. Nothing here is an estimate presented as a measurement.

## The box and the split

| | |
| --- | --- |
| cards | 2 × Tesla V100-PCIE-32GB (SM 7.0, 80 SMs, 1380 MHz), GPUs 1 and 2 for the whole-token runs |
| GPU 0 | the 16 GB V100-SXM2: not used by the whole-token runs. Some kernel rows ran there (Q8 pack, attention, DSA); the GDP, MoE and ring rows ran on 1/2. Each test prints its card. |
| build | sm_70, CUDA 12.9, g++-14 |
| trunk | MXFP4_MOE, 53.36 GB of tensor bytes (`bin/chonk_probe` prints it) |
| per card | 26.83 GB of weights + 890.0 MB of packed Q8 slices (184 slices); `bin/chonk_bench` prints 26,208 MiB used a card |
| token | 40 layers on both cards; ~1,100 stream operations a card (an audit of the forward's launches counts 1,108; the graph harness's stand-in token is 1,384 nodes) |

## Commands

Build the whole-token programs (`FNX_MODEL=chonk` selects the model, as everywhere):

```sh
FNX_MODEL=chonk make -j2 bin/chonk_run bin/chonk_bench bin/chonk_rows_test bin/chonk_serve
```

The 8/8 gate (the command the port is held to):

```sh
CUDA_VISIBLE_DEVICES=1,2 bin/chonk_run \
  /home/joe/models/nemochonk/NemoChonk-Nano-95B-A7B-Preview-MXFP4_MOE-00001-of-00002.gguf \
  --tokens data/chonk-ref/prompt-instr.bin --steps 8 --gpus 0,1 \
  --ref data/chonk-ref/mxfp4-greedy.lgr
```

Its last lines are `generated: 34 1073 2731 14852 1376 3236 9031 147699` and `top-1 match: 8/8`; the load line
above them is `weights and buffers ready in 5.5 s` (5.5–5.9 s in the day's runs). The `17 positions in ... (N
ms/token)` line on the same run is **not** the current decode rate: 17 positions is too short, and it has printed
9.1 and 13.0 ms for the same run shape with the box's co-tenant. The 8/8 line is the gate; the current decode number
below comes from 309 positions.

Serve at 262k through the engine, or through the front end on port 8098 (`serve/nemochonk-2card.json` sets the
cards and the port):

```sh
CUDA_VISIBLE_DEVICES=1,2 bin/chonk_serve \
  /home/joe/models/nemochonk/NemoChonk-Nano-95B-A7B-Preview-MXFP4_MOE-00001-of-00002.gguf \
  --gpus 0,1 --max-context 262144

/home/joe/sfnx-q4/.venv/bin/python -m front.server --engine sfnx --config serve/nemochonk-2card.json
```

The kernel table's programs are single `nvcc` lines (each tool's header has its own); the two MoE tests are the ones
that link `src/gguf.cpp`:

```sh
CUDA=/usr/local/cuda/bin/nvcc; F="-O3 -std=c++17 -arch=sm_70 -ccbin g++-14"
$CUDA $F tools/chonk_q8_pack_test.cu             -o /tmp/chonk_q8_pack_test
$CUDA $F tools/chonk_gdp_fast_test.cu -I src     -o /tmp/chonk_gdp_fast_test
$CUDA $F tools/chonk_dsa_topk_fast_test.cu       -o /tmp/chonk_dsa_topk_fast_test
$CUDA $F tools/chonk_attn_mma_test.cu            -o /tmp/chonk_attn_mma_test
$CUDA $F tools/chonk_router_test.cu              -o /tmp/chonk_router_test
$CUDA $F tools/chonk_elem_ring_test.cu -I src    -o /tmp/chonk_elem_ring_test   # wants two cards
$CUDA $F -DFNX_27B=0 tools/chonk_moe_fused_test.cu  src/gguf.cpp -o /tmp/chonk_moe_fused_test
$CUDA $F -DFNX_27B=0 tools/chonk_moe_fused2_test.cu src/gguf.cpp -o /tmp/chonk_moe_fused2_test
```

## The progression: 8.0 to 65 tok/s (commit `1c8f421`)

Every row's ms/token is the whole token its commit reported from `bin/chonk_run` (its `N positions in T s (X
ms/token)` line); tok/s is `1000 / ms`. These 8.0–65 rows are the 17-position gate run, the same run shape
throughout, so the steps compare like for like with each other; they are not directly comparable with the current
14.5 ms, which is a 309-position run. The current code prints `top-1 match: 8/8` on the gate above; the per-kernel
exactness claims are the ones in the kernel table's `exact` column.

| change | ms/token | tok/s |
| --- | --- | --- |
| baseline: f32 dots, one tensor a launch | 124.3 | 8.0 |
| Q8_0 and MXFP4 `__dp4a` int8 dots | 90.5 | 11.0 |
| one activation quantize a stage (was one a tensor: 588 redundant launches) | 67.4 | 14.8 |
| MXFP4 expert half2 kernel, activation staged in shared memory (6.2× the f32 kernel) | 59.5 | 16.8 |
| async cross-card sum transfers | 58.6 | 17.1 |
| device-side GDP gates (no blocking alpha/beta copies) | 51.4 | 19.5 |
| fused two-launch MoE with device ids (no 28 D2H, no 1,120 launches) | 43.7 | 22.9 |
| one-launch batch GDP, 12 groups in 12 CTAs (12.3× the serial calls) | 18.6 | 53.8 |
| 16-bit Q8 weight loads (`__ldg` + `__byte_perm`; 1.9× dp4a, bit-identical) | 15.7 | 63.7 |
| register-state GDP step (3.2×/layer), head kernel, persistent GDN mixer (10 matvecs → 1 launch) | 15.6 | 64.1 |
| tensor-core attention + fast DSA top-k (DSA ids exact; attention within 5e-4) | **15.4** | **64.9** |

**After the 65 tok/s milestone.** The next commit (MXFP4 fused pair, 16-byte code loads and PRMT decode) measured
14.6 then 13.7 ms (73 tok/s) on a quiet box. The commits after it added the packed Q8 arena, DSA on the tensor-core
attention with no readback, the fused argmax, the batched prefill rows, the masked router select and the two-kernel
MoE part 2; their measured wins are in the kernel table below.

## 2026-12-18: 65 → 87.4 tok/s (89.3 served)

Two things changed in how the number is taken, and they matter more than any single kernel. First, `bin/chonk_bench`
runs the served path (`Forward::token`), while `bin/chonk_run --steps` goes through `Forward::rows` with T = 1, which
carries the per-chunk overhead: the same commit reads 14.4–14.5 ms there and 11.4 ms in the bench. Second, the
machine was quiet: one compiler process holding two cores was worth ~1.2 ms/token in a host-issue-bound loop.

| commit | change | decode, `bin/chonk_bench --gen 256` |
| --- | --- | --- |
| `7e505d9` | MoE part 2 as two kernels | 15.0 ms, 66.7 tok/s |
| `91a4024` | GDP state keeps only its 64 live columns (128 were dead: `v` is zero-padded); the hc read+norm preamble fused and float4 (`elem_hc_read_norm_f4`, 101 pairs a token, 9.7 → 5.65 µs each); DSA indexer 5 → 2 launches and the step 7 → 4; argmax ties by id across warps too | **11.98 ms, 83.5** |
| `4ae65af` | DSA attention reads the paged K/V by id inside the tensor-core kernel (98.3 → 32.8 µs a layer at 2050, 3.0×, bit-identical); the sampler runs on device (0.102 vs 0.394 ms a token, 0 diffs over 12k seeded draws); the loader fills with 4 threads (6.0 → 4.6 s) | **11.44 ms, 87.4** |

Measured now, all with the gate green (`top-1 match: 8/8`):

```sh
CUDA_VISIBLE_DEVICES=1,2 bin/chonk_bench MODEL.gguf --gpus 0,1 --prompt 10 --gen 256 \
  --ref data/chonk-ref/mxfp4-greedy.lgr
#   load 4.60 s | prefill 85.2 tok/s | ttft 0.118 s | decode 87.4 tok/s (11.44 ms/tok) | 8/8
```

Through the front end (`:8098`, `serve/nemochonk-2card.json`, 262144 context), three greedy requests of 64 tokens:
**89.3 tok/s (11.20 ms/token)**. A 2418-token prompt on the same server, i.e. the DSA path live: prompt 199.1 tok/s,
decode **85.0 tok/s**. VRAM 26,786 MiB a card at 2048 positions.

For reference the same weights and cards under llama.cpp `80ca635` measured 58.6 tok/s at 8k context: the port is now
1.49× that in the bench and 1.52× served, with the width split doing what it was built for.

## Kernel table

Each row is one test program's own before/after, interleaved or block-min as its header says, on the real shape.
"Exact" is what that test asserts: `bit` means bit-identical to the reference path, `5e-4` the tensor-core
attention's absolute bar (measured 2.4e-7 at 2048 positions), `exact ids` the DSA selection's ids and mask.

| kernel | before | after | exact | measured by |
| --- | --- | --- | --- | --- |
| Q8 packed matvec, 3072×12288 | 34-byte blocks 104 µs (383 GB/s) | packed 55 µs (765 GB/s; planar activations 52 µs) | bit | `tools/chonk_q8_pack_test.cu` |
| Q8 packed matvec, 3072×3072 | 29–63 µs, SM-clock sensitive | 16 µs (650–690 GB/s) | bit | `tools/chonk_q8_pack_test.cu` |
| MXFP4 fused MoE, routed pair (a card's 2048/2048 slice, 10 experts) | 61.7 µs/layer/card (two kernels, 1-byte block loads) | 39.1 µs (2 launches, 16-byte code loads + PRMT); 4.58× the 40-launch loop's 179.2 µs | bit | `tools/chonk_moe_fused_test.cu` |
| MoE part 2 (norm, latent up, shared expert, add: 10 stream ops) | 50.2 µs/layer/card | 22.7 µs (2 launches); the whole layer 90.1 → 73.1 because the shared up joins the routed down/mix launch (15 → 7 launches a layer) | bit | `tools/chonk_moe_fused2_test.cu` |
| GDP step, 12 groups | 70.2 µs/layer (state in 66 KB of smem) | 22.1 µs in registers, 21.2 µs staged (registers + a 33 KB stair) | bit | `tools/chonk_gdp_fast_test.cu` |
| Router select, 512 experts, top-10 | 23.4 µs/launch (rank select) | 11.4 µs (masked select); 10.4 µs warm | bit | `tools/chonk_router_test.cu` |
| Ring consumer, fused | 11.52 µs/exchange, N=3072 (`k_ring_sum` + consumer) | 9.38 µs (1 launch) | bit | `tools/chonk_elem_ring_test.cu` |
| Ring consumer, fused, n=768 | 10.08 µs (write), 11.11 µs (latent norm) | 7.78 µs, 8.76 µs | bit | `tools/chonk_elem_ring_test.cu` |
| Dense attention, 2048 positions, 1 token, 16 splits | half2 1,003.5 µs | MMA 31.7 µs (31.6×) | 5e-4 | `tools/chonk_attn_mma_test.cu` |
| DSA top-k, n=262144, k=2048 | 1,344.5 µs (radix) | 55.3 µs (24.3×) | exact ids | `tools/chonk_dsa_topk_fast_test.cu` |
| DSA top-k, n=32768, k=2048 | 187.4 µs | 25.6 µs (7.3×) | exact ids | `tools/chonk_dsa_topk_fast_test.cu` |

The attention row is at 2048 positions; at short context the same kernel runs one split and the per-layer time is
smaller (the test's 8-position case is one split). The DSA rows at n=262144's `equal` and `nan` inputs are slower
(1,144.8 and 268.3 µs) because every score ties or is NaN; the 55.3 is the uniform case, and real indexer scores sit
between the uniform and `plateaus` (see the test's sweep).

The router row is the select kernel alone; with the gate matvec the router launch was 33.6 → 20.7 µs/layer in the
commit that landed the masked select.

The GDP row's times are the test's 128-column measurement; the source now keeps only the 64 live state columns (the
model zero-pads 64 of 128), which halves the staged stair and its global state bytes but leaves the register kernel's
arithmetic and the three-update chain untouched. That later kernel is not retimed in the table's terms here.

## The roofline and the 14.5 ms

The token's weight bytes, counted from the GGUF's shapes and the top-10 routing:

| counted | GB/token |
| --- | --- |
| 32 GDN layers' five Q8 projections | 2.09 |
| 28 MoE layers: routed experts 0.936, shared expert 0.749, latent down/up 0.140, router 0.047 | 1.87 |
| vocabulary head, 262144×3072 Q8_0 (427.8 MB a card, 855.6 MB over two) | 0.856 |
| 4 dense FF (3072×12288 up and down, Q8) | 0.32 |
| 8 attention layers (q 3072×4096, k/v 3072×256, o 4096×3072) + indexer | 0.24 |
| embedding row, norms, GDP state reads, K/V and indexer reads at 2048 | ~0.15 |
| **total** | **5.53** |

At 900 GB/s (the device's measured streaming peak: the packed-Q8 test prints 898 GB/s and 810 GB/s on its
3072×12288 case, and the head kernel reaches 861 GB/s on the real output weights), 5.53 GB is 6.14 ms, or **162
tok/s**. The current 14.5 ms is **69 tok/s, 42% of that roofline** (computed). The gap is not the scalar kernels'
arithmetic:

- **Host issue.** A card's token is about 1,100 stream operations (the launch audit's 1,108). The graph
  harness, whose stand-in token runs the same shapes and kernel sequence as `Forward::token`, prints **6.5 ms of
  host enqueue** for 1,384 launches a card; in the harness one graph launch a card cuts that to 0.97 ms and the
  token from 14.48 to 13.74 ms min, the replay bit-identical. That is the largest single line. The shipped
  `Forward::token` still runs eager.
- **The ring.** 72 N-wide and 28 latent exchanges a token. The fused exchange measures 9.38 µs (N=3072) and 8.76 µs
  (the latent norm); 72 × 9.38 + 28 × 8.76 = 0.92 ms (computed). Fusing the consumer's add saved 2.14–2.35 µs an
  exchange, 0.22 ms a token (measured by the ring test and printed there).
- **The experts.** The routed block — router, latent down, the ten experts' up/down slices — is 1.04 GB/token
  (counted; the 0.936 GB of routed matrices plus the latent down and the router). A MoE layer is 108.3 µs a card and
  there are 28, so 3.03 ms of the token is the MoE launches (measured per layer, multiplied). The rest of a
  short-context token is 0.68 ms of GDP (21.2 µs × 32) and 0.5 ms of head (`tools/chonk_head_test.cu` prints
  496.8 µs and 861 GB/s on a card's 427.8 MB slice); the 8 attention layers are 0.25 ms at 2048 positions
  (31.7 µs × 8) and less at 309, where the DSA top-k does not run.

These overlap — the host enqueues while the cards run, and the two cards run their halves in parallel — so they do
not add to 14.5. They are the measured lines, not a budget.

## TTFT and the first tokens

`bin/chonk_bench` prints TTFT as the prompt's forwards plus the first logits fetch (the head included). Quiet-box
rows, GPUs 1,2:

| prompt tokens | TTFT | run |
| --- | --- | --- |
| 1 | 0.0205 s | one |
| 5 | 0.0835 s | one |
| 10 | 0.1516 / 0.1519 / 0.1570 / 0.1600 s | four |
| 10, busy cards | 0.1791 / 0.1834 / 0.3418 s | three, a co-tenant on the cards |

The marginal rate is ~15.7 ms a token, the same as the decode rate at that commit. `bin/chonk_rows_test` measures
the prompt path alone (the head's fetch follows outside its timer) at 2000 tokens:

| path | 2000 tokens | per token |
| --- | --- | --- |
| `Forward::token`, one at a time | 23.26–23.31 s | 11.63–11.66 ms |
| `Forward::rows`, chunk 16 | **7.80 s** | **3.90 ms** |

The 2000-token prompt is one token repeated to `--prompt-len`, so the routed experts stay hot; the 7.80 s is the
chunked prompt path's measured time on that input, not a general 2000-token prompt's TTFT. The projections-only
prototype (`tools/chonk_prefill_proto.cu`) reads 2050 tokens in 4.414 s (464 tok/s) with the attention cores, GDP,
elementwise and head excluded, so it is not comparable and is not a TTFT.

The `bin/chonk_run` rows (positions vs ms/token), for what that line means:

| positions | ms/token | state |
| --- | --- | --- |
| 1 | 192.6 | first port; startup-dominated |
| 10 | 129.4–130.5 | first port |
| 17 (the gate) | 124.3 at the baseline; 9.1–13.0 now | not a decode rate |
| 309 | 14.5–14.6 | current, shared box |
| 2050 | 13.1 | at the 65 tok/s commit, before the later commits |

## What is NOT measured

- **Sustained or thermal.** The numbers are 8–309 positions, a handful of repeats on a shared box. The 13.7 vs 14.5
  difference is a co-tenant, not a controlled A/B; no clock or temperature is logged.
- **Hardware counters.** No ncu/nsys: the GB/s figures are known bytes over a kernel's event time (or the head's own
  stream comparison), not DRAM counters. The 5.53 GB/token is counted from shapes, not sampled.
- **Batching, lanes, drafts, speculation.** One request, greedy, no MTP and no lookup; nothing in this record is a
  batched or speculated rate.
- **The 262k operating point.** The 262144 `--max-context` load and allocation are checked, but the largest decode
  measured is 2050 positions; no decode at 262k positions is timed here.
- **More or fewer cards.** Everything is the two-card width split on this box. 4, 6 and 8 cards build; none ran.
  There is no NVLink here, and the ring's bandwidth as GB/s is not measured (only its per-exchange time).
- **Served throughput after the last commits.** The front end's 74.7 tok/s belongs to an earlier kernel set; the
  serve command above is current, but its rate after the packed-Q8/router/MoE-part-2 commits is not retimed.
- **Whole-model quality.** Exactness here is the gate's top-1 8/8 and each test's own bar. No KL, perplexity or
  reference-logit run is part of this page.
- **Other quants and paths.** Q4_K_M's Q6_K expert downs, CPU expert streaming, int8 K/V, and the uncommitted
  working tree's newer variants are not in these numbers.
