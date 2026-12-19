# Bringing the next model up on sfnx — the loop, the gates, the agent brief

Distilled from the Mistral 5 Nano (`NemoChonk-Nano-95B-A7B`, `FNX_MODEL=chonk`) port on 2× Tesla
V100-PCIE-32GB, 2026-12-17 … 18. Read this with [nemochonk.md](nemochonk.md) (what the port is) and
[nemochonk-speed.md](nemochonk-speed.md) (the decode record). Every number below was measured on this
box; the commit messages in `johnfink8/sfnx` PR #43 carry the per-step evidence.

![The model-port loop](port-loop.svg)

## The one-paragraph version

Get a reference oracle on the same cards (llama.cpp built for sm_70), make the GGUF contract and the
tokenizer measurable, get **one correct token** through the width-split forward (strict bit-identical
gate first), then run a **continuous loop**: profile the pass, name the biggest wall, dispatch one
subagent per stage slice with explicit files and gates, verify its patch myself on a clean worktree,
commit, push the fork branch `chonk`, update the PR body and these docs — and immediately re-profile.
Decode 124.3 → 7.58 ms/token (132 tok/s, roofline 147) and prefill 199 → 2497 / 2825 tok/s (chunk
1024 / 4096) in one day of that loop; strict bit-identical remains as an env recipe.

## 0. Fetch + oracle

| step | what | where it lives |
|---|---|---|
| GGUF | the published quant(s), shard hashes checked against LFS OIDs | `/home/joe/models/…`, `docs/nemochonk.md` "Fetched on" |
| tokenizer | extract the tokenizer (e.g. tekken XTASK) → pack; round-trip against llama.cpp `llama-tokenize` | `data/tokenizer-<name>`, `tools/*_tokenizer_test` |
| oracle | build llama.cpp at a fixed commit for `sm_70` (`-DGGML_CUDA_F16=ON`-style, `CMAKE_CUDA_ARCHITECTURES=70`) | `/home/joe/llama-<model>` |
| reference logits | `ref/fnx_logref` → `.lgr` (10-token prompt, greedy path) | `data/<model>-ref/*.lgr` |
| token identity | a reference greedy continuation on the long prompt (`/tmp/llama_2418_65.txt` here) | 64 ids |
| contract | GGUF metadata (arch, geometry, tokenizer, chat template), tensor names/types, layer-kind pattern | `bin/chonk_probe`, `docs/…` "Tensor map" |
| memory | 262k context fit (K/V + indexer state + weights per card) | loader log, `--max-context` run |

GPUs are shared with production (`sfnx-q4`, speech, ComfyUI). Take them for the port; restore at the
end; never assume the box is quiet.

## 1. Contract + split

- `FNX_MODEL=<name>` and a Makefile default target; hard errors (not silent misbuilds) when the wrong
  model is selected (`#error`/compile guard, `bad(...)` at runtime).
- Width split is the point of sfnx: every split tensor is expressed in *units* (`chonk_plan.cpp`:
  `{rows|cols, segments, unit, units}`) and `run_lo(total, ncard, c)` handles **uneven** runs; the
  first query-head layer and first GDN layer name each card's `nhead/head0`, `ngroup/group0`.
  - 2 cards: 16 q heads → 8+8; KV head (1) is **replicated** (`COPY`), not split; K/V cache and DSA
    indexer key are replicated per card.
  - N cards (`1..8`) work in the plan; the exchange is 2-card only (see "Open" in `nemochonk.md`).
- Loader: one arena per card, packed Q8 slices (`T_Q8_PACK`, 32+4 layout) to save VRAM, MXFP4 expert
  blocks copied as-is; a probe tool prints bytes/card and the tensor map before any kernel runs.

## 2. First forward + gates

A "correct" port is defined by **two gates**, not by logits:

1. **`--ref 8/8`**: greedy top-1 match over 8 steps against the llama.cpp `.lgr`.
2. **Strict `--check`**: the prompt pass (`rows`, chunked) must match the one-token path on every
   row: `1024/1024 bit-identical logits, max|dlogit| 0.000e+00` at chunk 1024.

The **strict bit-identical recipe** (all switches off — new models will get their own names, same
shape):

```sh
CHONK_ATTN_MMA_FAST=0 CHONK_ROUTER_MMA=0 CHONK_GDN_WY=0 \
CHONK_MOE_TILED_MIN=371 CHONK_MOE_TILED=0 CHONK_GDP_PROJ_MMA=0 \
CHONK_Q8_PROJ_MMA=0 CHONK_DENSE_DOWN_MMA=0 \
bin/chonk_long_chunk_test MODEL --gpus 0,1 --tokens prompt.bin --prompt 1024 --chunks 1024 --check
```

**Admission rule for every non-bit-identical optimization**: it is a rounding change of a faster
algorithm (tensor-core MMA, reassociated solve, fused epilogue). It ships only behind an env switch
(default on if admitted), only if it passes:

- `--ref 8/8`;
- **token identity** against the llama.cpp continuation on the 2418-token prompt, at the default
  chunk width: `bin/chonk_tiled_gen MODEL --tokens prompt-2418.bin --chunk 1024 --gen 32` equals
  llama's tokens 2..32 (31/31) with token 1 the known leading-whitespace near-tie (`1266` vs `2733`),
  or exactly 1..32 with the fast-attention switch off; a 64-token run where practical;
- the strict recipe with the switch off still reads 1024/1024 at `0.000e+00`.

Never admit on logit closeness (`--check` with tiles on is ~1014/1024 top-1, max |dlogit| ~8.7 —
the trunk amplifies 1e-6 changes chaotically through int8 activation quant + discrete router
top-k; a 1e-8 local difference grows to O(1) logits). Prefer local accuracy vs a **host fp64
reference** when judging a new kernel's own arithmetic (`≤ 2e-8` of L1 is the class).

## 3. Profile, then cut one wall at a time

Two profile surfaces, both free when their env is unset:

| path | env | what it prints |
|---|---|---|
| prefill `rows` | `CHONK_ROWS_PROF=1` on `chonk_long_chunk_test` | per-phase ms/launches (`P_CONV P_GDN P_RING P_MOE P_SH P_DENSE P_PREP P_APROJ P_AAPP P_AKEY P_AIDX P_ASEL P_ACORE P_WRITE P_HEAD`), printed with the pass |
| decode `token` | `CHONK_DECODE_PROF=1` + `chonk_decode_profile` (+ `/tmp/decode_profile_refit.patch` re-applied to the current `chonk_forward.cu`) | stage ms/token on the slower card, launches, bytes, GB/s vs the 815 floor; the event-pair tax is ~2.5 µs/pair so compare shares and scale to the uninstrumented rate |

Measured floors / hardware facts on this box (2× V100-PCIE-32GB, Xeon W-2145, PCIe Gen3, no NVLink):

| quantity | measured |
|---|---|
| plain stream ceiling | **810–821 GB/s** per card (use 815) |
| decode stream roofline | 5.53 GB/token / 815 GB/s = **6.8 ms → 147 tok/s** (we reached 8.04 ms / 124) |
| f16 tensor peak | ~112 TFLOPS/card; our best tiles 33–40 TFLOPS (staging-limited), moe expert tile 35 TFLOPS / 388 GB/s |
| PCIe peer link, 2 cards, lockstep 2418×3072 | SM pull 6.5–7.3 GB/s; copy engine 9.2 GB/s isolated (both directions 18.4 aggregate) |
| copy-engine traps | peer copy behind `cuStreamWaitValue32` on the same stream never completes; a kernel launch on one card blocks the host while the other is parked in a value wait; `CU_STREAM_WAIT_VALUE_FLUSH` unsupported on these V100s |
| sm_70 | no TF32/TMA, `mma.sync.aligned.m8n8k4` row.col.f32.f16; dp4a for Q8 × Q8 |
| box | GPUs 1,2 are the 32 GB PCIe cards (GPUs 0 = 16 GB SXM2, used by services); `NODE` topology |

Every hit in the loop comes from re-profiling: as soon as a wall falls the next one becomes visible
(e.g. experts 44.6% → after the expert tile, GDN 30%, then ring 35% of a shorter pass...). Keep a
ranked table with the issuing `file:line`, bytes/card, achieved GB/s and the @815 floor.

## 4. Dispatch the swarm (agent brief template)

One agent per **stage slice**, not per task list. Give each: a self-contained brief, exclusive file
ownership, the gates, the discipline. The prompt that produced every win here looked like this:

```text
# Target
<stage name> is <ms of the pass, share> at <GB/s or TFLOPS> against <floor/file:line>. <what the
previous profile established and what it blamed.> Make it <goal>.

# Files you own
<src/x.cuh>, <new src/y.cuh if needed>, <test tool>. Call-site changes in src/chonk_rows.cu (or
chonk_forward.cu) ship as /tmp/patches/<Name>.patch against <HEAD hash>.

# Change
1. <measure / profile the sub-stages first>
2. <2–3 concrete directions, including one that might fail>
3. <arithmetic rule: bit-identical preferred; if a rounding change is needed, gate it with an env>

# Acceptance
- <per-stage ms before vs after, GB/s/TFLOPS>
- --ref 8/8; gen 32 chunk 1024 token identity (state 2..32 + near-tie or 1..32 with FAST=0);
  strict recipe --check 1024/1024 at 0.000e+00
- 2418-token rate at chunk 1024 and 4096 vs <current numbers> (2 runs, loadavg)
- a negative with numbers is a valid deliverable; do not ship a regression
```

Shared discipline block (paste into every brief):

```text
MODEL: /home/joe/models/.../MODEL-00001-of-00002.gguf
Rate: CUDA_VISIBLE_DEVICES=1,2 bin/chonk_long_chunk_test MODEL --gpus 0,1 --tokens
      data/chonk-ref/prompt-2418.bin --prompt 2418 --chunks 1024,4096 --max-pos 4096
Decode: CUDA_VISIBLE_DEVICES=1,2 bin/chonk_bench MODEL --gpus 0,1 --prompt 10 --gen 256 --ref
        data/chonk-ref/mxfp4-greedy.lgr
Gates: --ref 8/8; gen 32 chunk 1024 == llama tokens 1..32 or 2..32 + near-tie; strict recipe
       --check 1024/1024 @ 0.000e+00
flock: /usr/bin/flock -w 900 /tmp/chonk-gpu2.lock -c '<cmd>'   (absolute path; builtin leaks fd)
GPUs 1,2 >= 27600 MiB free; runs < 3 min; report loadavg with every number
Makefile does NOT track headers: rm bin/<tool> before make after a header edit
Work in a fresh worktree at HEAD; live tree is shared (Main commits); ship callsite changes as
/tmp/patches/<Name>.patch; one owner per file; only quote what you ran
```

Swarm mechanics that worked: 4–8 agents at once on distinct files (two cards shared under the flock),
each 20–60 min; check in via `write agent://<Name>` when a brief needs a decision; when an agent
reports, *I* verify on a clean worktree of HEAD + its patch, commit, push `git push fork <sha>:refs/heads/chonk`,
and update PR #43's body + the docs row before dispatching the next round. Negative results are
committed opt-in (with the numbers in the header) so nobody tries the same idea again.

## 5. Patterns that paid (copy these first)

| pattern | example | result |
|---|---|---|
| **Exact int8 block-sum HMMA** (`mma.sync.m8n8k4` f16 operands from int8, f32 accumulate, per-block scale `fmaf` in ascending k) | `chonk_gdp_proj_mma.cuh`, `chonk_q8_proj_mma.cuh`, `chonk_moe_tiled.cuh` | exact block sums, bit-identical to dp4a; GDN 2.25×, Q8 proj 1.6–2.7×, expert tile 3.75–6.33× |
| **hi+lo f16 MMA for f32 operands** (`hi=f16(x), lo=f16(x-hi)`, 3 or 4 products) | dense FFN down `chonk_dense_down_mma.cuh`, router scores `chonk_router.cuh` | 2e-8 of L1 vs fp64; dense down 64.5 → 15.3 ms, router scores 1.99 → 0.46 ms/layer |
| **preconvert weights to f16 once per pass** (int8→f16 exact, scale plane f32) | `chonk_proj_f16_stage.cuh` | 33 → 40 TFLOPS tile; gdn.mm 135 → 113 ms; +96 MiB VRAM/card |
| **fold the epilogue** (owner-add, quantize, norm, ring write+read) | shared expert `q8_proj_mma_add_owner`, `rows_hc_norm_q8`, `k_write_read_ring` | removes memsets/adds/launches; decode 8.48 → 8.04 ms |
| **per-card head slice** (never compute dead heads) | decode `chonk_attn_mma_heads`, chunk `chonk_attn_chunk_heads`, gather `chonk_attn_gather_mma_heads`; tensor-core WY solve `chonk_gdp_chunk.cuh` | attn core 51 → 22.6 ms, decode attention 0.37 → ~0.16 ms/token |
| **batched chunk prep** (layer-outer/chunk-inner, per-slice launches, shared memory tile) | chunk router GEMM, attention prep `chonk_attn_pre.cuh`, Q8 quant 8-lanes-a-block, prep fusion | router 229 → 94 ms; attn.pre 200 → 27 ms; quant 104 → 697 GB/s |
| **token-identity admission** for rounding changes | expert tile, Q8/GDN proj tiles, dense down, router MMA, fast attention, WY solve | each guarded by an env switch + the gates above |

Suggestions for any new model: the 4-bit/E8M0/block-scaled formats of the MXFP4 family (4-bit block 32,
E8M0 scale) and Q8_0/Q8_1 blocks appear in several models; start from the kernels in `src/chonk_*.cuh`
that already decode those layouts. Width-split arithmetic in a column-split projection produces a
partial per card and a cross-card sum — the residual-stream ring is the recurring tax; make the
exchange volume small (only what must be summed) and measure it early.

## 6. Negatives kept (so nobody re-derives them)

| idea | result (kept opt-in / rejected) |
|---|---|
| copy-engine ring overlap / CE lockstep | isolated CE 9.2 vs SM 6.5 GB/s, but in situ both lose (ring 489 → 621 ms overlapped; lockstep 1327/1487 → 1280/1436 tok/s). Default stays the SM pull. |
| GDN pipe at T=1 decode | fused/two-launch/ticket forms 16.4–18.8 µs/layer vs 14.77 monolith; decode 114.9 vs 116.4 tok/s. |
| packed MXFP4 on the decode MoE up | wins microbench (553 GB/s), loses served path 8.563 → 8.625 ms/tok. |
| f16 / lo8 ring compression | f16 halves the ring (355 → 190 ms) and prefill 2144 → 2543 / 2410 → 2891 tok/s, **but** breaks token identity at chunk 128/370 (diverge at token 25); lo8 (3 bytes) holds those at that base but breaks chunk 4096 at token 25. Both are rejected; opt-in `CHONK_RING_F16=b24` (block-scaled 24-bit fixed point, 3.125 bytes/value, 32 block-pulls) keeps token identity (chunk 4096 32/32, chunk 1024 matches llama.cpp 32/32, chunks 256/370/128 only the leading near-tie) and cuts the ring 341 → 301 ms / prefill to ~2960 / ~2500 tok/s. |
| WY solve at chunk 64 | flips token 1; default threshold 128. |
| f16-baked scale on 34-byte shared tiles | no faster (staging-bound), 3.5e-4 error. |
| fast CH64 packed DSA gather | 16.8 vs 21.7 µs but flips greedy token 24 at 2418 context; exact 8-head range path shipped instead (30.0 → 21.5 µs, bit-identical). |

## 7. Checklist for the next model (first day)

1. Fetch GGUF + quant(s); verify hashes; extract tokenizer → pack; build llama.cpp sm_70; capture
   reference logits `.lgr` and a long-prompt continuation file.
2. Dump GGUF metadata + tensor map (`bin/chonk_probe`-style): arch, geometry, layer-kind pattern
   (`pure_attn`/`moe`/`dense` arrays), tensor types and shapes; record the exact byte counts.
3. Write the per-tensor split spec in units; get `plan_cards` + per-card `nhead/head0/ngroup/group0`
   deriving from the plan; compute bytes/card and VRAM budget (weights + KV + indexer + state).
4. Wire the model constants and the new math (first correctness path may be plain CUDA); get
   `--ref 8/8` then strict `--check` 1024/1024 at `0.000e+00`; build an oracle logits tool for
   layer-by-layer debugging against llama.cpp.
5. Add a reference continuation gate (64 tokens) and a DSA/long-context check (past 2048).
6. Build a decode profiler (`CHONK_DECODE_PROF` events + `chonk_decode_profile`) and a prefill
   phase profiler (`CHONK_ROWS_PROF`); take the first ranked budget.
7. Dispatch the swarm on the top stages (template above). One agent per file; patches; flock;
   worktree; verify → commit → push fork `chonk` → PR body + docs update; re-profile and repeat.
8. Keep every rounding change behind an env switch and the token-identity gate; keep the strict
   recipe (all switches off) passing 1024/1024 at 0.000e+00; commit negatives with numbers.
9. Only when the profile shows a stage at its floor should the loop move on (stream, PCIe link,
   dependency chain, or tensor-core ceiling).
10. Update `docs/<model>.md` Speed row + PR body headline every time a verified win lands; agents
    read the docs, so stale docs waste their first 20 minutes.

## 8. Where the evidence lives

- `docs/nemochonk.md` — the port, the gates, the Speed row, the open questions.
- `docs/nemochonk-speed.md` — the decode record (kernel tests, roofline arithmetic).
- `docs/port-loop.svg` — the graphic above.
- Kernel header comments carry the per-step before/after and the reason for each switch; commit
  messages carry the same for the pass rate. `tools/chonk_*_test.cu` hold the bitwise/accuracy gates.
- Env switch index (chonk): `CHONK_MOE_TILED` / `CHONK_MOE_TILED_MIN`, `CHONK_GDP_PROJ_MMA`,
  `CHONK_Q8_PROJ_MMA`, `CHONK_Q8_PROJ_FUSE`, `CHONK_DENSE_DOWN_MMA`, `CHONK_ROUTER_MMA`,
  `CHONK_ATTN_MMA_FAST`, `CHONK_GDN_WY`, `CHONK_PROJ_F16`, `CHONK_RING_F16`,
  `CHONK_RING_PUSH`, `CHONK_RING_F16_ERR`, `CHONK_ROWS_PROF`, `CHONK_DECODE_PROF`,
  `CHONK_NORING`, `CHONK_NOSUM`, `CHONK_GDN_WY_CHECK`, `CHONK_MOE_PACK`, `CHONK_GDP_PIPE`,
  `CHONK_GDP_COLSPLIT`, `CHONK_GDP_ROWS`, `CHONK_GDN_SUBWARP`, `CHONK_RING_CHUNK`, `CHONK_ROWS_T`,
  `CHONK_MOE_CHUNK`.
