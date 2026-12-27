# Benchmarks

Every speed number here was measured on the reference box — three Tesla V100-32GB cards on PCIe Gen3, no NVLink — with
the build and config it came from. Correctness against llama.cpp is
[docs/verification.md](verification.md).

## How these are measured

- **Through the front end** unless a row says the lab. Requests go to the served engine over HTTP via
  `tools/strata_stream.py`, so tokenizer, streaming and the front end's own work are inside the number.
- **Greedy** unless a row gives a sampling setting. `ref/edit1` is a code-edit prompt (636 tokens), `ref/code1` new
  code (1,024), `ref/prose2` prose reasoning.
- **Solo decode** (`serve/solo_decode.sh`) runs edit1 and code1 three times each against prod, prose2 five times since
  it is sampled, and prints the engine's own line per request. **The lab** (`tools/lab.sh decode`) runs the same
  prompts with seeds fixed.
- **GPU utilization** is the mean over the run of all three cards, sampled during the run.
- A range is the spread across runs, not a confidence interval.

Decode speed is tokens a round over the round's time. One verify window checks the drafts (1 to 6, as many as pay at
the request's measured acceptance: a 3-row window ~13 ms, 5 rows ~16) or up to 15 from n-gram lookup (~28 ms with 16),
and costs the same however many survive. Code, and edits above all, draft well; prose drafts poorly — 47% of drafts
accepted at prod's sampling, 34% at temperature 1.0. That difference is most of the spread in the tables below.

## Mistral 5 Nano

Measured 2026-12-27 (rows that say otherwise on their own date) on three Tesla V100-32GB cards on PCIe Gen3, no NVLink,
with `make FNX_MODEL=nano` (the three-card `sm_70` schedule in `src/nano_v100/`) and `serve/sfnx-nano.json`:
NemoChonk-Nano-95B-A7B UD-Q4_K_XL, every expert in VRAM, Q8_0 draft block, 1,048,576 context, six lanes, split K/V,
overlapping prefill and decode, and Pixtral with every layer split across the three cards, with a 2,048 MiB K/V reserve
per card.

**One request through the front end** (`serve/solo_decode.sh` on `serve/sfnx-nano.json`, port 8080; Nano always thinks,
so the thinking budget splits new code and prose across two engine calls and the rates below are the engine's total over
both):

| Workload | tok/s | Per round / notes |
| --- | --- | --- |
| Code edit (`ref/edit1`), greedy (3 runs) | 597–618 | 14.8–15.0 ms a round, 579 drafts accepted of 649–658 |
| New code (`ref/code1`), greedy (6 runs) | 252–290 | 9.5–10.7 ms a round over both calls; the spread is how many drafts a run's reply accepts |
| Prose reasoning (`ref/prose2`), model's sampling (5 runs) | 194–214 | 8.8–9.8 ms a round over both calls |
| Six conversations decoding at once (`serve/peak_rate.py 6 1000 1000`) | 752.0 combined | 825.2 best 3 s, 837.7 best 1 s |
| One token a window, no drafts (`fnx_run rows`) | 160 | 6.24 ms median wall, 6.21 ms GPU |

**Paired comparison against main** (`bin/nano_pair`, single lane, 16,384 context, `serve/sfnx-nano.json`'s kernel
settings): five cold 4,096-token reads from `ref/nano_long6k.bin` (first read excluded) and five 512-token sampled
prose runs (`ref/nano_prose.bin`, temperature 1.0, min-p 0.005, seeds 1–5 after a 128-token warmup). Attention sums its
rows in another order than main's, so the logits are not byte for byte main's; both are inside the llama.cpp bar
([docs/verification.md](verification.md#mistral-5-nano)).

| Build | 4,096-token prefill (tok/s) | Sampled prose (tok/s) |
| --- | ---: | ---: |
| Main (`35835e8`) | 6,788 | 208.4 |
| This version | 6,856 | 225.4 |

**Prompts** (`fnx_run prompt_mtp` on `ref/nano_long6k.bin` cycled to length, six lanes, 2,048 MiB reserve per card,
no vision loaded; warm-up 8,192-token read discarded):

| Prompt length | Split K/V (default, 1,613,824 pos) | Replicated K/V (`FNX_NANO_KV_SPLIT=0`, 548,096 pos; 2026-12-22) |
| --- | ---: | ---: |
| 8,192 tokens | 6,690 tok/s (1.22 s) | 7,131 tok/s (1.15 s) |
| 32,768 | 6,282 tok/s (5.22 s) | 6,980 tok/s (4.70 s) |
| 65,536 | 6,030 tok/s (10.87 s) | 6,823 tok/s (9.61 s) |
| 114,688 | 5,596 tok/s (20.49 s) | 6,613 tok/s (17.34 s) |
| 131,072 | 5,473 tok/s (23.95 s) | 6,549 tok/s (20.01 s) |

Through the HTTP API (2026-12-22, `serve/sfnx-nano.json`, cold random-word prompts, 16 generated tokens, GPUs 83–87%,
167–174 W):
~8.6k-token prompts (8,559–8,574 new tokens, three runs) read at **5,983–6,069 tok/s** in the engine (first token in
1.47–1.50 s, 5,736–5,831 tok/s); ~37.4k-token prompts (37,343–37,396 new tokens, two runs) read at
**6,083–6,176 tok/s** in the engine (first token in 6.22–6.33 s, 5,914–6,007 tok/s). At the full 1,048,576-token limit
with split vision loaded, a cold HTTP request read 1,047,942 tokens in 619.2 s (1,692 tok/s) and generated 94 tokens in
0.87 s, retrieving the planted word from the start of the prompt (one retrieval check, not a sweep across context
length).

Nano fills the draft K/V and indexer keys directly during prefill instead of running full draft windows over the prompt
and discarding their predictions (on the portable kernels that cut 8k / 32k prefill by 30–31%, from 2,778 / 2,630 to
3,613 / 3,443 tok/s).

**Pictures and K/V pool** (`serve/image_test.py` over HTTP, six lanes, split K/V, 2,048 MiB reserve per card; the
engine sizes the K/V pool after loading the encoder, and the free count excludes lane setup pages):

| Pixtral encoder | Context limit | Total positions | Free at startup | First image (838 tok) | Follow-up | Different image |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| `bin/sfnx-vision-nano`, every layer on GPUs 0 / 1 / 2 (`serve/sfnx-nano.json`, 2026-12-26) | 1,048,576 | 1,113,088 | 1,096,448 | 0.9 s | 0.7 s | 0.8 s |
| llama.cpp's, GPUs 0 / 1 / 2, 9 / 9 / 12 layers | 1,048,576 | 1,113,088 | 1,096,448 | 2.0 s | 0.9 s | 1.7 s |
| llama.cpp's, GPU 2 alone | 524,288 | 624,128 | 607,488 | 2.2 s | 0.9 s | 1.6 s |
| llama.cpp's, CPU, 16 threads (Xeon Gold 6134) | 524,288 | 1,601,792 | 1,585,152 | 30.8 s | 0.9 s | 27.4 s |

Each image time is one complete HTTP request including generation; the GPU encoder warms up at startup while the CPU
encoder does not. The follow-up reuses the cached Sphinx image. [Checks](verification.md#nano-image-requests).

A 1080p page not seen before, sent alone, gets its first token in 439 ms (428–469, n=9), and in 1,614 ms (1,598–1,675)
with llama.cpp's encoder on the same engine and server (2026-12-26). The encoder's own times:
[vision/nano/](../vision/nano/README.md#measured).

Pictures also hold up a reply that is being written less. A greedy 1,500-token reply while eight new 1080p pictures
arrive one after another (two runs each, 2026-12-26):

| Encoder | The reply, alone | The reply, beside the pictures | A picture's first token |
| --- | ---: | ---: | ---: |
| `bin/sfnx-vision-nano` | 8.2–8.4 s | 12.4–12.5 s | 0.63 s |
| llama.cpp's, 9 / 9 / 12 layers | 8.1–8.4 s | 21.4 s | 2.5 s |

### Two cards

Measured 2026-12-27 on two of the same cards with `make FNX_MODEL=nano FNX_NCARD=2`, split K/V, six lanes. Served with
262,144 context, 8 GiB of experts in RAM and Pixtral split across both cards (the two-card settings in
[docs/config.md](config.md#mistral-5-nano); 375,808 K/V positions, 360,448 free at startup), the scripts and prompts as
above:

| Workload | tok/s | Per round / notes |
| --- | --- | --- |
| Code edit, greedy (3 runs) | 459–508 | 17.6–19.7 ms a round, 578–584 drafts accepted of 654–677 |
| New code, greedy (3 runs) | 216–237 | 11.9–13.2 ms a round over both calls |
| Prose reasoning, model's sampling (5 runs) | 158–176 | 10.2–12.1 ms a round over both calls |
| Six conversations decoding at once | 543.8 combined | 680.6 best 3 s, 720.7 best 1 s |

What keeping experts in RAM costs (`fnx_run rows` and `prompt_mtp`, no vision loaded, 768 MiB reserve):

| | Every expert in VRAM | 8 GiB of experts in RAM |
| --- | ---: | ---: |
| One token a window, no drafts | 6.88 ms | 7.74 ms |
| Prompt of 8,192 tokens | 5,227 tok/s | 4,606 tok/s |
| 32,768 | 5,117 | 4,713 |
| 65,536 | 4,950 | 4,673 |
| 114,688 | 4,624 | 4,420 |
| 131,072 | 4,564 | 4,356 |
| K/V positions, 262,144 context | does not fit with vision | 375,808 with vision |

A read of over 256 rows copies the experts in RAM to the cards first, so a short one pays for all of them: ~530 new
tokens take ~0.5 s with 8 GiB in RAM, where three cards with every expert in VRAM take 0.17 s.

### Cached follow-ups and the server's own time

**What a client waits for.** Time to the first token as a Mac on the box's Wi-Fi sees it, sending the request included:
the text of a desktop agent's conversations, replayed on `serve/sfnx-nano.json` without its system prompt and tools, one
request at a time, each adding under 100 tokens to a cached conversation. Sizes are the Rust runs'; the Python ones are
within 2%. The pictures are sent again with every request, as a client has to, and were encoded earlier. Both servers
were measured on 2026-12-26, the Rust one at `ca2d629`. Medians of five runs, four for the Python server's 119k and 312k
plain text; in no row do the two servers' runs overlap.

| Conversation | Python server | Rust server |
| --- | ---: | ---: |
| 42k tokens, text | 0.32 s | 0.20 s |
| 119k, text | 0.64 s | 0.29 s* |
| 312k, text | 1.33 s | 0.58 s* |
| 119k, text that quotes control tokens | 1.46 s | 0.29 s |
| 312k, text that quotes control tokens | 3.31 s | 0.58 s |
| 57k, 14 pictures | 3.25 s | 1.64 s |
| 328k, 14 pictures, text that quotes control tokens | 6.26 s | 2.04 s |

\* Not run on plain text: these are the Rust server's times for the text that quotes control tokens, the row the Python
server was slow on.

**On the box itself.** Measured 2026-12-26 with `serve/sfnx-nano.json`, one request at a time: a conversation of short
tool results is read once, then each turn adds a few tokens. The time to first token is the median of the turns after
that first read: nine for the Python server, which the Rust one replaced, and seven for the Rust one. `front/replay.py follow`
repeats it, with nine.

| Conversation | First token, Python server | First token, Rust server | Cold read, Rust server |
| ---: | ---: | ---: | ---: |
| 10,269 tokens | not measured | 89 ms | 1.7 s |
| 30,149 | 219 ms | 106 ms | 4.9 s |
| 74,416 | 378 ms | 126 ms | 12.7 s |
| 149,013 | not measured | 155 ms | 27.9 s |
| 297,529 | not measured | 218 ms | 64.1 s |
| 595,377 | not measured | 414 ms | 200.4 s |

The same turns on the scripted engine (`front/fake/engine.py`, no GPU), which leaves the servers' own work, the handoff of
the token ids and the script's own reading of them:

| Conversation | Python server | Rust server |
| ---: | ---: | ---: |
| 10,269 tokens | 61 ms | 14 ms |
| 30,149 | 122 ms | 32 ms |
| 74,416 | 283 ms | 69 ms |
| 149,013 | 537 ms | 114 ms |
| 297,529 | 1,035 ms | 222 ms |
| 595,377 | 2,051 ms | 523 ms |

Both servers go over the whole conversation on every request, so both grow with it.

**In real use**, a desktop agent's requests on this box, those with under 500 new tokens and no pictures. The server's part
ends when the request is handed to the engine:

| Server | Prompt | Requests | First token, median | The server's part, median |
| --- | ---: | ---: | ---: | ---: |
| Python | 42k–60k | 3 | 350 ms | 147 ms |
| Python | 60k–200k | 12 | 522 ms | 309 ms |
| Python | 200k–314k | 8 | 926 ms | 650 ms |
| Rust | 10k–20k | 36 | 355 ms | 13 ms |

The two samples are not like for like: the Rust one has shorter prompts and several requests at once, which wait for each
other in the engine, so its first tokens do not compare with the rows above it.

**A new picture** gains little: it costs 1.4 s in llama.cpp's encoder (1,007 tokens), ~2.2 s while the engine is busy, and
pictures are encoded one at a time. A request whose pictures are all encoded already still waits for its turn behind
those.

## One request, Q4, prod's config

`serve/sfnx.json`: int8 K/V and the arena, `ref/*.bin` through `front/`.

| Workload | tok/s | Per round |
| --- | --- | --- |
| Code edit (`ref/edit1`), greedy | 366.9–381.6 | 11.0 tokens, ~29.5 ms |
| New code (`ref/code1`), greedy | 200.4–229.1 | 3.8–4.6 tokens |
| Prose reasoning (`ref/prose2`), temperature 0.6 | 134.4–140.8 | 2.1 tokens, ~15 ms |
| Prose sampled, temperature 1.0, 1k-word prompt | 138.6–139.6 steady | GPUs 92–93% |
| A short pi session (`serve/pi_session.sh`: pi fixes a bug and writes tests, 7–10 requests, 3k–9k-token prompts, sampled) | 168.7–176.4 | 3.2–3.4 tokens, ~19 ms |

## Several conversations at once

Throughput here is **output tokens a second summed over all the lanes**, with the per-conversation figure in brackets.
Six requests of 1,000 random words, 1,000 tokens each, prose at temperature 1.0, steady part:

| | tok/s combined | each |
| --- | --- | --- |
| Batched drafts (prod) | 280.3–290.9, GPUs 90% | ~47 |
| `FNX_BATCH_DRAFTS=0`, one row a lane | 303.0–303.9 | ~51 |

Six lanes of temperature-1.0 prose is the one load where batched drafts lose: their drafts stand ~70% of the time at
one a lane, and the plan's cost model runs ~8% low on wide windows. Elsewhere it wins — 7–9% more output than one row a
lane on the review-panel replay (296 against 318 s), and 4–43% ahead of any fixed count of drafts a lane on mixed
traffic. See [docs/design.md](design.md).

The same six lanes when each conversation carries ~160k tokens of context — 960k positions of K/V, read in one at a
time and then decoded together (`serve/arena_long_check.sh`, 400 tokens a conversation): **237.6 tok/s combined, ~40
a conversation**. Lower than the short-context number because attention runs over 960k positions instead of 6k, and
holding them displaces experts: the pool lends 4.5 GiB of card 2's expert memory, and lent experts cost a batch 3.9–5.1%
([docs/memory.md](memory.md)).

## Prompts and first tokens

| Workload | sFNX | With 1,024-row prompt chunks |
| --- | --- | --- |
| 30k random words, cold read (`serve/prompt_read.py`, 31,965 tokens) | 3,667 tok/s | 2,047 |
| 114k-token prompt of source code, cold read (`serve/long_prompt.py`) | 3,373 tok/s (33.8 s), GPUs 93–97% | 1,855 |
| After that 114k prompt, decode | 135.4 tok/s (150.1 on the reference's own tokens) | |
| Warm turn: +2k tokens on a 30k conversation, first token (`serve/warm_ttft.py`) | 0.95 s median | |

The prompt-path work behind those two reads: the attention exchange in pieces with its merge deferred, the expert
kernel on raw `mma.m8n8k4`, the recurrent core in chunks, attention tiles of 32 positions, QSA in groups, and K/V by
thirds. In the lab, a 30k read went 3,176 → 3,720 tok/s.

## Whole sessions, replayed

| Workload | sFNX |
| --- | --- |
| A code-review panel's first round (5 reviewers, 83 calls, prompts up to ~48k tokens, the recorded replies' lengths, two runs) | 264–271 s; 154.5–168.5 tok/s over the run; first token median 1.0 s; GPUs 90% |
| A pi reviewer session (code-style reviewer's first round, 14 calls; its first call an 11k real prompt) | 96 s; 125.6 tok/s over the run |

## Against this box's previous engine

sFNX as prod runs it, against Strata as this box's service ran it before the switch: the same model file,
`--batch 6 --batch-groups 3`, MTP drafts, 94% of the experts in VRAM. **These are our measurements of one Strata
config on our hardware at one point in time** — not a statement about that engine today, and not a comparison anyone
else should reproduce on different parts.

| Workload | sFNX | Previous engine |
| --- | --- | --- |
| Code-review panel's first round, replayed | **264–271 s**, 154.5–168.5 tok/s | 484 s, 76.5 tok/s |
| A pi reviewer session, replayed | **96 s**, 125.6 tok/s | 228 s |
| Six requests decoding at once (combined) | **280.3–290.9** with batched drafts; 303.0–303.9 without | 198.7 tok/s |
| One request, prose sampled at temperature 1.0 | **138.6–139.6** steady | 68.1 tok/s |
| Warm turn, first token | **0.95 s** median | 2.07 s |
| 30k random words, cold read | **3,667 tok/s** | 2,454 tok/s |
| 114k prompt of source code, cold read | **3,373 tok/s** (33.8 s), GPUs 93–97% | 2,971 tok/s (38.4 s), GPUs ~73% |
| After that 114k prompt, decode | **135.4 tok/s** | 72.9 tok/s |
| Code-edit and new-code decode, prose reasoning, a short pi session | as the tables above | not measured |

## Q8_0

`serve/sfnx-q8.json` at 52 GiB of experts in RAM and lookup drafts capped at 7, against the same engine on the same
files with its prod settings. Settings and the arena side of Q8: [docs/memory.md](memory.md).

| Workload | sFNX Q8_0 | Previous engine |
| --- | --- | --- |
| One request (1k-word prompt, 1,000 tokens) | 88.9 tok/s — taken before the prompt passes below, so a floor | 53.1 tok/s |
| Five at once, same (steady / over the run / first token median) | 180.3 / 123.8 tok/s / 7.7 s | 143.2 / 79.4 tok/s / 20.1 s |
| New code (`ref/code1.bin`) through the API, temperature 0, three runs | 116.4 / 122.3 / 118.7 tok/s | 59.7 / 67.5 / 69.3 tok/s |
| A code edit (`ref/edit1.bin`), same | 139.9 / 146.2 / 144.4 tok/s | 63.6 / 76.9 / 79.5 tok/s |

Both start in ~310 s. Lab decode at 58 GiB with lookup drafts up to 15: code edit 137.8 tok/s (130.4 with lookup capped
at 7), new code 111.5.

## Two cards and one card

The same engine built for fewer cards (`make FNX_NCARD=2`; [docs/config.md](config.md)), on GPUs 0 and 1, against
Strata on the same cards (upstream `011c9e60` plus four commits of ours, the build this box ran as its service):
prod's Strata flags without `--batch`, `--batch-groups` or vision, so its one request gets every slot; adding
`--vram-reserve-later-mib` and `--spec 6` changed nothing. One request through each front end
(`serve/solo_decode.sh`, `serve/prompt_read.py`, `serve/long_prompt.py`), 2026-10-26. **One Strata config on our
hardware at one point in time**, as above.

Two cards hold 15,806 of the 24,576 experts (64%; the engine moves the rest to RAM by itself at start), which serve
97% of decode's picks on the routing profile. The sums between cards are fp16 pairs by default, as on three; with them the
code and edit prompts are slightly over the exactness bar (code KL 7.5e-4 against 6.1e-4, edit 7.1e-6 against 5.2e-6; the same top-1 as fp32; [docs/verification.md](verification.md)). fp32 sums
(`FNX_RING_F32=1`) are within it, at the cost shown.

| One request | sFNX, 2 cards, fp16 sums | sFNX, 2 cards, fp32 sums | Strata, 2 cards |
| --- | --- | --- | --- |
| Code edit, greedy | **209.3–211.2 tok/s** | 152.7–154.4 | 130.6–134.7 |
| New code, greedy | **136.5–162.9** | 107.0–112.2 | 93.8–98.7 |
| Prose reasoning, prod's sampling | **108.9–119.1** | 90.0–93.8 | 64.5–68.2 |
| 3k random words, cold read | **1,512–1,565 tok/s** | 1,543–1,564 | 934–952 |
| 32k random words, cold read | **2,827–2,837** | 2,814–2,885 | 2,071–2,120 |
| 114k prompt of source code, cold read | **42.1 s** | 42.7 s | 53.7 s |
| After it, decode | **105.4 tok/s** | 78.0 | 69.6 |
| Six at once, 1k-word prompts (over the run / best 3 s) | 157.7 / 249.3 tok/s | 125.8 / 170.9 | |
| GPUs | 48% / 48% | 53% / 53% | 27% / 32% |

Exactness on two cards with fp32 sums, against llama.cpp CUDA (`lab.sh exact`): KL mean 5.73e-4 code, 3.14e-6 edit, 4.01e-3 on the
62k prompt, 7.89e-3 on the picture, every prompt within the bar; windows of 1–16 rows and batched lanes give the same
tokens as 5-row windows and lanes alone. fp32 sums cost a quarter to a third of one request's decode where the bytes
they add should cost microseconds a sum: not traced yet.

With the fp16 default (`lab.sh exact base`, 2026-10-27):

| Prompt | Top-1 | KL mean, fp16 | fp32 | Bar (1.25x llama.cpp's CPU against CUDA; 62k: 1.0x) |
| --- | --- | --- | --- | --- |
| Code | 297/300 | 7.48e-4, over | 5.73e-4 | 6.06e-4 |
| Edit | 300/300 | 7.14e-6, over | 3.14e-6 | 5.15e-6 |
| 62k prompt | 195/200 | 3.73e-3 | 4.01e-3 | within |
| Picture | 197/200 | 4.38e-3 | 7.89e-3 | within |

Top-1 is the same as fp32's on every prompt, and on the 62k prompt and the picture fp16 is the closer of the two.
Windows of 1–16 rows and batched lanes (with drafts, and sampled) give the same tokens as 5-row windows and lanes
alone.

**One card: use Strata.** Built and run once (6,415 experts in VRAM, 26%: 73% of decode's picks), sFNX reads every
expert it lacks over the card's one PCIe link and loses to Strata, which computes part of the misses on the CPU next
to the RAM:

| One request, one card | sFNX | Strata |
| --- | --- | --- |
| Code edit / new code / prose | 37.9–38.7 / 33.6–34.4 / 36.9–39.4 tok/s | 109.7–110.8 / 80.8–81.1 / 60.7–64.2 |
| 3k / 32k random words, cold read | 210–215 / 246–247 tok/s | 597–603 / 1,285–1,308 |
| 114k prompt, cold read; decode after | 446 s; 28.8 tok/s | 98.9 s; 58.0 |

The one-card build is not in this repo; `FNX_NCARD` takes 2 or 3.

## Qwen3.8-27B

The family's dense model at Q8_0 (`make FNX_MODEL=27b`, [docs/config.md](config.md#model)), on the same box,
2026-10-29.

**One request** (`bin/fnx_run decode`, the lab's runs: edit1 and code1 greedy, prose2 at prod's sampling, seeds 1-5;
the 27B loads plain, so `fnx_run` stands in for `tools/lab.sh decode`). GPUs 97% busy, 160 W a card.

| Workload | tok/s | Per round |
| --- | --- | --- |
| Code edit (`ref/edit1`), greedy | 317.9 | 11.2 tokens, 35.1 ms |
| New code (`ref/code1`), greedy | 156.9 | 3.5 tokens, 22.4 ms |
| Prose reasoning (`ref/prose2`), temperature 0.6 | 114.0 | 2.2 tokens, 19.3 ms |

**Several conversations at once** (`bin/batch_test`: `ref/long2`, `ref/code1`, `ref/long2` dealt round the lanes, 64
tokens each, greedy). Tokens a second, summed over the lanes:

| Lanes | One row a lane | With lookup and draft-layer drafts |
| --- | --- | --- |
| 1 | 53.8 | 107.7 |
| 2 | 104.0 | 170.4 |
| 3 | 147.4 | 180.1 |
| 6 | 204.8 | 223.9 |

**Windows by row count** (`S27_BENCH=1 bin/s27_run`, GPU time, median of 15):

| Rows | 1 | 2 | 3 | 4 | 5 | 6 | 8 | 12 | 16 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| ms | 16.1 | 16.9 | 17.9 | 18.9 | 21.1 | 21.9 | 24.8 | 32.1 | 42.8 |

One row reads 9.2 GB a card: ~570 GB/s of the cards' 880.

**Prompts** (`bin/s27_run`: the prompt but its last token through the prompt path). Prompts used: the first 8,192 and
32,768 tokens of `ref/long64`, then `ref/long64` and `ref/long114` whole. GPUs 98% busy, 182 W a card.

| Prompt | Read in | tok/s |
| --- | --- | --- |
| 8,192 tokens | 3.36 s | 2,435 |
| 32,768 | 14.47 s | 2,264 |
| 62,794 | 31.95 s | 1,965 |
| 114,000 | 71.16 s | 1,602 |

**Where a prompt chunk's time goes.** A 4,096-row chunk at the start of `ref/long64`, by part (`FNX_PF_SKIP` with
`FNX_PF_SKIP_CONFIRM=1`, with each sum run after its half rather than beside the other chunk):

| Part | Time a chunk |
| --- | --- |
| The dense products and the recurrent core | 1.23 s |
| The sums | 0.65 s |
| Attention | grows with the position: ~0 at the start, 0.64 s at 28k, 1.3 s at 57k |

With two chunks a pass, each half's sum crosses the links while the other chunk computes: 8,192 rows in 3.2 s at the
start, against 3.9 s run one after another. f16 scores (the default) read 4–7% faster than f32 (32k: 2,187 against
2,096 tok/s).

**On two cards** (`make FNX_MODEL=27b FNX_NCARD=2`, GPUs 1 and 2, the socket they share; 12 query heads and 2 KV heads
a card, 13.6 GB of weights a card a row), the same runs, 2026-10-29. GPUs 99% busy, 172 W a card.

| | Two cards | Three |
| --- | --- | --- |
| Code edit, greedy | 255.2 | 317.9 |
| New code, greedy | 133.4 | 156.9 |
| Prose reasoning, temperature 0.6 | 88.3 | 114.0 |
| One lane, one row a window | 41.8 | 53.8 |
| Six lanes, one row each | 176.5 | 204.8 |
| Six lanes with drafts | 183.8 | 223.9 |
| Prompt: 8,192 / 32,768 / 62,794 tokens (`bin/fnx_run read`) | 2,098 / 1,796 / 1,511 | 2,435 / 2,264 / 1,965 |

`bin/s27_probe` (the weight reading alone): a 1-row window 17.6 ms on two cards, 12.0 on three. Four cards build
(`FNX_NCARD=4`: 6 query heads and one KV head a card) and have never run: this box has three.

**The other engines, the same model.** llama.cpp (a37cc46, its layer split over the three cards) decodes ~24 tok/s, one
request.

1Cat-vLLM 1.5.1 run here on GPUs 1 and 2 with P2P (`quality-test/contenders/run-27b-1cat.sh` on the box, its model
taken from `MODEL`), given the same token ids (`/v1/completions`; decode timed from the first token to the last,
prose2 seeds 1-5 at prod's sampling with top-k 20), 2026-10-29: Qwen's own FP8 checkpoint (`Qwen/Qwen3.8-27B-FP8`,
29 GB, the bytes of Q8_0's 29 GB), with its DFlash2 draft of 7 tokens and without, and the QUASAR NVFP4 checkpoint
(20 GB) with DFlash2. GPUs 98–100% busy, 161–165 W a card.

| | sFNX, two cards (Q8_0) | 1Cat FP8, DFlash2 | 1Cat FP8, no drafts | 1Cat NVFP4, DFlash2 | sFNX, three |
| --- | --- | --- | --- | --- | --- |
| Code edit, greedy (every run stops at token 636) | 255.2 | 223.9 | 38.9 | 252.3 | 317.9 |
| New code, greedy | 133.4 | 150.4 | 38.9 | 184.1 | 156.9 |
| Prose reasoning, temperature 0.6 | 88.3 | 68.8 | 38.0 | 77.5 | 114.0 |
| One token a window, no drafts | 41.8 | | 38.9 | | 53.8 |
| One lane of `ref/long2`, greedy, with drafts | 85.5 | | | 77.9 | 107.7 |
| Prompt: 8,192 / 32,768 / 62,794 tokens | 2,098 / 1,796 / 1,511 | 1,728 / 1,603 / 1,421 | 1,792 / 1,679 / 1,470 | 1,756 / 1,618 / 1,427 | 2,435 / 2,264 / 1,965 |

At the same bytes (FP8 against Q8_0) the engines alone are within 7% (41.8 against 38.9 tok/s); the drafts make the
rest. sFNX's lookup drafts take the code edit, its draft layer the prose; DFlash2 takes new code. NVFP4's fewer bytes
lift 1Cat on every decode row. Its DFlash2 accepted 2.6–3.4 tokens a step over these runs together (its log does not
split them by prompt). Several lanes at once were not measured alike: 1Cat reads the lanes' prompts in turn, so
batch_test's 64-token lanes barely overlap. Its own published numbers, which this box does not reproduce: FP8 on two
cards 69–73 tok/s without drafts; 222–225 at six lanes with NVFP4 and DFlash2. 1Cat cannot split the 27B's 4 KV heads
over three cards.

## Qwen4-35B-A3B

UD-Q4_K_XL (`make FNX_MODEL=35b`, [docs/config.md](config.md#model)), every expert in VRAM, int8 K/V, on the same
box, 2026-12-04. The lab holds it, so these are `tools/lab.sh` runs as for Flash-Next (started with
`-E FNX_ARENA=0 -E FNX_EXPERT_RAM_GIB=off`).

**One request** (`tools/lab.sh decode`: edit1 and code1 greedy, prose2 at prod's sampling; `--spec 6 --lookup 15`).
The range is the spread across runs that day. Flash-Next on main (9808733), measured the same day the same way, beside it:

| Workload | 35B, three cards | 35B, two cards | Flash-Next, three cards |
| --- | --- | --- | --- |
| Code edit (`ref/edit1`), greedy | 540–557 | 540 | 378.8 |
| New code (`ref/code1`), greedy | 240–264 | 252 | 203.8 |
| Prose reasoning (`ref/prose2`), prod's sampling | 195–200 | 193 | 139.1 |

**Draft depth** (code1, lookup off, `FNX_DRAFT_ADAPT=0` so every round drafts K):

| K | tok/s | Tokens a round | ms a round |
| --- | --- | --- | --- |
| 1 | 234.0 | 1.86 | 7.95 |
| 2 | 246.7 | 2.30 | 9.31 |
| 3 | 224.0 | 2.40 | 10.71 |
| 4 | 201.6 | 2.43 | 12.04 |
| 5 | 180.0 | 2.43 | 13.48 |

The adaptive depth (up to 6, the config's) gives 239.8 on the same run. A round costs ~6.6 ms plus ~1.4 ms a drafted token;
the draft layer's acceptance falls fast with depth (86%, 50%, 27% and 8% at depths 1-4 on code1). llama.cpp's own draft
of this model decays the same way: at depth 4 its mean accepted run is 2.59 tokens against sFNX's 2.43; at depth 1 it
accepts 93.4% against sFNX's 86.3%. A head over the whole vocabulary instead of the 40,525-token draft vocabulary
accepted 89.4% at depth 1 and decoded slower.

**Where a code1 verify round goes** (card 2, ~8.7 ms of kernels): the sums between the cards 1.33 ms (80 a round),
the hyper-connection mixes 1.6 ms (77 launches of ~20 µs), the router 0.66 ms, the dense products 0.95 ms, the
experts ~1.3 ms, the output head 0.29 ms. Small kernels' latency, not bandwidth, sets the round.

**Several conversations at once** (`tools/lab.sh batch`, six lanes): 464 tok/s combined with one row a lane, 408 with
lookup and draft-layer drafts.

**Through the front end** (`serve/sfnx.json` as shipped, one request): new code, greedy, thinking off, 1,024
tokens: 244–255 tok/s, the request's whole time. Cold 21k-token prompts (`serve/prompt_read.py 3 20000`): first
token after 3.7–3.9 s, 5,538–5,722 tok/s.

**Q8_0** (the same runs on Unsloth's Q8_0 GGUF, three cards, every expert in VRAM: 13 GB of weights a card, ~13–15 GB
of VRAM left at 262k context with the arena). GPUs 90–94% busy.

| Workload | Q8_0 | UD-Q4_K_XL |
| --- | --- | --- |
| Code edit (`ref/edit1`), greedy | 493.7 tok/s, 10.3 tokens and 20.8 ms a round | 540–557 |
| New code (`ref/code1`), greedy | 242.1, 2.5 tokens and 10.5 ms a round | 240–264 |
| Prose reasoning (`ref/prose2`), prod's sampling | 187.4, 1.8 tokens and 9.4 ms a round | 195–200 |
| Six lanes with drafts (`tools/lab.sh batch`) | 387.1 combined | 408 |
| Prompt: 8,192 / 32,768 / 62,794 tokens | 5,994 / 5,941 / 5,695 | 6,400 / 6,336 / 6,064 |
| Through the front end: new code, greedy, 1,024 tokens | 236–240 | 244–255 |

On prod since 2026-12-04 (release e7cf2b8, `serve/sfnx.json`, `serve/solo_decode.sh`, three runs each, prose five):
code edit 491–497 tok/s, new code 239–242, prose at prod's sampling 184–191, the first token after 0.25–0.40 s.

**UD-Q6_K_XL** (the same runs, three cards, every expert in VRAM; its experts Q6_K throughout, the rest Q8_0; 16–18 GB
of VRAM left a card at 262k context with the arena). GPUs 88–93% busy.

| Workload | UD-Q6_K_XL |
| --- | --- |
| Code edit (`ref/edit1`), greedy | 534.5 tok/s, 10.3 tokens and 19.2 ms a round |
| New code (`ref/code1`), greedy | 249.8, 2.6 tokens and 10.3 ms a round |
| Prose reasoning (`ref/prose2`), prod's sampling | 190.6, 1.8 tokens and 9.5 ms a round |
| Six lanes with drafts (`tools/lab.sh batch`) | 403.4 combined |
| Prompt: 8,192 / 32,768 / 62,794 tokens | 6,074 / 5,922 / 5,684 |
| The same prompts with `FNX_PF_MOE_Q8=1` (8,192 / 32,768) | 2,351 / 2,326 |
| Through the front end: new code, greedy, 1,024 tokens | 245 |

**llama.cpp** (a274a3948, `llama-bench -ngl 99`, its default layer split over the three cards, no drafts): 75.9 tok/s
decode (tg128), 2,021 tok/s at pp512.

**Prompts** (`tools/lab.sh read`: the first 8,192 and 32,768 tokens of `ref/long64`, then `ref/long64` whole):

| Prompt | Three cards | Two cards |
| --- | --- | --- |
| 8,192 tokens | 6,400 tok/s | 5,483 |
| 32,768 | 6,336 | 5,396 |
| 62,794 | 6,064 | 5,185 |

On two cards (`FNX_NCARD=2`) decode is the three cards' within noise: the round is latency-bound and
two cards still hold the whole model. `FNX_RING_F32=1`, which the two-card build needs to hold the edit's exactness
bar ([docs/verification.md](verification.md#the-35b)), takes code1 to 189 tok/s.

## The reference implementation on the same cards

Upstream llama.cpp (a37cc46, same model, all layers on the three cards, `llama-bench`): 46.9 tok/s decode and 439 tok/s
at pp512 with a layer split; 35.1 and 162 with its tensor split.

## Numbers this repo no longer publishes

Earlier revisions compared the box against other engines and other owners' rigs — figures taken from posts, issue
threads and model cards, on prompts and hardware we cannot see. They are gone: they move under us, we cannot re-run
them, and a table that ranks someone else's engine on our prompts is not ours to publish. `git log -p README.md` has
them with their links, if a future comparison needs them again.
