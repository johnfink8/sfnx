# llama.cpp's Pixtral encoder on three cards

`serve/sfnx-nano.json` runs [Nano's own encoder](../nano/README.md), which is 6 to 8 times faster, and keeps this one as
the CPU fallback. To run it on the cards, set `vision.exe` to `bin/sfnx-vision` and `SFNX_VISION_SPLIT=1` in `env`.

Nano's 30 Pixtral vision layers run in order: GPU 0 holds layers 0–8, GPU 1 holds 9–17, and GPU 2 holds 18–29 plus the
projector (the text engine leaves ~380 MiB more room on GPU 2). ggml's scheduler copies activations across the two
boundaries. Splitting the encoder frees K/V pool space on the tightest card: on three V100s at 1,048,576 context with
split K/V and a 2,048 MiB reserve per card, it leaves 1,096,448 K/V positions free at startup
(against 607,488 with the encoder on GPU 2 alone).

## Build and check

With an unmodified llama.cpp checkout at `3ea58b12` linked as `llama.cpp-nano/`
([docs/config.md](../../docs/config.md#mistral-5-nano)), `make FNX_MODEL=nano bin/sfnx-vision` runs
`vision/split/stage_mtmd.py` to copy `llama.cpp-nano/tools/mtmd` into `build/nano-vision/mtmd`, applies
`vision/split/mtmd.patch` to that copy (leaving `llama.cpp-nano/` untouched), and builds `bin/sfnx-vision` against
`llama.cpp-nano`'s `libllama` and `libggml` libraries.

Run on three idle V100s:

```sh
PATH=/usr/local/cuda/bin:$PATH make -j32 FNX_MODEL=nano bin/sfnx bin/sfnx-vision
vision/split/check.sh
```

`vision/split/check.sh` verifies weight allocations on all three cards and compares the single-card and split
embeddings byte for byte (including shape headers) across two passes over `ref/img/sphinx.png` and `ref/img/cat.png`
(averaging 1.060 s split against 1.039 s on GPU 2 alone). Pass an upstream-mtmd `sfnx-vision` binary as the first
argument to compare against it too.

Leave `vision.cuda_device` unset so the encoder sees all three GPUs. The server log then prints three `vision card` weight lines at startup. Timings and HTTP checks:
[docs/benchmarks.md](../../docs/benchmarks.md#mistral-5-nano),
[docs/verification.md](../../docs/verification.md#nano-image-requests).
