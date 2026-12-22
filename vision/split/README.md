# Three-card Pixtral encoder

Nano's 30 vision layers run in order. Card 0 holds layers 0–8, card 1 holds
9–17 and card 2 holds 18–29 plus the projector. The text engine leaves about
380 MiB more room on the last card. ggml's scheduler transfers activations
between cards. The aim is to free space for K/V on the most constrained card.

## Build and check

Follow the [Nano setup](../../docs/config.md#nano-profiles) with an unmodified
llama.cpp checkout at `3ea58b12`. From the sFNX root on Linux, run the check
on three idle V100s before starting the server.

```sh
PATH=/usr/local/cuda/bin:$PATH make -j32 FNX_MODEL=nano bin/sfnx bin/sfnx-vision
vision/split/check.sh
serve/run.sh serve/sfnx-nano-mixed.json
```

The check verifies weight allocations on all three cards and compares the
single-card and split embeddings byte for byte, including their shape headers.
It encodes the Sphinx and cat twice each. To include an independent comparison,
pass the path of an sFNX vision executable built against upstream mtmd as the
only argument to the script.

The mixed profile sets `SFNX_VISION_SPLIT=1` and exposes all three GPUs.
Check the server log for three `vision card` weight counts. The health
endpoint also reports image support when the CPU fallback is active.
Run the [HTTP checks](../../docs/verification.md#nano-image-requests) to
verify the running server.

## Earlier prototype measurements

Three Tesla V100 32 GB cards, PCIe Gen3 without NVLink, Nano UD-Q4_K_XL
with Q8_0 draft block, split K/V and 524,288 tokens per request. Free
positions are shared across six lanes after startup. The image times
exclude text generation.

| Vision placement | Reserve per card | Free K/V positions | Image encode |
| --- | ---: | ---: | ---: |
| All on GPU 2 | 2,048 MiB | 615,680 | 1.037–1.041 s |
| 10 / 10 / 10 | 2,048 MiB | 1,081,088 | 1.050–1.067 s |
| 9 / 9 / 12 | 2,048 MiB | 1,109,504 | 1.043–1.067 s |

Both splits matched the reference embeddings byte for byte and passed
the six served image and text checks. The 9 / 9 / 12 split also left
1,249,280 positions free with `FNX_KV_RESERVE_MIB=1536`. That is a
separate change to the safety margin. These tests do not establish a safe
minimum reserve at full context.

In a second paired check with the script above, four encodes averaged
1.039 s on one GPU and 1.060 s split. With the smaller reserve, all six
simultaneous requests (8,739–8,807 input tokens, 768 generated each)
returned nonempty answers. The image checks passed before and after.
An earlier streaming benchmark failed to collect one response, so those
runs provide no reliable estimate of aggregate text throughput.
