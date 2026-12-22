# Three-card Pixtral experiment

Nano's 30 vision layers run in order. Card 0 holds layers 0–8, card 1 holds
9–17 and card 2 holds 18–29 plus the projector. The text engine leaves about
380 MiB more room on the last card. ggml's scheduler transfers activations
between cards. The aim is to free space for K/V on the most constrained card.

## Reproduce

Use a working [Nano checkout](../../docs/config.md#model) with llama.cpp
`3ea58b12` at `llama.cpp-nano/`. Build the regular engine and vision encoder
first. Apply the patch to a separate llama.cpp tree to preserve the reference
encoder. From the sFNX root on Linux:

```sh
export PATH=/usr/local/cuda/bin:$PATH
make -j32 FNX_MODEL=nano bin/sfnx bin/sfnx-vision
split="$PWD/build/llama-nano-split"
git -C llama.cpp-nano worktree add --detach "$split" 3ea58b123c87a5a9f414fd9cd7476092655e6b8f
git -C "$split" apply < vision/split/mtmd.patch
cmake -S "$split" -B "$split/build" -G Ninja -DGGML_CUDA=ON \
  -DCMAKE_CUDA_ARCHITECTURES=70 -DCMAKE_BUILD_TYPE=Release \
  -DCMAKE_C_COMPILER=gcc-14 -DCMAKE_CXX_COMPILER=g++-14 \
  -DCMAKE_CUDA_HOST_COMPILER=g++-14 -DCMAKE_CUDA_COMPILER=/usr/local/cuda/bin/nvcc
cmake --build "$split/build" --target mtmd llama -j32
vision/split/check.sh "$split/build/bin"
```

Run the check on idle GPUs. It requires weight allocations on all three cards
and compares complete embedding files to the single-GPU encoder on two passes
over the Sphinx and cat images. The encoder reports milliseconds.

## Serve with images and overlapping prefill and decode

Use a local copy of `serve/sfnx-nano-mixed.json`. Append `--vision` to
`args` and copy the `vision` object from `serve/sfnx-nano.json`. Remove
`vision.cuda_device` so the encoder sees all three cards. Remove
`vision.cpu_exe` to disable CPU fallback during testing. Add
`"SFNX_VISION_SPLIT": "1"` to `env` and put the absolute path of
`$split/build/bin` first in `lib_dirs`. Start with `serve/run.sh` and
the path to your copy.

Check the server log for three `vision card` weight counts. An unpatched
library ignores the experiment setting. Check `/health` for image support
and run `.venv/bin/python serve/image_test.py http://127.0.0.1:8080/v1`.

## Measurements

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
