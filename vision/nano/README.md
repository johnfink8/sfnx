# Nano's encoder, every layer split across the cards

`bin/sfnx-vision-nano` is Pixtral for Nano's `mmproj-F16.gguf`, written for sFNX: each of the 30 layers runs on all
cards at once, as the text engine's layers do. `serve/sfnx-nano.json` runs it as `vision.exe`. llama.cpp's encoder
([vision/split/](../split/README.md)) stays as `vision.cpu_exe`, which reads pictures when this one does not start.

In a layer each card keeps its own 1/n of the picture's rows, 1/n of the attention heads and 1/n of the FFN's units:

- the rows are normed and sent to every card; each attends with its own heads over all rows (16 heads over three cards
  are 5 each, and one that every card computes for its own rows only) and returns a row's output to the row's card;
- the rows go round again, and each card's FFN units give a partial sum of every row, sent back to the row's card.

Products are f16 on the tensor cores with f32 sums. FFN sums travel at 1/16, as the last layer's reach 2e5 and f16
ends at 65,504; a value that still leaves the range is an error for that picture. Two copies into one card at a time run
at half speed, so every card sends its k-th copy before any sends its next. Pictures are resized on the cards, bit for bit as
llama.cpp's mtmd does it.

## Measured

2026-12-26, three Tesla V100-PCIE-32GB on PCIe Gen3, encoder alone, median of 4 rounds, picture file to embeddings file:

| Picture | Tokens | llama.cpp's, 9 / 9 / 12 layers | Three cards | Two cards | One card |
| --- | ---: | ---: | ---: | ---: | ---: |
| Page of text, 1920 x 1080 | 988 | 1,366 ms | 180 ms | 206 ms | 350 ms |
| Noise, 1024 x 1024 | 1,055 | 1,424 ms | 199 ms | 222 ms | 369 ms |
| `ref/img/sphinx.png` | 811 | 1,040 ms | 146 ms | 167 ms | 265 ms |
| Newspaper photo | 431 | 540 ms | 83 ms | 88 ms | 134 ms |

It takes 1,792 MiB on each of three cards, 2,254 on each of two, 3,926 on one. Against llama.cpp's encoder on the CPU,
the relative L2 distance over six pictures is 4.1e-3 to 3.6e-2; llama.cpp's own CUDA encoder is at 2.4e-2 to 6.4e-1,
and further away on each of the six.

Only `sm_70` has run. The cards must be CUDA peers and their count must divide 6,144 (1, 2, 3, 4, 6 or 8; above three
never run). `--min-tokens` is refused, and so is an mmproj with a `clip.*` key or a tensor this encoder does not read.

## Build and check

`make FNX_MODEL=nano` builds it; the picture decoder is `llama.cpp-nano/vendor/wuffs`. On idle cards:

```sh
make FNX_MODEL=nano bin/sfnx-vision-nano bin/sfnx-vision bin/nano_vision_check
m=models/NemoChonk-Nano-95B-A7B
bin/nano_vision_check $m/mmproj-F16.gguf      # sizes and every resized pixel against mtmd's
.venv/bin/python vision/nano/compare.py 1024 $m/mmproj-F16.gguf \
    $m/UD-Q4_K_XL/NemoChonk-Nano-95B-A7B-Preview-UD-Q4_K_XL-00001-of-00002.gguf ref/img/sphinx.png ref/img/cat.png \
    -- bin/sfnx-vision-nano --gpu -- bin/sfnx-vision      # the embeddings against the CPU encoder's, ~30 s a picture
```

`SFNX_VISION_TRACE=1` in the config's `env` logs each picture's stages and each card's memory.
