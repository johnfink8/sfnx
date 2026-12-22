#!/usr/bin/env bash
# Compare every output byte, including the shape header. Run on three idle V100s.
set -euo pipefail
cd "$(dirname "$0")/../.."
# With an optional upstream executable, compare that against both modes too.
reference=${1:-}
modes=(single split)
if [[ -n $reference ]]; then modes+=(upstream); fi
apps=$(nvidia-smi --query-compute-apps=pid --format=csv,noheader)
if [[ -n $apps ]]; then echo "GPUs in use" >&2; exit 1; fi
export CUDA_DEVICE_ORDER=PCI_BUS_ID
out=$(mktemp -d)
echo "Encoder outputs in $out"
model=models/NemoChonk-Nano-95B-A7B
args=(--gpu --max-tokens 1024 --mmproj "$model/mmproj-F16.gguf"
      --model "$model/UD-Q4_K_XL/NemoChonk-Nano-95B-A7B-Preview-UD-Q4_K_XL-00001-of-00002.gguf")
nvidia-smi --query-gpu=timestamp,index,utilization.gpu,power.draw,memory.used --format=csv -lms 300 >"$out/power.csv" &
monitor=$!
trap 'kill "$monitor"' EXIT
for mode in "${modes[@]}"; do
    (
        exe=bin/sfnx-vision
        unset SFNX_VISION_SPLIT
        export CUDA_VISIBLE_DEVICES=2
        if [[ $mode == split ]]; then
            export SFNX_VISION_SPLIT=1 CUDA_VISIBLE_DEVICES=0,1,2
        elif [[ $mode == upstream ]]; then
            exe=$reference
        fi
        for round in 1 2; do
            for img in sphinx cat; do
                echo "ENC ref/img/$img.png $out/$mode-$round-$img.sve"
            done
        done >"$out/$mode.in"
        echo QUIT >>"$out/$mode.in"
        "$exe" "${args[@]}" <"$out/$mode.in" 2>"$out/$mode.err" | tee "$out/$mode.log"
        test "$(grep -c '^OK ' "$out/$mode.log")" = 4
    )
done
for card in 0 1 2; do grep "^vision card $card weights " "$out/split.err"; done
for round in 1 2; do
    for img in sphinx cat; do
        cmp "$out/single-$round-$img.sve" "$out/split-$round-$img.sve"
        if [[ -n $reference ]]; then cmp "$out/upstream-$round-$img.sve" "$out/split-$round-$img.sve"; fi
    done
done
echo "All four embedding files matched"
