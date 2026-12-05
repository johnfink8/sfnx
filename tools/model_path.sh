# Sourced by the scripts that load or tokenize with the build's model by default (tools/lab.sh, tools/labenv.sh,
# serve/solo_decode.sh). default_model CHECKOUT prints that checkout's default GGUF, from the model make built it for
# (build/model) under its models link; with no build, or a model the lab does not hold, it says why and fails.
default_model() {
    local m
    m=$(cat "$1/build/model" 2> /dev/null) || { echo "no $1/build/model: build first (make)" >&2; return 1; }
    case "$m" in
    35b) echo "$1/models/Q8_0/Qwen4-35B-A3B-Q8_0-00001-of-00002.gguf" ;;
    fnx) echo "$1/models/UD-Q4_K_XL/Qwen3.8-Flash-Next-UD-Q4_K_XL-00001-of-00004.gguf" ;;
    *) echo "$1/build/model is '$m': no default GGUF for it (name one)" >&2; return 1 ;;
    esac
}
