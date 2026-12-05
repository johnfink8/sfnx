# Sourced by the scripts that need the model a checkout was built for (tools/lab.sh, tools/labenv.sh,
# serve/solo_decode.sh). build_model CHECKOUT prints it (build/model, written by make: 35b, fnx or 27b); default_model
# CHECKOUT prints its default GGUF under the checkout's models link. Each says why and fails with no build, and
# default_model for a model the lab does not hold.
build_model() {
    cat "$1/build/model" 2> /dev/null || { echo "no $1/build/model: build first (make)" >&2; return 1; }
}
default_model() {
    local m
    m=$(build_model "$1") || return 1
    case "$m" in
    35b) echo "$1/models/Q8_0/Qwen4-35B-A3B-Q8_0-00001-of-00002.gguf" ;;
    fnx) echo "$1/models/UD-Q4_K_XL/Qwen3.8-Flash-Next-UD-Q4_K_XL-00001-of-00004.gguf" ;;
    *) echo "$1/build/model is '$m': no default GGUF for it (name one)" >&2; return 1 ;;
    esac
}
