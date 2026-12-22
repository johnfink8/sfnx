#!/bin/sh
# The Makefile's checks of the build settings, on the CPU: every bad ARCH, FNX_NCARD and FNX_MODEL, and a program of the
# other model's, stops make with its own message before a stamp is written, and a value padded with spaces is the same setting (no stamp rewritten, so nothing
# rebuilds). Run in a checkout that has been built (build/arch, build/ncard and build/model exist). Exits 1 after
# reporting every difference.
#   tools/build_guards_check.sh
cd "$(dirname "$0")/.." || exit 1
[ -f build/arch ] && [ -f build/ncard ] && [ -f build/model ] ||
    { echo "build_guards_check: no build/arch, build/ncard or build/model: build first (make)"; exit 1; }
fails=0
failed() {
    echo "FAIL: $1"
    fails=$((fails + 1))
}
# WANT ARGS...: make -n with ARGS stops, saying WANT
refused() {
    want=$1
    shift
    if out=$(make -n "$@" build/arch 2>&1); then
        failed "make $* passed"
    else
        case "$out" in
            *"$want"*) ;;
            *) failed "make $* stopped with '$out', want '$want'" ;;
        esac
    fi
}
arch=$(cat build/arch) ncard=$(cat build/ncard) model=$(cat build/model)
mark=$(mktemp) || exit 1
refused "ARCH: 75 (Turing)" ARCH=75
refused "ARCH: one value, not '86 90'" "ARCH=86 90"
refused "not '81'" ARCH=81
refused "not 'sm_86'" ARCH=sm_86
refused "FNX_NCARD: one value, not '3 4'" "FNX_NCARD=3 4"
refused "not '5'" FNX_NCARD=5
refused "FNX_MODEL: fnx, 35b, 27b or nano, not 'q4'" FNX_MODEL=q4
refused "FNX_MODEL=27b: two, three or four cards" FNX_MODEL=27b FNX_NCARD=6
# each model's programs asked of the other's build, which would otherwise rewrite build/model on the way to refusing
refused "make FNX_MODEL=27b" FNX_MODEL=fnx bin/s27_bw_probe
refused "Flash-Next's and the 35B's, not FNX_MODEL=27b's" FNX_MODEL=27b lab
refused "make FNX_MODEL=27b" FNX_MODEL=35b bin/s27_run
# a Nano build refuses the Qwen layers' programs by name, and its own programs are refused in the other builds
refused "FNX_MODEL=nano builds" FNX_MODEL=nano bin/batch_test
refused "FNX_MODEL=nano builds" FNX_MODEL=nano lab
refused "FNX_MODEL=nano builds" FNX_MODEL=nano test-bin
refused "make FNX_MODEL=nano" FNX_MODEL=35b bin/nano_probe
refused "make FNX_MODEL=nano" FNX_MODEL=fnx bin/nano_top_test
# A portable build can also pass the Nano contract. Check which kernels the server links.
refused "requires FNX_MODEL=nano" FNX_MODEL=35b install CONFIG=serve/sfnx-nano-mixed.json
if [ "$model" = nano ]; then
    plan=$(make -Bn ARCH="$arch" FNX_NCARD="$ncard" install CONFIG=serve/sfnx-nano-mixed.json 2>&1) ||
        failed "cannot install the mixed Nano profile"
    case "$plan" in
        *build/nano_engine.o*"unit runs serve/sfnx-nano-mixed.json"*) ;;
        *) failed "mixed install did not select the Nano engine and config" ;;
    esac
    plan=$(make -Bn ARCH="$arch" FNX_NCARD="$ncard" FNX_MODEL=nano bin/sfnx 2>&1) ||
        failed "cannot inspect the Nano build"
    case "$plan" in
        *build/nano_experts.o*) [ "$arch-$ncard" = 70-3 ] || failed "V100 schedule on sm_$arch with $ncard cards" ;;
        *) [ "$arch-$ncard" != 70-3 ] || failed "missing three-card V100 schedule" ;;
    esac
fi
# the same settings padded with spaces, from the command line and from the environment
make -n ARCH=" $arch " FNX_NCARD=" $ncard" FNX_MODEL=" $model " build/arch > /dev/null 2>&1 ||
    failed "make with ARCH=' $arch ' FNX_NCARD=' $ncard' FNX_MODEL=' $model ' stopped"
ARCH=" $arch" FNX_NCARD="$ncard " FNX_MODEL="$model " make -n build/arch > /dev/null 2>&1 ||
    failed "make with ARCH, FNX_NCARD, FNX_MODEL padded in the environment stopped"
for s in build/arch build/ncard build/model; do
    [ -n "$(find "$s" -newer "$mark")" ] && failed "$s was rewritten by a refused or padded make"
done
[ "$(cat build/arch)" = "$arch" ] && [ "$(cat build/ncard)" = "$ncard" ] && [ "$(cat build/model)" = "$model" ] ||
    failed "the stamps changed: $(cat build/arch) $(cat build/ncard) $(cat build/model)"
unlink "$mark"
if [ $fails -gt 0 ]; then
    echo "build_guards_check: $fails failed"
    exit 1
fi
echo "build_guards_check: ok"
