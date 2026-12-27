# fnx build: CUDA 12.9, sm_70, gcc-14 (prod's V100s; ARCH=86 for RTX 3090s, other arches below)
#   make            the engine, the picture encoder and the server (bin/sfnx, bin/sfnx-vision, bin/sfnx-front; llama.cpp's
#                   libraries first if missing) for Qwen4-35B-A3B; FNX_MODEL=fnx for Qwen3.8-Flash-Next, FNX_MODEL=27b for Qwen3.8-27B;
#                   FNX_MODEL=nano for Mistral 5 Nano (bin/sfnx, bin/sfnx-vision, bin/sfnx-vision-nano (its encoder split
#                   across the cards), bin/sfnx-front, bin/fnx_run and its contract's
#                   programs; the Qwen layers' programs are refused)
#   make install    the systemd unit (serve/sfnx.service.in for this checkout and user, port 8080), enabled at boot;
#                   CONFIG=path runs that config instead of serve/sfnx.json (it may live outside the checkout)
#   make test-bin   the test programs (bin/fnx_run, bin/batch_test, bin/cache_test, bin/sample_test, bin/gguf_test,
#                   bin/topk_test, bin/sfnx_input_test, bin/picture_rows_test, bin/batch_plan_test, bin/stage_test,
#                   bin/pf_ring_plan_test, bin/rope_test, bin/card_check_test)
#   make ref        llama.cpp's reference tools (ref/fnx_ref, ref/fnx_logref, ref/img_logref, ref/mmid_bench)
#   make trace      the CUPTI kernel tracer for `tools/lab.sh trace` and the *_trace.sh scripts
#   LLAMA=path      llama.cpp at a37cc46 somewhere other than ./llama.cpp
#   LLAMA_REF=path  the llama.cpp the references and the picture encoder link: LLAMA, ./llama.cpp-qwen4 for 35b,
#                   ./llama.cpp-nano for nano
#   ARCH=86         the cards' compute capability: 70 (V100, prod, the default), 86 (RTX 3090), or 80, 89, 90, 100, 120
#                   (build, never run)
#   FNX_NANO_PORTABLE=1  Nano on V100s with the kernels every other arch and card count gets (0, the V100s' own, is the default)
#   CUDA=path       the CUDA toolkit, /usr/local/cuda by default: nvcc, CUPTI and llama.cpp's build all come from it
.DEFAULT_GOAL := build
.PHONY: build install test-bin ref trace
CUDA ?= /usr/local/cuda
NVCC := $(CUDA)/bin/nvcc
# 70 is prod's. 86 has run on RTX 3090s at a tester's (CUDA 12.9 there: with 12.8 and driver 595 the engine hung in
# cudaGraphInstantiate); its numbers are theirs (docs/verification.md). 80, 89, 90, 100 and 120 compile (every object,
# nvcc 12.9) and have never run; what a card must be beyond its arch the engine checks when it starts
# (docs/config.md, Other GPUs). 75 is refused here: the prompt path's recurrent kernel takes ~73 KB of shared memory a
# block (GCH_REC_SMEM, src/gdn_prompt.cuh) and Turing gives 64.
# build/arch holds the arch the objects in build/ were made for, as build/ncard holds the count, and build/cuda the nvcc
# and its version
ARCH ?= 70
# stripped, as " 86" from the environment would split the flags and never match its stamp; then one word, as $(filter)
# matches word by word and "86 90" would pass it
override ARCH := $(strip $(ARCH))
$(if $(word 2,$(ARCH)),$(error ARCH: one value, not '$(ARCH)'))
$(if $(filter 75,$(ARCH)),$(error ARCH: 75 (Turing) gives a block 64 KB of shared memory, and the prompt path's recurrent kernel takes ~73 KB))
$(if $(filter 70 80 86 89 90 100 120,$(ARCH)),,$(error ARCH: 70 (V100), 86 (RTX 3090), or 80, 89, 90, 100, 120 (build, never run); not '$(ARCH)'))
ref: ref/fnx_ref ref/fnx_logref ref/img_logref ref/mmid_bench bin/ks_check
trace: tools/trace/libcupti_trace.so
CUPTI := $(CUDA)/extras/CUPTI
tools/trace/libcupti_trace.so: tools/trace/cupti_trace.cpp
	g++-14 -O2 -std=c++17 -shared -fPIC -I$(CUPTI)/include -I$(CUDA)/include -o $@ $< \
	    -L$(CUPTI)/lib64 -Wl,-rpath,$(CUPTI)/lib64 -lcupti -lpthread
# no built-in rules: with them make remakes an included build/kernels_p0.d by `%: %.o` from build/kernels_p0.d.o, which
# the kernels_p% rule then compiles with FNX_KPART=0.d ("floating constant in preprocessor expression")
MAKEFLAGS += --no-builtin-rules
.SUFFIXES:
build: bin/sfnx bin/sfnx-vision bin/sfnx-front
# the server (front/): any model's, any card's. cargo 1.88 or later, a distribution's or rustup's
CARGO ?= cargo
bin/sfnx-front: $(shell find front/src -name '*.rs') front/Cargo.toml front/Cargo.lock $(wildcard front/web/*)
	@command -v $(CARGO) > /dev/null || { echo "bin/sfnx-front: no $(CARGO): install Rust 1.88 or later (https://rustup.rs, or the distribution's cargo)" >&2; exit 1; }
	$(CARGO) build --release --locked --manifest-path front/Cargo.toml --target-dir build/front
	mkdir -p bin && install -m 755 build/front/release/sfnx-front $@
test-bin: bin/fnx_run bin/batch_test bin/cache_test bin/sample_test bin/gguf_test bin/topk_test bin/sfnx_input_test bin/picture_rows_test bin/batch_plan_test \
          bin/stage_test bin/pf_ring_plan_test bin/rope_test bin/card_check_test bin/ple_test
CONFIG ?= $(if $(filter nano,$(FNX_MODEL)),serve/sfnx-nano.json,serve/sfnx.json)
# The config is checked as the server checks it before loading anything (--check-config), so a config it would
# refuse stops the install rather than a boot; what needs the model (the context against its trained length) the engine
# refuses when it starts. Its path is made absolute but a link is kept a link (repointing it then
# switches configs at the next restart), and it may hold only what sed and systemd's ExecStart take as is. The unit is
# written whole to build/ first and moved into place only once nothing in it is left unfilled.
install: build
	cfg=$$(realpath -s "$(CONFIG)") && [ -f "$$cfg" ] || { echo "install: no config $(CONFIG)" >&2; exit 1; }; \
	for p in "$$cfg" "$(CURDIR)"; do case "$$p" in *[!A-Za-z0-9._/+-]*) \
	    echo "install: $$p has characters a unit's ExecStart cannot hold as is (letters, digits, . _ / + - only)" >&2; exit 1;; esac; done; \
	bin/sfnx-front --check-config "$$cfg" && \
	sed -e "s|@ROOT@|$(CURDIR)|g" -e "s|@CONFIG@|$$cfg|" -e "s|@USER@|$$(id -un)|" -e "s|@GROUP@|$$(id -gn)|" \
	    serve/sfnx.service.in > build/sfnx.service && \
	if grep -n '@[A-Z]*@' build/sfnx.service; then echo "install: build/sfnx.service has unfilled fields" >&2; exit 1; fi && \
	sudo install -m 644 build/sfnx.service /etc/systemd/system/sfnx.service
	sudo systemctl daemon-reload
	sudo systemctl enable sfnx
	@echo "install: the unit runs $(CONFIG); a running sfnx keeps its old config until sudo systemctl restart sfnx"

# llama.cpp at a37cc46 (its ggml headers; its libraries for the picture encoder): a checkout in llama.cpp/, or LLAMA=path
LLAMA ?= $(CURDIR)/llama.cpp
GG := $(LLAMA)/ggml
# the llama.cpp the reference tools (ref/) and the picture encoder link: they load the model itself, and the 35B's GGUF
# (fused tensors, the "qwen4" pre-tokenizer) needs one with its support (ggml-org/llama.cpp#33626; a274a3948 here): a
# checkout in llama.cpp-qwen4/, or LLAMA_REF=path. The engine's kernels keep the ggml headers above for every model
# Nano's ("nemochonk", ggml-org/llama.cpp#35028, its draft block in the GGUF #35052) is 3ea58b12 or later, in llama.cpp-nano/
LLAMA_REF ?= $(if $(filter 35b,$(FNX_MODEL)),$(CURDIR)/llama.cpp-qwen4,$(if $(filter nano,$(FNX_MODEL)),$(CURDIR)/llama.cpp-nano,$(LLAMA)))
NVFLAGS := -DFNX_DIR='"$(CURDIR)"' -O3 --use_fast_math -std=c++17 -arch=sm_$(ARCH) -ccbin g++-14 -Wno-deprecated-gpu-targets -I$(GG)/src/ggml-cuda -I$(GG)/src -I$(GG)/include --expt-relaxed-constexpr
# the cards every layer is split across (src/model.hpp): 3 (prod), or 2, 4, 6 or 8 (make FNX_NCARD=4 ...; the counts
# the model's shapes divide by, src/card_split.hpp; above three untested on hardware). build/ncard holds the count the
# objects in build/ were made for; a different count rewrites it, which rebuilds them all. It is written while make
# reads this file, so any make in this checkout restamps it to its count, -n and `make ref` too
FNX_NCARD ?= 3
# stripped and one word, as ARCH is
override FNX_NCARD := $(strip $(FNX_NCARD))
$(if $(word 2,$(FNX_NCARD)),$(error FNX_NCARD: one value, not '$(FNX_NCARD)'))
$(if $(filter 2 3 4 6 8,$(FNX_NCARD)),,$(error FNX_NCARD: 2, 3, 4, 6 or 8 (src/card_split.hpp; at most 8 for CUDA's peers a card), not '$(FNX_NCARD)'))
NVFLAGS += -DFNX_NCARD=$(FNX_NCARD) -DFNX_ARCH=$(ARCH)
# the model (src/model.hpp): 35b (Qwen4-35B-A3B, prod: Flash-Next's architecture at smaller shapes, the same
# engine), fnx (Qwen3.8-Flash-Next: serve/sfnx-fnx.json and its variants) or 27b (Qwen3.8-27B: src/s27_*,
# bin/s27_run). build/model holds it as build/ncard holds the count; the 27B is built for two, three or four cards
# (src/s27_attn.cuh: every card reads as many KV heads), other counts refused. nano (Mistral 5 Nano: src/nano_*,
# the goals below)
# Installing a shipped Nano config must never rebuild the default Qwen engine.
ifneq ($(filter install,$(MAKECMDGOALS)),)
ifneq ($(filter sfnx-nano.json,$(notdir $(CONFIG))),)
FNX_MODEL ?= nano
ifneq ($(strip $(FNX_MODEL)),nano)
$(error $(CONFIG) requires FNX_MODEL=nano)
endif
endif
endif
FNX_MODEL ?= 35b
override FNX_MODEL := $(strip $(FNX_MODEL))
$(if $(filter fnx 35b 27b nano,$(FNX_MODEL)),,$(error FNX_MODEL: fnx, 35b, 27b or nano, not '$(FNX_MODEL)'))
$(if $(and $(filter 27b,$(FNX_MODEL)),$(filter-out 2 3 4,$(FNX_NCARD))),$(error FNX_MODEL=27b: two, three or four cards (its K/V heads are placed for those), not FNX_NCARD=$(FNX_NCARD)))
FNX_27B := $(if $(filter 27b,$(FNX_MODEL)),1,0)
FNX_35B := $(if $(filter 35b,$(FNX_MODEL)),1,0)
FNX_NANO := $(if $(filter nano,$(FNX_MODEL)),1,0)
# FNX_NANO_PORTABLE=1: Nano on sm_70 with the kernels every other arch and card count gets, to test those on V100s
FNX_NANO_PORTABLE ?= 0
override FNX_NANO_PORTABLE := $(strip $(FNX_NANO_PORTABLE))
$(if $(filter 0 1,$(FNX_NANO_PORTABLE)),,$(error FNX_NANO_PORTABLE: 0 or 1, not '$(FNX_NANO_PORTABLE)'))
$(if $(and $(filter 1,$(FNX_NANO_PORTABLE)),$(filter 0,$(FNX_NANO))),$(error FNX_NANO_PORTABLE=1: make FNX_MODEL=nano))
MODEL_DEFS := -DFNX_27B=$(FNX_27B) -DFNX_35B=$(FNX_35B) -DFNX_NANO=$(FNX_NANO)
NVFLAGS += $(MODEL_DEFS)
# the 27B's own programs (make FNX_MODEL=27b), and the lab, which holds Flash-Next or the 35B (the 27B loads plain); refused
# before the stamps below, which a refused make must leave as they were
S27_BIN := bin/s27_run bin/s27_probe bin/s27_ring_test bin/s27_bw_probe
FNX_BIN := lab bin/fnx_lab bin/fnx_hold build/libfnx_lab.so
$(if $(and $(filter 0,$(FNX_27B)),$(filter $(S27_BIN),$(MAKECMDGOALS))),$(error $(filter $(S27_BIN),$(MAKECMDGOALS)): make FNX_MODEL=27b))
$(if $(and $(filter 1,$(FNX_27B)),$(filter $(FNX_BIN),$(MAKECMDGOALS))),$(error $(filter $(FNX_BIN),$(MAKECMDGOALS)): Flash-Next's and the 35B's, not FNX_MODEL=27b's))
# what a Nano build makes: its contract's programs, the engine process, the picture encoders and fnx_run, the
# model-free CPU tests and the reference tools; every other goal (the lab, the Qwen layers' tests) is refused by
# name, and the bare make makes the contract's programs, the engine and the encoders
NANO_BIN := bin/nano_probe bin/nano_contract_test bin/nano_top_test
NANO_ONLY := $(NANO_BIN) bin/nano_pair bin/sfnx-vision-nano bin/nano_vision_check
NANO_GOALS := nano install bin/sample_test $(NANO_ONLY) bin/sfnx bin/sfnx-vision bin/sfnx-front bin/fnx_run bin/gguf_test bin/sfnx_input_test bin/picture_rows_test bin/rope_test ref/fnx_logref ref/fnx_ref
$(if $(and $(filter 0,$(FNX_NANO)),$(filter $(NANO_ONLY),$(MAKECMDGOALS))),$(error $(filter $(NANO_ONLY),$(MAKECMDGOALS)): make FNX_MODEL=nano))
$(if $(and $(filter 1,$(FNX_NANO)),$(filter-out $(NANO_GOALS) build/%,$(MAKECMDGOALS))),$(error FNX_MODEL=nano builds $(NANO_GOALS), not $(filter-out $(NANO_GOALS) build/%,$(MAKECMDGOALS))))
ifeq ($(FNX_NANO),1)
.DEFAULT_GOAL := nano
endif
.PHONY: nano
nano: $(NANO_BIN) bin/sfnx bin/sfnx-vision bin/sfnx-vision-nano bin/sfnx-front bin/fnx_run
# the stamps, written with make's own $(file) (4.2 and later), not a shell, so no setting's text runs as one; and only
# when their text changes, as a rewritten stamp rebuilds everything. stamp(file,text)
stamp = $(if $(and $(findstring x$(2)x,x$(file <$(1))x),$(findstring x$(file <$(1))x,x$(2)x)),,$(file >$(1),$(2)))
$(shell mkdir -p build)
$(call stamp,build/ncard,$(FNX_NCARD))
$(call stamp,build/arch,$(ARCH))
$(call stamp,build/model,$(FNX_MODEL))
$(if $(filter 1,$(FNX_NANO)),$(call stamp,build/nano_portable,$(FNX_NANO_PORTABLE)))
# nvcc's last version line, "none" when there is none: the CPU tests still build, anything CUDA fails at its first nvcc.
# (Running it takes CUDA's path through a shell, as every recipe here does)
NVCC_VERSION := $(shell "$(NVCC)" --version 2>/dev/null | tail -1)
NVCC_ID := $(NVCC) $(or $(NVCC_VERSION),none)
$(if $(NVCC_VERSION),,$(if $(wildcard $(NVCC)),$(warning nvcc at $(NVCC) gave no version: anything CUDA will fail),\
    $(warning no nvcc at $(NVCC) (CUDA=$(CUDA)): only the CPU tests can build)))
$(call stamp,build/cuda,$(NVCC_ID))
STAMPS := build/ncard build/arch build/cuda build/model $(if $(filter 1,$(FNX_NANO)),build/nano_portable)

bin/gguf_test: tools/gguf_test.cpp src/gguf.cpp src/gguf.hpp src/rope_gguf.hpp build/model
	mkdir -p bin && g++-14 -O2 -std=c++17 $(MODEL_DEFS) -o $@ tools/gguf_test.cpp src/gguf.cpp
bin/ple_test: tools/ple_test.cpp tools/ref_tokens.hpp src/ple_io.cpp src/ple_io.hpp src/env.hpp src/gguf.cpp src/gguf.hpp build/model
	mkdir -p bin && g++-14 -O2 -std=c++17 -Wall -pthread $(MODEL_DEFS) -o $@ tools/ple_test.cpp src/ple_io.cpp src/gguf.cpp
bin/stage_test: tools/stage_test.cpp src/gguf.cpp src/gguf.hpp build/model
	mkdir -p bin && g++-14 -O2 -std=c++17 $(MODEL_DEFS) -o $@ tools/stage_test.cpp src/gguf.cpp -lpthread
# Nano's loader contract on the CPU: a real file (nano_probe) and the downloaded files' layouts, whole and broken (nano_contract_test)
NANO_SRC := src/nano_model.cpp src/nano_model.hpp src/gguf.cpp src/gguf.hpp build/model
bin/nano_probe: tools/nano_probe.cpp $(NANO_SRC) build/ncard
	mkdir -p bin && g++-14 -O2 -std=c++17 -Wall $(MODEL_DEFS) -DFNX_NCARD=$(FNX_NCARD) -o $@ tools/nano_probe.cpp src/nano_model.cpp src/gguf.cpp
bin/nano_contract_test: tools/nano_contract_test.cpp src/nano_index.hpp src/nano_layout.hpp $(NANO_SRC) $(wildcard data/nano-layout/*.txt)
	mkdir -p bin && g++-14 -O2 -std=c++17 -Wall $(MODEL_DEFS) -DFNX_DIR='"$(CURDIR)"' -o $@ tools/nano_contract_test.cpp src/nano_model.cpp src/gguf.cpp
bin/sfnx_input_test: tools/sfnx_input_test.cpp tools/sfnx_input.hpp
	mkdir -p bin && g++-14 -O2 -std=c++17 -Wall -pthread -o $@ tools/sfnx_input_test.cpp
bin/picture_rows_test: tools/picture_rows_test.cpp tools/picture_rows.hpp
	mkdir -p bin && g++-14 -O2 -std=c++17 -Wall -o $@ tools/picture_rows_test.cpp
# the batched drafts' row plan, on the CPU alone
bin/batch_plan_test: tools/batch_plan_test.cpp src/batch_plan.hpp build/ncard build/model
	mkdir -p bin && g++-14 -O2 -std=c++17 -Wall -DFNX_NCARD=$(FNX_NCARD) $(MODEL_DEFS) -o $@ tools/batch_plan_test.cpp
# the prompt path's ring plan against the two- and three-card sequences, and every supported count's sum, on the CPU
bin/pf_ring_plan_test: tools/pf_ring_plan_test.cpp src/moe_schedule.hpp src/pf_ring_plan.hpp src/card_split.hpp src/model.hpp src/gguf.hpp build/ncard build/model
	mkdir -p bin && g++-14 -O2 -std=c++17 -Wall -DFNX_NCARD=$(FNX_NCARD) $(MODEL_DEFS) -o $@ tools/pf_ring_plan_test.cpp
# YaRN's band, angles and magnitude against ggml's, on the CPU alone
bin/rope_test: tools/rope_test.cpp src/rope.hpp
	mkdir -p bin && g++-14 -O2 -std=c++17 -Wall -o $@ tools/rope_test.cpp
# the start-up card checks against real cards' numbers and sysfs text, on the CPU alone
bin/card_check_test: tools/card_check_test.cpp src/card_check.hpp src/peer_probe.hpp src/model.hpp src/card_split.hpp src/gguf.hpp build/ncard build/model
	mkdir -p bin && g++-14 -O2 -std=c++17 -Wall -DFNX_NCARD=$(FNX_NCARD) $(MODEL_DEFS) -o $@ tools/card_check_test.cpp

# one object per source in build/ (headers tracked by nvcc's own dependency files), so a change recompiles only the
# objects it touches; every engine program and the lab's library link the same objects (position independent).
# kernels.cu compiles as KPARTS objects in parallel (make -j), each with its share of the launchers (FNX_KPART)
KPARTS := 0 1 2 3 4 5 6 7 8
KERN_OBJ := $(foreach p,$(KPARTS),build/kernels_p$(p).o)
# the 27B's Engine (engine.hpp's interface) is its own: s27_engine.cu and its prompt path, Nano's nano_engine.cu and
# nano_prefill.cu with its kernels; everything else links shared
ENG_MODEL := $(if $(filter 1,$(FNX_27B)),s27_,$(if $(filter 1,$(FNX_NANO)),nano_,))
ENG_EXTRA := $(if $(filter 1,$(FNX_NANO)),build/nano_kernels.o build/nano_model.o,)
# Nano on two or three V100s: kernels, a prompt schedule and an expert layout (32-row bands, src/mx_layout.cuh) measured
# on PCIe cards. Every other arch and card count, and FNX_NANO_PORTABLE=1, builds the portable kernels
NANO_V100 := $(if $(filter 1,$(FNX_NANO_PORTABLE)),,$(filter nano-70-2 nano-70-3,$(FNX_MODEL)-$(ARCH)-$(FNX_NCARD)))
ifneq ($(NANO_V100),)
ENG_EXTRA += build/nano_route.o build/nano_experts.o build/mx_layout.o
NANO_V100_OBJ := build/nano_engine.o build/nano_kernels.o build/nano_prefill.o build/nano_experts.o build/kernels_p6.o build/moe_mma.o
$(NANO_V100_OBJ): private NVFLAGS += -Isrc/nano_v100 -Isrc
# whoever writes or reads the experts' bytes agrees on their layout
build/model.o build/nano_kernels.o build/nano_experts.o build/mx_layout.o build/moe_mma.o: private NVFLAGS += -DFNX_MX_BAND=32
build/nano_engine.o build/nano_kernels.o build/nano_prefill.o: private NVFLAGS += -DFNX_NANO_PACK -DFNX_STAGING=15 -DFNX_GDP_GRAPH
build/nano_engine.o: private NVFLAGS += -DFNX_NANO_INDEX=1 -DFNX_RING_PRIORITY=2
build/nano_kernels.o: private NVFLAGS += -DFNX_GDP_UNROLL=2 -DFNX_INDEX_CUT -DFNX_COMPACT_ATTN=1 -DFNX_NANO_MX_WORDS -DFNX_NANO_JOINT -DFNX_COMPILED_ROUTE -DFNX_COMPILED_EXPERTS
build/nano_prefill.o: private NVFLAGS += -DFNX_SEED_SPLIT
build/nano_prefill.o build/kernels_p6.o: private NVFLAGS += -DFNX_SEED_ROWS=2
build/kernels_p6.o: private NVFLAGS += -DFNX_DENSE_PLAN
# the flags above are not in the stamps: an object built with an older Makefile's may hold another expert layout
$(NANO_V100_OBJ) build/model.o build/mx_layout.o: Makefile
endif
# three cards add the compiled row graph, the window ring and the peer index exchange
ifeq ($(NANO_V100),nano-70-3)
NANO_LIB := -lcublasLt
build/model.o: private NVFLAGS += -DFNX_ATTENTION_COSTS
build/nano_engine.o: private NVFLAGS += -DFNX_GRAPH -DFNX_WINDOW_RING -DFNX_INDEX_PEER
endif
ENG_OBJ := build/gguf.o build/model.o build/ple_io.o build/store.o $(KERN_OBJ) build/moe_mma.o build/$(ENG_MODEL)engine.o build/engine_common.o build/peer_probe.o build/$(ENG_MODEL)prefill.o build/session.o build/batch.o $(ENG_EXTRA)
PIC := -Xcompiler -fPIC
build/kernels_p%.o: src/kernels.cu $(STAMPS)
	@mkdir -p build
	$(NVCC) $(NVFLAGS) $(PIC) -DFNX_KPART=$* -MD -MF build/kernels_p$*.d -c -o $@ $<
build/%.o: src/%.cu $(STAMPS)
	@mkdir -p build
	$(NVCC) $(NVFLAGS) $(PIC) -MD -MF build/$*.d -c -o $@ $<
build/%.o: src/%.cpp $(STAMPS)
	@mkdir -p build
	$(NVCC) $(NVFLAGS) $(PIC) -MD -MF build/$*.d -c -o $@ $<
build/tool_%.o: tools/%.cpp $(STAMPS)
	@mkdir -p build
	$(NVCC) $(NVFLAGS) $(PIC) -MD -MF build/tool_$*.d -c -o $@ $<
build/tool_%.o: tools/%.cu $(STAMPS)
	@mkdir -p build
	$(NVCC) $(NVFLAGS) $(PIC) -MD -MF build/tool_$*.d -c -o $@ $<
-include $(wildcard build/*.d)

bin/load_probe: build/tool_load_probe.o build/gguf.o build/model.o build/ple_io.o build/store.o
	@mkdir -p bin
	$(NVCC) $(NVFLAGS) -o $@ $^ -lcuda
bin/s27_run: build/tool_s27_run.o $(ENG_OBJ)
	@mkdir -p bin
	$(NVCC) $(NVFLAGS) -o $@ $^ -lcublas $(NANO_LIB) -lcuda -lpthread
bin/s27_bw_probe: build/tool_s27_bw_probe.o
	@mkdir -p bin
	$(NVCC) $(NVFLAGS) -o $@ $^
bin/kbench bin/s27_probe bin/s27_ring_test bin/moe_mma_bench bin/topk_test: bin/%: build/tool_%.o $(KERN_OBJ) build/moe_mma.o
	@mkdir -p bin
	$(NVCC) $(NVFLAGS) -o $@ $^
bin/sfnx: build/tool_sfnx.o $(ENG_OBJ)
	@mkdir -p bin
	$(NVCC) $(NVFLAGS) -o $@ $^ -lcublas $(NANO_LIB) -lcuda -lpthread
bin/fnx_run bin/sample_test bin/cache_test bin/lanes_test bin/batch_test bin/nano_top_test bin/nano_pair: bin/%: build/tool_%.o $(ENG_OBJ)
	@mkdir -p bin
	$(NVCC) $(NVFLAGS) -o $@ $^ -lcublas $(NANO_LIB) -lcuda -lpthread

# the lab (tools/fnx_lab.cpp): bin/fnx_lab keeps the model loaded and runs fnx_run's commands from build/libfnx_lab.so,
# which holds the engine and is reloaded after a rebuild; both use the shared CUDA runtime, and the lab exports the
# model's code (gguf, model) to the library
LAB_OBJ := $(KERN_OBJ) build/moe_mma.o build/engine.o build/engine_common.o build/peer_probe.o build/prefill.o build/session.o build/batch.o build/pic/tool_fnx_run.o
build/pic/tool_fnx_run.o: tools/fnx_run.cpp $(STAMPS)
	@mkdir -p build/pic
	$(NVCC) $(NVFLAGS) -Xcompiler -fPIC -DFNX_LAB_LIB -MD -MF build/pic/tool_fnx_run.d -c -o $@ $<
-include $(wildcard build/pic/*.d)
build/libfnx_lab.so: $(LAB_OBJ)
	$(NVCC) $(NVFLAGS) -shared -cudart shared -o $@.new $^ -lcublas -lcuda && mv -f $@.new $@
bin/fnx_lab: build/tool_fnx_lab.o build/gguf.o build/model.o build/ple_io.o build/store.o build/libfnx_lab.so
	@mkdir -p bin
	$(NVCC) $(NVFLAGS) -cudart shared -Xlinker -export-dynamic -o $@ build/tool_fnx_lab.o build/gguf.o build/model.o build/ple_io.o build/store.o -ldl -lcuda
.PHONY: lab
# bin/fnx_hold: the lab's holder (the weights in shared memory, src/store.hpp; tools/lab.sh starts it)
bin/fnx_hold: build/tool_fnx_hold.o build/gguf.o build/model.o build/ple_io.o build/store.o
	@mkdir -p bin
	$(NVCC) $(NVFLAGS) -cudart shared -o $@ $^ -lcuda
lab: bin/fnx_lab bin/fnx_hold build/libfnx_lab.so
# the loader sources' hash, built into the holder and the worker: the holder refuses a worker built from other ones
# (tools/lab_proto.hpp). A new hash names a new stamp file, which rebuilds both objects. A count other than 3 joins the
# hash (a two-card worker refuses a three-card holder); three cards' hash is the sources' alone, so prod's holder
# stamp follows only the loader's code
LOADER_SRC := src/model.cpp src/model.hpp src/ple_io.cpp src/ple_io.hpp src/card_split.hpp src/gguf.cpp src/gguf.hpp src/store.cpp src/store.hpp tools/lab_proto.hpp
$(if $(filter-out $(wildcard $(LOADER_SRC)),$(LOADER_SRC)),$(error loader sources missing: $(filter-out $(wildcard $(LOADER_SRC)),$(LOADER_SRC))))
LOADER_REV := $(shell { cat $(LOADER_SRC); [ $(FNX_NCARD) = 3 ] || echo ncard $(FNX_NCARD); } | sha1sum | cut -c1-16)
build/loader_rev.$(LOADER_REV):
	@mkdir -p build && touch $@
build/tool_fnx_hold.o build/tool_fnx_lab.o: build/loader_rev.$(LOADER_REV)
build/tool_fnx_hold.o build/tool_fnx_lab.o: NVFLAGS += -DFNX_LOADER_REV='"$(LOADER_REV)"'

# Nano stages a patched copy of llama.cpp-nano's mtmd into build/ (leaving llama.cpp-nano untouched)
# and compiles it against llama and ggml. Other models link their checkout's libmtmd.so.
LU := $(abspath $(LLAMA_REF))
VISION_LIB := $(LU)/build/bin/$(if $(filter 1,$(FNX_NANO)),libllama,libmtmd).so
# llama.cpp's libraries are built once (the rule below has no prerequisites), so ones built for another arch or with
# another nvcc stop here, not at the first picture ("no kernel image") or as kernels the driver compiles from PTX at
# load. The arch is the cubins' in libggml-cuda.so itself; nvcc is the one CMake found when it configured, by its path
# (links followed, so another install at the same version shows) and its version (so a toolkit swapped under the same
# path shows); a configure not followed by a build does not. Each input missing
# says so by name rather than as a mismatch. A second worktree's llama.cpp is the main checkout's: one arch and
# toolkit a box. The encoder is rebuilt with the engine's arch (build/arch)
.PHONY: llama-check
llama-check: $(VISION_LIB)
	@lib=$(LU)/build/bin/libggml-cuda.so; dump=$(CUDA)/bin/cuobjdump; \
	[ -x "$$dump" ] || { echo "llama-check: no cuobjdump at $$dump: CUDA=$(CUDA) is not a CUDA toolkit" >&2; exit 1; }; \
	[ -f "$$lib" ] || { echo "llama-check: no $$lib: llama.cpp in $(LU)/build was built without CUDA (GGML_CUDA=ON)" >&2; exit 1; }; \
	elf=$$("$$dump" --list-elf "$$lib") || { echo "llama-check: $$dump --list-elf $$lib failed" >&2; exit 1; }; \
	got=$$(printf '%s\n' "$$elf" | sed -n 's/.*\.\(sm_[0-9a-z]*\)\.cubin$$/\1/p' | sort -u | tr '\n' ' '); \
	[ "$$got" = "sm_$(ARCH) " ] || { echo "llama-check: $$lib holds kernels for '$$got', this build is for sm_$(ARCH): reconfigure llama.cpp with -DCMAKE_CUDA_ARCHITECTURES=$(ARCH) and rebuild it (cmake --build $(LU)/build --target $(if $(filter 1,$(FNX_NANO)),llama,mtmd llama))" >&2; exit 1; }; \
	set -- $(LU)/build/CMakeFiles/*/CMakeCUDACompiler.cmake; \
	[ -f "$$1" ] || { echo "llama-check: no $(LU)/build/CMakeFiles/*/CMakeCUDACompiler.cmake: CMake never configured CUDA there" >&2; exit 1; }; \
	[ $$# = 1 ] || { echo "llama-check: $$# CMake versions configured $(LU)/build ($$*): which nvcc built it is unknown; move it aside and make builds it again" >&2; exit 1; }; \
	was=$$(sed -n 's/^set(CMAKE_CUDA_COMPILER_VERSION "\(.*\)")$$/\1/p' "$$1"); \
	[ -n "$$was" ] || { echo "llama-check: no CMAKE_CUDA_COMPILER_VERSION in $$1" >&2; exit 1; }; \
	[ -x "$(NVCC)" ] || { echo "llama-check: no nvcc at $(NVCC)" >&2; exit 1; }; \
	cc=$$(sed -n 's/^set(CMAKE_CUDA_COMPILER "\(.*\)")$$/\1/p' "$$1"); \
	[ -n "$$cc" ] || { echo "llama-check: no CMAKE_CUDA_COMPILER in $$1" >&2; exit 1; }; \
	ccr=$$(realpath -m "$$cc") && [ -n "$$ccr" ] || { echo "llama-check: realpath -m $$cc failed" >&2; exit 1; }; \
	nvr=$$(realpath "$(NVCC)") && [ -n "$$nvr" ] || { echo "llama-check: realpath $(NVCC) failed" >&2; exit 1; }; \
	[ "$$ccr" = "$$nvr" ] || { echo "llama-check: llama.cpp in $(LU)/build was configured with $$cc ($$ccr), this build's nvcc is $(NVCC) ($$nvr). CMake keeps the compiler it first found: move $(LU)/build aside and make builds it again with $(NVCC)" >&2; exit 1; }; \
	ver=$$("$(NVCC)" --version) || { echo "llama-check: $(NVCC) --version failed" >&2; exit 1; }; \
	now=$$(printf '%s\n' "$$ver" | sed -n 's/.*, V\([0-9.]*\)$$/\1/p'); \
	[ -n "$$now" ] || { echo "llama-check: no version in $(NVCC) --version: '$$ver'" >&2; exit 1; }; \
	[ "$$was" = "$$now" ] || { echo "llama-check: llama.cpp in $(LU)/build was configured with nvcc $$was ($$1), this build's $(NVCC) is $$now. CMake keeps the compiler it first found: move $(LU)/build aside and make builds it again with $(NVCC)" >&2; exit 1; }
ifeq ($(FNX_NANO),1)
# Stage a patched copy of llama.cpp-nano's mtmd into build/ and keep its executable separate
# so switching models cannot leave another model's encoder in bin/.
.PHONY: nano-vision-build
nano-vision-build: $(VISION_LIB) | llama-check
	python3 vision/split/stage_mtmd.py "$(LU)" build/nano-vision/mtmd
	cmake -S vision -B build/nano-vision -G Ninja -DLLAMA_DIR="$(LU)" -DMTMD_DIR="$(CURDIR)/build/nano-vision/mtmd" -DCMAKE_BUILD_TYPE=Release \
	    -DCMAKE_C_COMPILER=gcc-14 -DCMAKE_CXX_COMPILER=g++-14
	cmake --build build/nano-vision --target sfnx-vision
bin/sfnx-vision: nano-vision-build
	mkdir -p bin && cmake -E copy_if_different build/nano-vision/sfnx-vision $@
# the encoder split across the cards (vision/nano/). Not with NVFLAGS: --use_fast_math would round the pictures' resize
# otherwise than mtmd does. The picture decoder is llama.cpp's vendored wuffs
build: bin/sfnx-vision-nano
WUFFS := $(LU)/vendor/wuffs
NENC := build/nano-encoder
# whose sources the objects below hold: another llama.cpp's may be older than they are
$(call stamp,build/llama-nano,$(realpath $(LU)))
NENC_FLAGS := -O3 -std=c++17 -Isrc $(MODEL_DEFS)
NENC_LINK := -L$(CUDA)/lib64 -Wl,-rpath,$(CUDA)/lib64 -lcublas -lcudart -pthread
$(NENC)/encoder.o: vision/nano/encoder.cu $(STAMPS)
	@mkdir -p $(NENC)
	$(NVCC) -arch=sm_$(ARCH) -ccbin g++-14 -Wno-deprecated-gpu-targets $(NENC_FLAGS) -MD -MF $(NENC)/encoder.d -c -o $@ $<
$(NENC)/main.o $(NENC)/picture.o: $(NENC)/%.o: vision/nano/%.cpp $(STAMPS) build/llama-nano
	@mkdir -p $(NENC)
	g++-14 $(NENC_FLAGS) -Wall -I$(WUFFS) -MD -MF $(NENC)/$*.d -c -o $@ $<
$(NENC)/check.o: vision/nano/check.cpp $(STAMPS) build/llama-nano | llama-check
	@mkdir -p $(NENC)
	g++-14 $(NENC_FLAGS) -ffunction-sections -fdata-sections -I$(LU)/tools/mtmd -I$(LU)/include -I$(LU)/ggml/include -I$(LU)/src -I$(LU)/vendor \
	    -MD -MF $(NENC)/check.d -c -o $@ $<
$(NENC)/wuffs-image.o $(NENC)/wuffs-v0.4-impl.o: $(NENC)/%.o: $(wildcard $(WUFFS)/*.c $(WUFFS)/*.h) $(STAMPS) build/llama-nano
	@mkdir -p $(NENC)
	gcc-14 -O3 -c -o $@ $(WUFFS)/$*.c
-include $(wildcard $(NENC)/*.d)
bin/sfnx-vision-nano: $(addprefix $(NENC)/,encoder.o main.o picture.o wuffs-image.o wuffs-v0.4-impl.o) build/gguf.o
	mkdir -p bin && g++-14 -o $@ $^ $(NENC_LINK)
bin/nano_vision_check: $(addprefix $(NENC)/,check.o encoder.o picture.o) build/gguf.o
	mkdir -p bin && g++-14 -o $@ $^ -Wl,--gc-sections -L$(LU)/build/bin -Wl,-rpath,$(LU)/build/bin -lggml-base $(NENC_LINK)
else
bin/sfnx-vision: vision/sfnx_vision.cpp vision/*.h $(LU)/build/bin/libmtmd.so build/arch build/model | llama-check
	mkdir -p bin && g++-14 -O2 -std=c++17 -I$(LU)/include -I$(LU)/ggml/include -I$(LU)/tools/mtmd -o $@ vision/sfnx_vision.cpp \
	    -L$(LU)/build/bin -lmtmd -lllama -lggml -lggml-base -lggml-cpu -Wl,-rpath,$(LU)/build/bin -lpthread
endif

# the llama.cpp reference tools (ref/): logits and tensor dumps the exactness checks compare against
LLFLAGS = -O2 -std=c++17 -I$(LU)/include -I$(LU)/ggml/include -L$(LU)/build/bin -Wl,-rpath,$(LU)/build/bin
ref/fnx_ref ref/fnx_logref: ref/%: ref/%.cpp ref/logref_yarn.hpp src/env.hpp $(VISION_LIB) build/model | llama-check
	g++-14 $(LLFLAGS) -o $@ $< -lllama -lggml -lggml-base
ref/img_logref: ref/img_logref.cpp ref/logref_yarn.hpp src/env.hpp $(LU)/build/bin/libmtmd.so build/model | llama-check
	g++-14 $(LLFLAGS) -I$(LU)/tools/mtmd -o $@ $< -lmtmd -lllama -lggml -lggml-base
ref/mmid_bench: ref/mmid_bench.cpp $(LU)/build/bin/libmtmd.so | llama-check
	g++-14 $(LLFLAGS) -o $@ $< -lggml -lggml-base -lggml-cuda
# ggml's own dequantization is the reference: the CPU library of the llama.cpp in $(LU), so it is built with the
# reference tools (make ref), not test-bin
bin/ks_check: tools/ks_check.cpp src/quant_host.hpp src/gguf.cpp src/gguf.hpp $(LU)/build/bin/libmtmd.so build/model | llama-check
	mkdir -p bin && g++-14 -O2 -std=c++17 $(MODEL_DEFS) -I$(LU)/ggml/include -o $@ tools/ks_check.cpp src/gguf.cpp \
	    -L$(LU)/build/bin -Wl,-rpath,$(LU)/build/bin -lggml-base

# llama.cpp's libraries, built in its own tree with CUDA for ARCH
$(VISION_LIB):
	test -e $(LU)/.git || { echo "clone llama.cpp into $(LU) first (a37cc46; a274a3948 or later for FNX_MODEL=35b; 3ea58b12 for FNX_MODEL=nano), or make LLAMA=path / LLAMA_REF=path" >&2; exit 1; }
	cmake -S $(LU) -B $(LU)/build -G Ninja -DGGML_CUDA=ON -DCMAKE_CUDA_ARCHITECTURES=$(ARCH) -DCMAKE_BUILD_TYPE=Release \
	    -DCMAKE_C_COMPILER=gcc-14 -DCMAKE_CXX_COMPILER=g++-14 -DCMAKE_CUDA_HOST_COMPILER=g++-14 \
	    -DCMAKE_CUDA_COMPILER=$(NVCC)
	cmake --build $(LU)/build --target $(if $(filter 1,$(FNX_NANO)),llama,mtmd llama)
