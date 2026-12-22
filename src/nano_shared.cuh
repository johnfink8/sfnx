// Included inside nano_engine.cu. The release compiler can assign whole rows of the shared expert to
// a card and gather only the final values. Decode keeps the existing split weights.
#ifdef FNX_SHARED_ROWS
constexpr int shared_begin(int c) { return c * NANO_PFR / NCARD; }
constexpr int shared_count(int c) { return shared_begin(c + 1) - shared_begin(c); }

#ifdef FNX_SHARED_LT
// The sm_70 default changes its reduction for 682/683 rows. This three-way K split
// matched the full-chunk FP32 results on both shard widths with CUDA 12.9.
void prepare_projection(CardBuf& buf, int rows, int width, SharedProjection& p) {
    static_assert(CUDART_VERSION == 12090, "recheck shared projection for this CUDA version");
    ckb(cublasLtCreate(&p.handle), "shared Lt handle");
    ckb(cublasLtMatmulDescCreate(&p.op, CUBLAS_COMPUTE_32F, CUDA_R_32F), "shared Lt operation");
    const auto transpose = CUBLAS_OP_T;
    ckb(cublasLtMatmulDescSetAttribute(p.op, CUBLASLT_MATMUL_DESC_TRANSA, &transpose, sizeof(transpose)), "shared transpose");
    ckb(cublasLtMatrixLayoutCreate(&p.a, CUDA_R_16F, N, width, N), "shared weights");
    ckb(cublasLtMatrixLayoutCreate(&p.b, CUDA_R_16F, N, rows, N), "shared input");
    ckb(cublasLtMatrixLayoutCreate(&p.c, CUDA_R_32F, width, rows, width), "shared result");
    ckb(cublasLtMatmulAlgoInit(p.handle, CUBLAS_COMPUTE_32F, CUDA_R_32F, CUDA_R_16F, CUDA_R_16F,
                               CUDA_R_32F, CUDA_R_32F, 3, &p.algo), "shared algorithm");
    auto set = [&](cublasLtMatmulAlgoConfigAttributes_t key, uint32_t value) {
        ckb(cublasLtMatmulAlgoConfigSetAttribute(&p.algo, key, &value, sizeof(value)), "shared algorithm option");
    };
    set(CUBLASLT_ALGO_CONFIG_TILE_ID, 20);
    set(CUBLASLT_ALGO_CONFIG_SPLITK_NUM, 3);
    set(CUBLASLT_ALGO_CONFIG_REDUCTION_SCHEME, CUBLASLT_REDUCTION_SCHEME_INPLACE);
    set(CUBLASLT_ALGO_CONFIG_CTA_SWIZZLING, 0);
    cublasLtMatmulHeuristicResult_t info{};
    ckb(cublasLtMatmulAlgoCheck(p.handle, p.op, p.a, p.b, p.c, p.c, &p.algo, &info), "check shared algorithm");
    ckb(info.state, "unsupported shared algorithm");
    if (info.workspaceSize > buf.wh_n * sizeof(__half)) throw std::runtime_error("shared projection workspace too small");
}
#endif

// Part c was packed by c and added on the next two cards. Round to half after every hop as in pf_ring_run.
__global__ void k_shared_sum(const float* partial, int c, int rows, __half* result, unsigned* err) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= rows * N) return;
    const int offset = idx / N * NANO_BO + idx % N;
    float value = 0.f;
#pragma unroll
    for (int k = 0; k < NCARD; ++k) {
        const float x = partial[((c + k) % NCARD) * NANO_PFR * NANO_BO + offset];
        const float sum = k ? value + x : x;
        if (!(fabsf(sum) <= RING_MAX)) atomicOr(err, 2u);
        value = __half2float(__float2half(sum));
    }
    result[idx] = __float2half(value);
}

void copy_shared_weights(const Model& model, const std::vector<CardBuf*>& cards) {
    static_assert(NCARD == 3 && NANO_PFR == 2048 && N == 3072);
    for (int c = 0; c < NCARD; ++c) {
        CardBuf& b = *cards[c];
        ck(cudaSetDevice(b.dev), "set");
#ifdef FNX_SHARED_LT
        for (int j = 0; j < 2; ++j) {
            auto* p = new SharedProjection();
            own([p, dev = b.dev] { cudaSetDevice(dev); delete p; });
            prepare_projection(b, shared_count(c), 1344 + 32 * j, *p);
            b.shared_up[j] = p;
        }
#endif
#ifdef FNX_MIXER_EXCHANGE
        cudaFuncAttributes attr;
        ck(cudaFuncGetAttributes(&attr, k_shared_sum), "load local sum before peer waits");
        if (model.cards[c].ngh * GV != FNX_MIXER_EXCHANGE)
            throw std::runtime_error("unexpected recurrent shard width");
#endif
#ifdef FNX_ATTENTION_ROWS
        constexpr int begin[] = {0, 6, 11, 16};
        const auto& local = model.cards[c];
        if (local.q0 != begin[c] || local.nq != begin[c + 1] - begin[c])
            throw std::runtime_error("row attention needs the compiled 6/5/5 query split");
#endif
        for (int i = 0; i < NCARD; ++i) {
            if (i == c) continue;
            auto copy = [&](const DW& w) {
                const size_t count = (size_t) w.n_out * w.n_in;
                auto* p = dalloc<__half>(count);
                ck(cudaMemcpyPeer(p, b.dev, cards[i]->dense.at(&w), cards[i]->dev, count * sizeof(__half)), "copy shared weights");
                b.dense.emplace(&w, p);
            };
            for (int l = 0; l < NL; ++l) {
                const LayerW& layer = model.cards[i].L[l];
#ifdef FNX_ATTENTION_ROWS
                if (!nano_split() && nano_mqa(l)) copy(layer.a_q);
#endif
                if (layer.sh_up.s.q) copy(layer.sh_up);
                if (layer.sh_dn.s.q) copy(layer.sh_dn);
#ifdef FNX_MIXER_EXCHANGE
                if (!nano_mqa(l) && !nano_moe(l)) copy(layer.g_out);
#endif
            }
        }
        ck(cudaDeviceSynchronize(), "shared weights ready");
    }
}

#ifdef FNX_MIXER_EXCHANGE
// A 512-wide broadcast sends 4 MiB/card instead of a 16 MiB residual ring.
// GDP prep and expert partials are dead until the next layer. The index
// exchange uses the same handshake on disjoint layers and sequence numbers.
const __half* mixer_exchange(const std::vector<CardBuf*>& cards, const Model& model, int l, int c) {
    constexpr int K = FNX_MIXER_EXCHANGE;
    static_assert(NCARD * GV <= 2 * GDP_PREP);
    CardBuf& b = *cards[c];
    exchange_ready(cards, c);
    const unsigned seq = ++b.pfr.seq;
    const auto stream = (CUstream) b.st;
    auto input = [](CardBuf& dst, int src) { return (__half*) dst.gdp_prep + src * NANO_PFR * K; };
    nano_q81_f16(b.xq, K, NANO_PFR, b.xh, b.st);
    for (int hop = 1; hop < NCARD; ++hop) {
        const int i = (c + hop) % NCARD;
        CardBuf& peer = *cards[i];
        cud(cuStreamWaitValue32(stream, exchange_flag(b, i, false), seq, CU_STREAM_WAIT_VALUE_EQ), "mixer space");
        ck(cudaMemcpyPeerAsync(input(peer, c), peer.dev, b.xh, b.dev, NANO_PFR * K * sizeof(__half), b.st), "mixer input");
        cud(cuStreamWriteValue32(stream, exchange_flag(peer, c, true), seq, 0), "mixer sent");
    }
    for (int hop = 0; hop < NCARD; ++hop) {
        const int i = (c + NCARD - hop) % NCARD;
        if (i != c) cud(cuStreamWaitValue32(stream, exchange_flag(b, i, true), seq, CU_STREAM_WAIT_VALUE_EQ), "mixer receive");
        mv(b, model.cards[i].L[l].g_out, i == c ? b.xh : input(b, i), b.eh + i * NANO_PFR * NANO_BO, NANO_BO, NANO_PFR, true);
    }
    auto* dest = b.pfr.ag[seq & 1u];
    for (int i = 0; i < NCARD; ++i)
        k_shared_sum<<<(shared_count(i) * N + 255) / 256, 256, 0, b.st>>>(
            b.eh + shared_begin(i) * NANO_BO, i, shared_count(i), dest + shared_begin(i) * N, b.err);
    ck(cudaGetLastError(), "local mixer sum");
    return dest;
}
#endif

// A smaller up GEMM changes cuBLAS accumulation on sm_70. Keep the padded rows inside the current input.
// Only the useful rows reach the activation and down GEMM. The routed expert scratch is dead after combine.
void shared_project(CardBuf& b, const Model& model, int l, int c) {
    const int begin = shared_begin(c), rows = shared_count(c);
#ifndef FNX_SHARED_LT
    constexpr int work = FNX_SHARED_ROWS;
    static_assert(work >= (NANO_PFR + NCARD - 1) / NCARD && work <= NANO_PFR);
    const int start = std::min(begin, NANO_PFR - work);
#endif
    for (int i = 0; i < NCARD; ++i) {
        const LayerW& layer = model.cards[i].L[l];
        const int f = layer.sh_up.n_out;
#ifdef FNX_SHARED_LT
        if ((f != 1344 && f != 1376) || layer.sh_up.n_in != N) throw std::runtime_error("unexpected shared projection");
        const auto& p = *b.shared_up[f == 1376];
        const float one = 1.f, zero = 0.f;
        ckb(cublasLtMatmul(p.handle, p.op, &one, b.dense.at(&layer.sh_up), p.a, (const __half*) b.xq + begin * N, p.b,
                           &zero, b.h, p.c, b.h, p.c, &p.algo, b.wh, b.wh_n * sizeof(__half), b.st), "shared projection");
        nano_act_qhalf(b.h, b.hq, f, rows, b.st);
#else
        mv(b, layer.sh_up, (const __half*) b.xq + start * N, b.h, f, work, true);
        nano_act_qhalf(b.h + (begin - start) * f, b.hq, f, rows, b.st);
#endif
        mv(b, layer.sh_dn, b.hq, b.eh + i * NANO_PFR * NANO_BO, NANO_BO, rows, true);
    }
}

// Finishing the latent sum proves every card is done with the routed partials. Reuse that allocation
// through the next residual read. The two chunks have distinct tables, flags and storage.
void shared_gather(CardBuf& b, CardBuf& next, int c) {
    auto& r = b.pfr;
    if (r.seq == UINT32_MAX) throw std::runtime_error("shared gather: sequence exhausted");
    const unsigned seq = ++r.seq;
    ck(cudaEventRecord(b.fork, b.st), "shared sum ready");
    ck(cudaStreamWaitEvent(r.stream, b.fork, 0), "shared sum wait");
    for (int h = 0; h < NCARD - 1; ++h) {
        const int part = (c + NCARD - h) % NCARD, off = shared_begin(part) * N;
        ck(cudaMemcpyPeerAsync((__half*) next.grp.part + off, next.dev, (const __half*) b.grp.part + off, b.dev,
                               shared_count(part) * N * sizeof(__half), r.stream), "shared gather");
        const int flag = (seq & 1u) * PF_RING_STEPS + h;
        cud(cuStreamWriteValue32((CUstream) r.stream, (CUdeviceptr) (r.nflags + flag), seq, 0), "shared signal");
        cud(cuStreamWaitValue32((CUstream) r.stream, (CUdeviceptr) (r.flags + flag), seq, CU_STREAM_WAIT_VALUE_GEQ), "shared wait");
    }
    ck(cudaEventRecord(b.join, r.stream), "shared gather ready");
}
#endif
