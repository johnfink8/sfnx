// Included in nano_engine.cu. The two chunks have their own flags and
// staging. Full prompt chunks run the expert GEMMs on the main stream,
// so compact indices can borrow grp.h16 between those calls.
static_assert(NCARD == 3 && NANO_PFR == 2048 && MAXT == 16);
constexpr int EXCHANGE_FLAGS = 2 * NCARD;

template<bool Pack>
__global__ void k_index_wire(int* positions, uint16_t* wire, int count) {
    for (int i = blockIdx.x * blockDim.x + threadIdx.x; i < count; i += blockDim.x * gridDim.x) {
        if constexpr (Pack) wire[i] = (uint16_t) positions[i];
        else positions[i] = wire[i];
    }
}

void index_peer_init(CardBuf& b, int ffs) {
    if (TOPK * ffs < nano::IDX_TOP) throw std::runtime_error("index exchange exceeds expert scratch");
    // Load before any device can queue a peer wait under lazy module loading.
    cudaFuncAttributes attr;
    ck(cudaFuncGetAttributes(&attr, k_index_wire<true>), "load index pack");
    ck(cudaFuncGetAttributes(&attr, k_index_wire<false>), "load index unpack");
    ck(cudaMemset(b.pfr.flags + 2 * PF_RING_STEPS, 0, EXCHANGE_FLAGS * sizeof(unsigned)), "clear index flags");
}

CUdeviceptr exchange_flag(CardBuf& b, int sender, bool sent) {
    return (CUdeviceptr) (b.pfr.flags + 2 * PF_RING_STEPS + (sent ? NCARD : 0) + sender);
}

// The next ring sequence identifies this exchange. Each receiver grants
// space after its previous reads. The sender acknowledges after the
// copy. Neither flag can advance until its peer consumes it.
void exchange_ready(const std::vector<CardBuf*>& cards, int c) {
    CardBuf& b = *cards[c];
    if (b.pfr.seq == UINT32_MAX) throw std::runtime_error("peer exchange sequence exhausted");
    for (int i = 0; i < NCARD; ++i)
        if (i != c)
            cud(cuStreamWriteValue32((CUstream) b.st, exchange_flag(*cards[i], c, false), b.pfr.seq + 1, 0), "peer space");
}

void index_exchange(const std::vector<CardBuf*>& cards, int c, int nq, int slot, bool narrow) {
    CardBuf& b = *cards[c];
    const auto st = b.st, tx = b.st2;
    const unsigned seq = b.pfr.seq + 1;
    constexpr int K = nano::IDX_TOP;
    const int begin = index_begin(c), rows = index_begin(c + 1) - begin;
    auto wire = [&](CardBuf& t) { return narrow ? (char*) t.grp.h16 : (char*) t.isel; };
    const int bytes = K * (narrow ? sizeof(uint16_t) : sizeof(int));
    if (narrow) {
        k_index_wire<true><<<512, 256, 0, st>>>(b.isel + begin * K, (uint16_t*) b.grp.h16 + begin * K, rows * K);
        ck(cudaGetLastError(), "pack index positions");
    }
    ck(cudaEventRecord(b.fork, st), "index ready");
    ck(cudaStreamWaitEvent(tx, b.fork, 0), "index copy wait");
    auto attend = [&](int lo, int count) {
        const int pitch = nq * HD;
        nano_attn_pf(b.aq + lo * pitch, pitch, nq, (const uint16_t*) b.pool, slot, b.pf_ctl + 2 * (lo / MAXT), b.pt,
                     b.isel + lo * K, b.att + lo * pitch, count, st);
    };
    attend(begin, rows);
    for (int hop = 1; hop < NCARD; ++hop) {
        const int i = (c + hop) % NCARD;
        CardBuf& dst = *cards[i];
        cud(cuStreamWaitValue32((CUstream) tx, exchange_flag(b, i, false), seq, CU_STREAM_WAIT_VALUE_EQ), "index space wait");
        ck(cudaMemcpyPeerAsync(wire(dst) + begin * bytes, dst.dev, wire(b) + begin * bytes, b.dev, rows * bytes, tx), "send index");
        cud(cuStreamWriteValue32((CUstream) tx, exchange_flag(dst, c, true), seq, 0), "index sent");
    }
    for (int hop = 1; hop < NCARD; ++hop) {
        const int i = (c + NCARD - hop) % NCARD;
        const int lo = index_begin(i), count = index_begin(i + 1) - lo;
        cud(cuStreamWaitValue32((CUstream) st, exchange_flag(b, i, true), seq, CU_STREAM_WAIT_VALUE_EQ), "index receive");
        if (narrow) {
            k_index_wire<false><<<512, 256, 0, st>>>(b.isel + lo * K, (uint16_t*) b.grp.h16 + lo * K, count * K);
            ck(cudaGetLastError(), "unpack index positions");
        }
        attend(lo, count);
    }
    ck(cudaEventRecord(b.join, tx), "index release");
    ck(cudaStreamWaitEvent(st, b.join, 0), "index scratch free");
}

#ifdef FNX_ATTENTION_ROWS
// The index owners already have the selected positions. Attend on the same
// rows, then send only the quantized inputs for each peer's output projection.
void attention_rows(const std::vector<CardBuf*>& cards, const Model& model, int layer, int c, int slot) {
    static_assert(NCARD == 3 && nano::NQH == 16 && HD == 256 && NANO_PFR == 2048);
    constexpr int pitch = nano::NQH * HD, max_width = 6 * HD;
    static_assert(FNX_ATTENTION_ROWS == 864 && 2 * 8 * GDP_PREP >= max_width + pitch);
    constexpr int pad = FNX_ATTENTION_ROWS - index_begin(1);
    static_assert(pad >= 0 && FNX_ATTENTION_ROWS <= NANO_PFR);
    const int begin = index_begin(c), rows = index_begin(c + 1) - begin;
    CardBuf& b = *cards[c];
    if (!stage_enabled(HC_HALF, NANO_PFR) || (size_t) (rows + pad) * pitch > (size_t) NANO_PFR * gdp_gin(model.cards[c].ngh))
        throw std::runtime_error("attention query staging");
    // A smaller six-head GEMM changes cuBLAS summation. At the end of
    // the chunk, pad on the left to stay within the input allocation.
    float* q = b.gin + pad * pitch;
    for (const CardW& w : model.cards) {
        const int work = w.nq == 6 ? FNX_ATTENTION_ROWS : rows;
        const int start = std::min(begin, NANO_PFR - work);
        mv(b, w.L[layer].a_q, (const __half*) b.xq + start * N, q - (begin - start) * pitch + w.q0 * HD, pitch, work, true);
    }

    // No recurrence runs in an attention layer. A receiver grants its
    // incoming slice before selection, after the last use of its prep buffer.
    auto input = [](CardBuf& dst) { return (__half*) dst.gdp_prep; };
    __half* packed = input(b) + NANO_PFR * max_width;
    nano_attn_rows(q, (const uint16_t*) b.pool, slot, b.pf_ctl + 2 * (begin / MAXT), b.pt,
                   b.isel + begin * nano::IDX_TOP, packed, rows, b.st);
    const auto stream = (CUstream) b.st;
    const unsigned seq = b.pfr.seq + 1;
    for (int hop = 1; hop <= NCARD; ++hop) {
        const int i = (c + hop) % NCARD;
        const CardW& w = model.cards[i];
        CardBuf& dst = *cards[i];
        if (i != c) cud(cuStreamWaitValue32(stream, exchange_flag(b, i, false), seq, CU_STREAM_WAIT_VALUE_EQ), "attention space");
        ck(cudaMemcpyPeerAsync(input(dst) + begin * w.nq * HD, dst.dev, packed + w.q0 * HD * rows, b.dev,
                               rows * w.nq * HD * sizeof(__half), b.st), "attention output");
        if (i != c) cud(cuStreamWriteValue32(stream, exchange_flag(dst, c, true), seq, 0), "attention sent");
    }
    for (int i = 0; i < NCARD; ++i)
        if (i != c) cud(cuStreamWaitValue32(stream, exchange_flag(b, i, true), seq, CU_STREAM_WAIT_VALUE_EQ), "attention receive");
    mv(b, model.cards[c].L[layer].a_out[0], input(b), b.bo, NANO_BO, NANO_PFR, true);
}
#endif
