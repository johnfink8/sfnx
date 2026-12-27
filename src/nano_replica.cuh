// Included inside fnx in nano_engine.cu. Canonical pages never move. A spare
// page per other card stores its three slots; the draft slot stays local.
#ifdef FNX_ATTENTION_COSTS
#include "nano_attention_plan.hpp"
#endif

namespace {
// Every card writes all current K/V rows. Only its assigned queries go
// through the index, attention and output projection. The ring sees one
// nonzero contributor per row with the original three fp16 rounds.
void row_mqa(CardBuf& b, const LayerW& L, int slot, int card, int T, float eps) {
    int first = nano::run_lo(T, NCARD, card), count = nano::run_lo(T, NCARD, card + 1) - first;
    if (count < 1 || count > 6 || !L.a_q.s.q) throw std::runtime_error("invalid replica window");
    const int hop = (card + NCARD - slot % NCARD) % NCARD;
    const auto rows = b.lane_rows[T];
    const LaneRows all{rows, rows + (1 + hop) * MAXT};
    const LaneRows queries{all.pos + first, all.pt + first};
    slot = nano_storage_slot(slot);
    mv(b, L.a_kv, b.xq, b.akv, NANO_KV_ROWS, T);
    nano_kv_store(b.akv, NANO_KV_ROWS, (uint16_t*) b.pool, slot, b.row_pos, nullptr, all, L.idx_kn_w, L.idx_kn_b, eps, T, b.st);
    const int cols = L.a_q.n_out;
    mv(b, L.a_q, (const uint8_t*) b.xq + first * q8_1_bytes(N), b.aq, cols, count);
    const float* x = b.x + first * N;
    nano_ln_q8(x, L.idx_qn_w, L.idx_qn_b, b.ilq, N, count, eps, b.st);
    mv(b, L.idx_qb, b.ilq, b.iq, nano::IDX_H * nano::IDX_D, count);
    mv32(b, L.idx_proj, x, b.iw, nano::IDX_H, count);
    nano_idx_select(b.iq, b.iw, (const uint16_t*) b.pool, slot, b.row_pos + first, nullptr, queries, b.iscore,
                    b.iscore_w, b.isel, count, b.st, {}, b.apart);
    nano_attn(b.aq, cols, nano::NQH, (const uint16_t*) b.pool, slot, b.row_pos + first, nullptr, queries,
              b.isel, b.apart, b.att, count, b.st, b.attq);
    k_mqa_sum<<<grid_for(T * N), 256, 0, b.st>>>(nullptr, b.bo, T, NANO_BO, false, 0, b.err);
    if (NCARD == 2 && count > 4) {
        // Two cards' fused output covers up to four rows; a wider row share projects in slices.
        const uint8_t* q = static_cast<const uint8_t*>(b.attq);
        for (int i = 0; i < NCARD; ++i) {
            mv(b, L.a_out[i], q, b.parts + (size_t) i * count * N, N, count);
            q += (size_t) count * q8_1_bytes(L.a_out[i].n_in);
        }
        k_mqa_sum<<<grid_for(count * N), 256, 0, b.st>>>(b.parts, b.bo + first * NANO_BO, count, NANO_BO, false, card, b.err);
    } else
        nano_mqa_out(L, b.attq, b.bo + first * NANO_BO, count, NANO_BO, card, b.err, b.st);
}
} // namespace

void Engine::drop_replica(int lane) {
    const size_t before = free_pages_.size();
    for (int i = 0; i < (int) lanes_.size(); ++i) {
        if (lane >= 0 && lane != i) continue;
        auto& replica = lanes_[i].replica;
        for (const auto& v : replica.pages) free_pages_.insert(free_pages_.end(), v.begin(), v.end());
        replica = {};
    }
    if (before != free_pages_.size()) std::sort(free_pages_.begin(), free_pages_.end(), std::greater<int>());
}

void Engine::plan_attention(int lane, int budget) {
    if (!hybrid_) return;
    auto& L = lanes_.at(lane);
    if (budget < 0) throw std::runtime_error("negative decode budget");
    const int pos = lane_pos(lane);
    L.attention_end = pos + std::min(budget, max_ctx_ - pos);
}

bool Engine::use_replica(const std::vector<int>& lanes, int rows) const {
    if (!hybrid_) return false;
#ifdef FNX_ATTENTION_COSTS
    int extra = 0, missing = 0, shortest = max_ctx_, remaining = max_ctx_;
    for (int lane : lanes) {
        const auto& L = lanes_[lane];
        const int pos = lane_pos(lane);
        shortest = std::min(shortest, pos);
        remaining = std::min(remaining, L.attention_end - pos);
        missing += pos - L.replica.valid;
        extra += 2 * std::max(0, (pos + rows) / NANO_PP + 1 - (int) L.replica.pages[0].size());
    }
    // The pool reports other replicas as reclaimable. Do not start
    // evicting them unless the whole window can use the new layout.
    int available = (int) free_pages_.size();
    const int need = extra + 3 * (int) lanes.size();
    if (need > available) {
        for (int i = 0; i < (int) lanes_.size(); ++i)
            if (std::find(lanes.begin(), lanes.end(), i) == lanes.end())
                available += 2 * (int) lanes_[i].replica.pages[0].size();
        if (need > available) return false;
    }
    return nano_joint_replica((int) lanes.size(), shortest, rows, remaining, missing,
                              cb_[0]->batch_graphs[MAXT + rows].exec != nullptr);
#else
    return false;
#endif
}

void Engine::prepare_replicas(const std::vector<int>& lanes, const std::vector<int>& counts) {
    int need = 3 * (int) lanes.size();
    for (size_t i = 0; i < lanes.size(); ++i) {
        const auto& L = lanes_[lanes[i]];
        need += 2 * std::max(0, (L.pos + counts[i]) / NANO_PP + 1 - (int) L.replica.pages[0].size());
    }
    for (int i = 0; need > (int) free_pages_.size() && i < (int) lanes_.size(); ++i)
        if (std::find(lanes.begin(), lanes.end(), i) == lanes.end()) drop_replica(i);
    if (need > (int) free_pages_.size()) throw std::logic_error("replica reservation changed during verification");
    for (size_t i = 0; i < lanes.size(); ++i) prepare_replica(lanes[i], counts[i]);
}

void Engine::prepare_replica(int lane, int rows) {
    auto& L = lanes_[lane];
    auto& replica = L.replica;
    const int need = (L.pos + rows) / NANO_PP + 1;
    const int had = (int) replica.pages[0].size();
    if (replica.tables_ready && had >= need && L.pos == replica.valid) return;
    auto start = std::chrono::steady_clock::now();
    for (auto& v : replica.pages)
        while ((int) v.size() < need) {
            v.push_back(free_pages_.back());
            free_pages_.pop_back();
        }
    for (int c = 0; c < NCARD; ++c) {
        CardBuf& b = *cb_[c];
        ck(cudaSetDevice(b.dev), "replica card");
        for (int k = 0; k < 2; ++k) {
            const auto& v = replica.pages[k];
            ck(cudaMemcpyAsync(b.lanes[lane].replica[k], v.data(), need * sizeof(int), cudaMemcpyHostToDevice, b.st), "replica table");
        }
    }
    copy_replica(lane, L.pos);
    const int copied = L.pos - replica.valid;
    finish_replica(lane, L.pos);
    replica.tables_ready = true;
    double ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now()-start).count();
    replica_ms += ms;
    if (copied > 256)
        std::fprintf(stderr, "replica lane %d copied %d positions in %.3f ms\n", lane, copied, ms);
}

void Engine::copy_replica(int lane, int positions) {
    const auto& L = lanes_[lane];
    const auto& replica = L.replica;
    // Whole runs of pages go through the copy engines. The unused draft
    // slot and the uncommitted tail of a copied page are never read.
    for (int hop = 1; hop < NCARD; ++hop) {
        const auto& dst = replica.pages[hop - 1];
        const int end = (positions + NANO_PP - 1) / NANO_PP;
        for (int lo = replica.valid / NANO_PP; lo < end;) {
            int hi = lo + 1;
            while (hi < end && L.pages[hi] == L.pages[lo] + hi - lo && dst[hi] == dst[lo] + hi - lo) ++hi;
            for (int c = 0; c < NCARD; ++c) {
                CardBuf &b = *cb_[c], &peer = *cb_[(c + hop) % NCARD];
                ck(cudaSetDevice(b.dev), "copy card");
                ck(cudaMemcpyPeerAsync(peer.pool + dst[lo] * nano_page(), peer.dev, b.pool + L.pages[lo] * nano_page(),
                                       b.dev, (hi - lo) * nano_page() * sizeof(__half), b.st), "replica copy");
            }
            lo = hi;
        }
    }
}

void Engine::finish_replica(int lane, int end) {
    for (auto* b : cb_) {
        ck(cudaSetDevice(b->dev), "replica wait");
        ck(cudaStreamSynchronize(b->st), "replica copy");
    }
    lanes_[lane].replica.valid = end;
}

// Charge only free pages and this lane's own reservation.
int Engine::prefill_replica(int prompt, int budget, int rows) {
#ifdef FNX_ATTENTION_COSTS
    if (!hybrid_ || !budget) return 0;
    auto& replica = lanes_[cur_].replica;
    const int end = nano_stage_pages(pos_, rows, replica.valid, prompt, budget,
                                     cb_[0]->batch_graphs[MAXT + 3].exec != nullptr,
                                     (int) free_pages_.size() + 2 * (int) replica.pages[0].size() + (int) lanes_[cur_].pages.size());
    if (!end) return 0;
    replica.tables_ready = false;
    // Take high pages in ascending runs so prompt pages stay contiguous.
    for (auto& v : replica.pages) {
        const int count = end - (int) v.size();
        if (count <= 0) continue;
        auto first = free_pages_.begin();
        v.insert(v.end(), std::make_reverse_iterator(first + count), std::make_reverse_iterator(first));
        free_pages_.erase(first, first + count);
    }
    copy_replica(cur_, end * NANO_PP);
    return end * NANO_PP;
#else
    return 0;
#endif
}
