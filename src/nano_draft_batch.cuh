// Included in nano_engine.cu. A separate graph per row count, with the positions and page tables supplied as data.
std::vector<int> Engine::draft_batch(const std::vector<DraftRow>& rows, bool from_main, DraftCandidates* candidates) {
    const int T = (int) rows.size(), slot = MAXT + T;
    if (!mtp_ || !cb_[0]->mtp_rows || T < 1 || T > MAXT) throw std::runtime_error("draft_batch: missing storage or bad row count");
    for (int t = 0; t < T; ++t) {
        const auto& r = rows[t];
        if (r.lane < 0 || r.lane >= lanes() || r.pos < 0 || r.pos >= max_ctx_ || r.pos >= lane_pages(r.lane) * NANO_PP ||
            r.source < 0 || r.source >= MAXT || r.token >= IMAGE_TOK)
            throw std::runtime_error("draft_batch: invalid row");
        for (int i = 0; i < t; ++i)
            if (rows[i].lane == r.lane && rows[i].pos == r.pos) throw std::runtime_error("draft_batch: duplicate cell");
        h_.mtp_ctl[2 + t] = r.pos;
        embed_token(r.token, r.pos + 1, h_.mtp_emb + (size_t) t * N);
    }
    h_.mtp_ctl[0] = 0;
    h_.mtp_ctl[1] = (int) ring_tag();
    if (!cb_[0]->mtp_graphs[slot].exec) {
        for (CardBuf* b : cb_) {
            ck(cudaSetDevice(b->dev), "set");
            ck(cudaStreamBeginCapture(b->st, cudaStreamCaptureModeRelaxed), "begin draft batch");
        }
        mtp_enqueue(T, true);
        for (CardBuf* b : cb_) {
            ck(cudaSetDevice(b->dev), "set");
            cudaGraph_t graph;
            ck(cudaStreamEndCapture(b->st, &graph), "end draft batch");
            install_graph(b->mtp_graphs[slot], graph, {T});
        }
    }
    on_cards([&](int c) {
        CardBuf& b = *cb_[c];
        for (int t = 0; t < T; ++t) {
            b.host_mtp_rows[t] = b.mtp_ctl + 2 + t;
            b.host_mtp_rows[MAXT + t] = b.lanes[rows[t].lane].pt;
        }
        for (int t = 0, end; t < T; t = end) {
            end = t + 1;
            while (end < T && rows[end].source == rows[t].source + end - t) ++end;
            ck(cudaMemcpyAsync(b.mtp_src + (size_t) t * N, draft_src(b, from_main) + (size_t) rows[t].source * N,
                               (size_t) (end - t) * N * sizeof(float), cudaMemcpyDeviceToDevice, b.st), "draft batch source");
        }
        ck(cudaMemcpyAsync(b.mtp_emb, h_.mtp_emb, (size_t) T * N * sizeof(float), cudaMemcpyHostToDevice, b.st), "draft batch embeddings");
        ck(cudaMemcpyAsync(b.mtp_ctl, h_.mtp_ctl, (2 + T) * sizeof(int), cudaMemcpyHostToDevice, b.st), "draft batch positions");
        ck(cudaMemcpyAsync(b.mtp_rows, b.host_mtp_rows, 2 * MAXT * sizeof(const int*), cudaMemcpyHostToDevice, b.st), "draft batch pages");
        ck(cudaGraphLaunch(b.mtp_graphs[slot].exec, b.st), "draft batch graph");
        if (candidates) {
            const auto& mc = mtp_->cards[c];
            fnx::top_tokens(b.mtp_logits, mc.dv1 - mc.dv0, T, mc.dv0, b.mtp_zero, b.mtp_zero, b.mtp_zero, 0,
                            b.mtp_pen_par, b.mtp_tk_v, b.mtp_tk_i, b.err, b.mtp_part_v, b.mtp_part_i, b.st);
            const size_t offset = c * MAXT * TOPK_N;
            ck(cudaMemcpyAsync(h_.mtp_tk_v + offset, b.mtp_tk_v, T * TOPK_N * sizeof(float), cudaMemcpyDeviceToHost, b.st),
               "draft batch candidate scores");
            ck(cudaMemcpyAsync(h_.mtp_tk_i + offset, b.mtp_tk_i, T * TOPK_N * sizeof(int), cudaMemcpyDeviceToHost, b.st),
               "draft batch candidate ids");
        }
        ck(cudaMemcpyAsync(h_.bv + c * MAXT, b.mtp_bv, T * sizeof(float), cudaMemcpyDeviceToHost, b.st), "draft batch scores");
        ck(cudaMemcpyAsync(h_.bi + c * MAXT, b.mtp_bi, T * sizeof(int), cudaMemcpyDeviceToHost, b.st), "draft batch ids");
        ck(cudaMemcpyAsync(h_.err + c, b.err, sizeof(unsigned), cudaMemcpyDeviceToHost, b.st), "draft batch errors");
    });
    unsigned err = 0;
    for (CardBuf* b : cb_) {
        ck(cudaSetDevice(b->dev), "set");
        ck(cudaStreamSynchronize(b->st), "draft batch sync");
    }
    for (int c = 0; c < NCARD; ++c) err |= h_.err[c];
    if (const char* why = window_error(err, true)) throw std::runtime_error(std::string("draft batch: ") + why);
    std::vector<int> result(T);
    for (int t = 0; t < T; ++t) {
        int best = t;
        for (int c = 1; c < NCARD; ++c)
            if (h_.bv[c * MAXT + t] > h_.bv[best]) best = c * MAXT + t;
        result[t] = mtp_->vocab.at(h_.bi[best]);
    }
    if (candidates) {
        candidates->resize(T);
        for (int t = 0; t < T; ++t) {
            auto& row = (*candidates)[t];
            row.clear();
            row.reserve(NCARD * TOPK_N);
            for (int c = 0; c < NCARD; ++c) {
                const int offset = (c * MAXT + t) * TOPK_N;
                for (int k = offset; k < offset + TOPK_N; ++k)
                    row.emplace_back(h_.mtp_tk_v[k], mtp_->vocab.at(h_.mtp_tk_i[k]));
            }
            std::sort(row.begin(), row.end(), [](const auto& a, const auto& b) {
                return a.first > b.first || (a.first == b.first && a.second < b.second);
            });
            row.resize(TOPK_N);
        }
    }
    if (from_main)
        for (const auto& r : rows)
            if (r.pos + 1 == lane_pos(r.lane)) lanes_[r.lane].draft_after = r.token;
    return result;
}
