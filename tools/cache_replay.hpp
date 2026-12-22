// One solo conversation, recorded at the engine boundary. Force the recorded reply in windows so an
// earlier logit difference never changes the next prompt or which tokens the lane actually holds.
#pragma once

namespace fnx {
inline void cache_replay(Engine& e, const char* path, int vocab, int policy, int step, Lgr* result) {
    std::ifstream file(path);
    if (!file) throw std::runtime_error(std::string("cannot open replay: ") + path);
    e.reset();
    Session session(e, 3, 15, {2}, 3, (size_t) 64 << 30);
    session.prompt_checkpoint = policy;
    session.checkpoint_step = step;
    int turn = 0, lane = -1;
    std::string line;
    while (std::getline(file, line)) {
        std::istringstream in(line);
        ReadHints hints;
        std::string version;
        int slot, n, m;
        if (!(in >> version >> slot >> hints.cache >> hints.keep >> n >> m) || version != "solo1" ||
            slot < 0 || (turn && lane != slot) || n < 1 || m < 1 || n > e.max_ctx() - m)
            throw std::runtime_error("replay: invalid header, context too small or slot changed at turn " + std::to_string(turn + 1));
        lane = slot;
        std::vector<int> p(n), out(m);
        for (auto* v : {&p, &out})
            for (int& x : *v)
                if (!(in >> x) || x < 0 || x >= vocab) throw std::runtime_error("replay: missing or invalid token");
        if (!(in >> std::ws).eof()) throw std::runtime_error("replay: extra data");
        GenStats st;
        session.read(p, st, {}, hints);
        const auto& h = e.history();
        if (h.size() != p.size() - 1 || !std::equal(h.begin(), h.end(), p.begin()))
            throw std::runtime_error("replay: wrong history after read");
        const auto start = std::chrono::steady_clock::now();
        int first = -1;
        for (int j = 0; j < m;) {
            const int rows = std::min(MAXT, m - j);
            std::vector<int> w{j ? out[j - 1] : p.back()};
            w.insert(w.end(), out.begin() + j, out.begin() + j + rows - 1);
            const int pos = e.pos();
            auto predictions = e.window(w);
            if (!j) first = predictions.front();
            if (result) {
                const auto logits = e.last_logits(rows);
                std::vector<int> idx(vocab);
                for (int r = 0; r < rows; ++r) {
                    const float* row = logits.data() + (size_t) r * vocab;
                    const float mx = *std::max_element(row, row + vocab);
                    double sum = 0;
                    for (int i = 0; i < vocab; ++i) sum += std::exp((double) row[i] - mx);
                    if (!std::isfinite(sum)) throw std::runtime_error("replay: non-finite logits");
                    std::iota(idx.begin(), idx.end(), 0);
                    std::partial_sort(idx.begin(), idx.begin() + 64, idx.end(),
                                      [&](int a, int b) { return row[a] > row[b] || (row[a] == row[b] && a < b); });
                    Lgr::Step sample{out[j + r], (float) (mx + std::log(sum)), {}, {}};
                    for (int i = 0; i < 64; ++i) {
                        sample.id.push_back(idx[i]);
                        sample.v.push_back(row[idx[i]]);
                    }
                    result->steps.push_back(std::move(sample));
                }
            }
            j += rows;
            e.draft(rows, true, 0, std::vector<int>(out.begin() + j - rows, out.begin() + j), pos);
        }
        const auto& held = e.history();
        if (held.size() != p.size() + out.size() - 1 || !std::equal(p.begin(), p.end(), held.begin()) ||
            !std::equal(out.begin(), out.end() - 1, held.begin() + n))
            throw std::runtime_error("replay: wrong history after reply");
        const double reply_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - start).count();
        const CacheStats cache = session.cache_stats();
        std::printf("replay policy=%d step=%d turn=%d prompt=%d matched=%d reused=%d reread=%d ms=%.3f saved=%d save_ms=%.3f restore_ms=%.3f bytes=%zu first=%d forced_ms=%.3f\n",
                    policy, step, ++turn, n, st.matched, st.reused, st.matched - st.reused, st.prompt_ms,
                    st.saved, st.save_ms, st.restore_ms, cache.bytes, first, reply_ms);
        std::fflush(stdout);
    }
    if (!file.eof() || !turn) throw std::runtime_error("replay: empty or unreadable trace");
}
// Restore the same prompt after generation, on this lane and via a parked copy. The input
// to the first window, its logits and the draft distribution must all survive the rollback.
inline void check_cache(Engine& e, const std::vector<int>& p) {
    if (p.size() < 1024 || p.size() + 32 > (size_t) e.max_ctx())
        throw std::runtime_error("check_cache needs a long prompt and room for 32 tokens");
    auto cache = std::make_shared<ConvCache>();
    cache->budget = (size_t) 1 << 30;
    Session s(e, 3, 15, {2}, 3, cache, 0);
    s.prompt_checkpoint = 1;
    auto probe = [&](Session& session, int reuse, const std::vector<int>& input, const ReadHints& hints = {}) {
        GenStats st;
        session.read(input, st, {}, hints);
        if (st.reused != reuse) throw std::runtime_error("check_cache: reused " + std::to_string(st.reused) + " expected " + std::to_string(reuse));
        const auto out = e.window({input.back()});
        auto logits = e.last_logits(1);
        e.draft(1, true, 0, out, e.pos() - 1, nullptr, true);
        e.window(out);
        return std::make_pair(std::move(logits), e.last_draft_cands);
    };
    const auto ref = probe(s, 0, p);
    const int body = (int) p.size() - 1;
    if (probe(s, body, p) != ref) throw std::runtime_error("check_cache: live rollback differs");
    Session other(e, 3, 15, {2}, 3, cache, e.add_lane());
    other.prompt_checkpoint = 1;
    other.clone_from(s, body, p);
    if (probe(other, body, p) != ref) throw std::runtime_error("check_cache: cloned rollback differs");
    s.park();
    if (probe(s, body, p) != ref) throw std::runtime_error("check_cache: parked rollback differs");
    std::vector<int> q = e.history();
    q.push_back(p.back());
    q.push_back(p.front());
    GenStats st;
    s.read(q, st);
    if (st.reused != (int) q.size() - 2 || st.saved != 1) throw std::runtime_error("check_cache: clean extension");
    // More rewrites than the ordinary checkpoint limit. A moving prompt end must not
    // displace the original message boundary or accumulate an extra state per response.
    const int count = s.cache_stats().checkpoints;
    for (int i = 0; i < 8; ++i) {
        const int pos = e.pos();
        e.window({q.back(), 34});
        q.insert(q.end(), {9, 32, 2});
        GenStats next;
        s.read(q, next);
        if (next.matched != pos + 1 || next.reused != pos || next.saved != 1 || s.cache_stats().checkpoints != count)
            throw std::runtime_error("check_cache: rewritten tool reply at turn " + std::to_string(i));
    }
    cache->budget = 1;
    q.push_back(p.back());
    GenStats last;
    s.read(q, last);
    if (s.cache_stats().bytes) throw std::runtime_error("check_cache: over budget");
    // With no earlier message boundary, changing only the lookahead must force
    // a cold read. Compare both distributions with a fresh lane.
    s.park();
    other.park();
    cache->parked.clear();
    cache->budget = (size_t) 1 << 30;
    std::vector<int> x(1025, 34), y = x;
    y.back() = 35;
    const auto cold = probe(other, 0, y);
    other.park();
    cache->parked.clear();
    const auto original = probe(s, 0, x);
    if (s.checkpoint_within(1024, y) || s.checkpoint_within(1024, x) != 1024)
        throw std::runtime_error("check_cache: clone scan ignored lookahead");
    other.clone_from(s, 1024, x);
    if (probe(other, 0, y) != cold) throw std::runtime_error("check_cache: changed cloned lookahead");
    if (probe(s, 0, y) != cold) throw std::runtime_error("check_cache: changed live lookahead");
    s.park();
    cache->parked.clear();
    if (probe(s, 0, x) != original) throw std::runtime_error("check_cache: cold replay differs");
    cache->parked.clear();
    s.park();
    if (probe(s, 0, y) != cold) throw std::runtime_error("check_cache: changed parked lookahead");

    // A mismatched end should still allow a clone from an earlier boundary.
    other.park();
    s.park();
    cache->parked.clear();
    ReadHints hints;
    hints.keep = 512;
    // Keep the same prefill chunk boundaries in the cold reference.
    const auto segmented = probe(other, 0, y, hints);
    other.park();
    cache->parked.clear();
    GenStats start;
    s.read(x, start, {}, hints);
    if (s.checkpoint_within(1024, y) != 512) throw std::runtime_error("check_cache: earlier clone boundary");
    other.clone_from(s, 1024, y);
    if (probe(other, 512, y) != segmented) throw std::runtime_error("check_cache: earlier cloned replay differs");
    other.park();
    s.park();
    cache->parked.clear();
    probe(s, 0, y);

    // A parked rollback onto an empty lane must save the new end. A parked
    // extension replacing a longer unrelated sequence must leave it alone.
    s.park();
    s.prompt_checkpoint = 2;
    auto branch = y;
    branch.insert(branch.end(), {36, 37});
    GenStats rollback;
    s.read(branch, rollback);
    if (rollback.reused != 1024 || rollback.saved != 1) throw std::runtime_error("check_cache: parked rollback policy");
    s.park();
    GenStats unrelated;
    s.read(std::vector<int>(1030, 38), unrelated);
    branch.push_back(39);
    GenStats extension;
    s.read(branch, extension);
    if (extension.reused != 1026 || extension.saved) throw std::runtime_error("check_cache: parked extension policy");
    s.park();
    cache->parked.clear();
    s.prompt_checkpoint = 1;
    for (const auto* input : {&x, &y}) {
        GenStats fresh;
        s.read(*input, fresh);
        s.park();
    }
    for (const auto* input : {&y, &x}) {
        GenStats hit;
        s.read(*input, hit);
        if (hit.reused != 1024) throw std::runtime_error("check_cache: parked lookahead collision");
        s.park();
    }
    cache->parked.clear();
    // Exercise a real terminal window. Its final draft row must survive a
    // continuation just as if the entire prefix had been read at once.
    GenStats terminal;
    s.read(x, terminal);
    Sampling greedy;
    greedy.temperature = 0;
    int token = -1;
    s.generate(1, greedy, [&](int t) { token = t; }, nullptr, terminal);
    if (token < 0 || e.draft_after() != token) throw std::runtime_error("check_cache: terminal draft missing");
    auto extended = x;
    extended.push_back(token);
    const auto continued = probe(s, 1025, extended);
    s.park();
    cache->parked.clear();
    GenStats again;
    s.read(x, again);
    auto emitted = e.window({x.back()});
    e.draft(1, true, 0, emitted, e.pos() - 1);
    if (probe(s, 1025, extended) != continued) throw std::runtime_error("check_cache: terminal draft replay differs");
    s.park();
    cache->parked.clear();
    if (e.max_ctx() >= 10000) {
        for (int marker : {17, 5}) {
            std::vector<int> system(10000, 18677);
            system[0] = 1;
            system[1] = marker;
            system[9800] = marker + 1;
            system[9801] = 3;
            system.back() = 4;
            GenStats before, edited;
            s.read(system, before);
            system[9600] = 34;
            s.read(system, edited);
            if (edited.matched != 9600 || edited.reused != 8192) throw std::runtime_error("check_cache: Nano system edit");
            s.park();
            cache->parked.clear();
        }
    }
    std::puts("check_cache: live, cloned and parked replay, terminal drafts, rollback, rewrites and eviction ok");
}
}  // namespace fnx
