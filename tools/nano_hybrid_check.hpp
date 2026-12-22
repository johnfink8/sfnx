#pragma once

namespace fnx {
// Reuse the same graph width for a long lane, a mixed batch and another
// long lane. A stale page table can pass a test that checks only winners.
inline void check_hybrid(Engine& e, const Mtp& mtp, const std::vector<int>& ref) {
    if (!nano_hybrid() || e.cbp_.empty() || ref.size() <= 128 || e.max_ctx() < 40000)
        throw std::runtime_error("check_hybrid needs hybrid attention, mixed prompt streams, 40000 context and a prompt");
    e.mtp_attach(mtp);
    const int other = e.add_lane();
    e.use_lane(other);
    e.prefill({ref.begin(), ref.begin() + 128}, ref[128]);
    auto short_state = e.save_state(false);
    e.use_lane(0);
    std::vector<int> prefix(32767);
    for (size_t i = 0; i < prefix.size(); ++i) prefix[i] = ref[i % ref.size()];
    e.prefill(prefix, ref.front());
    auto saved = e.save_state(true);
    auto rewind = e.save_state(false);
    int pages = e.free_pages();
    std::vector<std::vector<float>> expected;
    for (int mode : {0, 1, 2, 3}) {
        e.use_lane(other);
        e.load_state(*short_state);
        e.use_lane(0);
        if (mode == 3) {
            // Follow the server read through a short-budget first segment.
            // The next segment can catch up one pass at a time.
            e.reset();
            Session session(e, 3, 15, {2});
            GenStats st;
            std::vector<int> prompt(prefix.begin(), prefix.begin() + 8193);
            session.read(prompt, st, {}, {}, 1);
            if (!e.lanes_[0].replica.pages[0].empty()) throw std::runtime_error("check_hybrid: copied a short reply");
            prompt = prefix;
            prompt.push_back(ref.front());
            std::shared_ptr<Engine::SeqState> early;
            session.read(prompt, st, [&](int done, int) {
                if (done == 20480) early = e.save_state(false);
            }, {}, 4096);
            if (!early || st.reused != 8192 || e.lanes_[0].replica.valid < 20480 || e.lanes_[0].replica.valid > e.pos())
                throw std::runtime_error("check_hybrid: did not stage the committed prefix");
            // Rewinding into staged pages before the first decode leaves
            // no bytes to copy but still requires fresh device tables.
            e.load_state(*early);
            e.plan_attention(0, 4096);
            e.verify_rows({0}, {3}, {ref.begin(), ref.begin() + 3});
            if (!e.last_row_attention || !e.lanes_[0].replica.tables_ready) throw std::runtime_error("check_hybrid: missing replica tables");
            auto staged = e.last_logits(3);
            e.commit_rows({1});
            e.load_state(*early);
            e.plan_attention(0, 0);
            e.verify_rows({0}, {3}, {ref.begin(), ref.begin() + 3});
            auto owner = e.last_logits(3);
            if (staged.size() != owner.size() || std::memcmp(staged.data(), owner.data(), staged.size() * sizeof(float)))
                throw std::runtime_error("check_hybrid: staged rewind differs");
            e.commit_rows({1});
            e.load_state(*early);
            e.prefill_for_reply({prefix.begin() + e.pos(), prefix.end()}, ref.front(), (int) prompt.size(), 4096);
        } else if (mode == 2) e.load_state(*rewind);
        else if (mode == 1) e.load_state(*saved);
        e.plan_attention(0, mode ? 4096 : 1);
        size_t read = 0;
        for (int t : {3, 4, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 16}) {
            for (int mixed : {0, 1, 0}) {
                const std::vector<int> lanes = mixed ? std::vector<int>{other, 0} : std::vector<int>{0};
                const std::vector<int> counts = mixed ? std::vector<int>{1, t - 1} : std::vector<int>{t};
                e.verify_rows(lanes, counts, {ref.begin(), ref.begin() + t});
                auto logits = e.last_logits(t);
                if (!mode) expected.push_back(std::move(logits));
                else if (expected.at(read).size() != logits.size() ||
                         std::memcmp(expected[read].data(), logits.data(), logits.size() * sizeof(float)))
                    throw std::runtime_error("check_hybrid: logits differ at window " + std::to_string(read));
                if (e.last_row_attention != (mode && !mixed && t >= 3 && t <= 12))
                    throw std::runtime_error("check_hybrid: wrong attention plan");
                e.commit_rows(mixed ? std::vector<int>{1, 1} : std::vector<int>{t - 1});
                ++read;
            }
        }
    }
    e.use_lane(other);
    e.load_state(*short_state);
    e.use_lane(0);
    e.load_state(*saved);
    if (e.free_pages() != pages) throw std::runtime_error("check_hybrid: leaked pages");
    std::printf("check_hybrid: %zu windows matched three times, including mixed batches, restores and staged prefill\n", expected.size());

    // Start each lane on different pages, then change lane order and
    // segment lengths without changing the captured graph width.
    while (e.lanes() < 6) e.add_lane();
    std::vector<std::shared_ptr<Engine::SeqState>> states;
    for (int i = 0; i < 6; ++i) {
        e.use_lane(i);
        e.load_state(*saved);
        if (i) e.prefill({ref.begin() + i, ref.begin() + 2 * i + 1}, ref[2 * i + 1]);
        states.push_back(e.save_state(false));
    }
    const int before = e.free_pages();
    expected.clear();
    for (int mode : {0, 1, 2}) {
        for (int i = 0; i < 6; ++i) {
            e.use_lane(i);
            e.load_state(*states[i]);
            e.plan_attention(i, mode ? 4096 : 0);
        }
        size_t read = 0;
        for (int t = 3; t <= MAXT; ++t) {
            for (int n : {2, std::min(6, t), std::min(3, t)}) {
                std::vector<int> ids, counts(n, 1), keep;
                for (int i = 0; i < n; ++i) ids.push_back((t + n + 5 * i) % 6);
                for (int r = n; r < t; ++r) ++counts[(t + r) % n];
                for (int c : counts) keep.push_back(std::max(1, c - 1));
                if (mode == 2 && n == 2) e.drop_replica(ids.back());
                e.verify_rows(ids, counts, {ref.begin() + t, ref.begin() + 2 * t});
                if (e.last_row_attention != (mode != 0)) throw std::runtime_error("check_hybrid: wrong joint plan");
                auto logits = e.last_logits(t);
                if (!mode) expected.push_back(std::move(logits));
                else if (expected.at(read).size() != logits.size() ||
                         std::memcmp(expected[read].data(), logits.data(), logits.size() * sizeof(float)))
                    throw std::runtime_error("check_hybrid: joint logits differ at window " + std::to_string(read));
                e.commit_rows(keep);
                ++read;
            }
        }
    }
    e.drop_replica();
    for (int i = 0; i < 6; ++i) {
        e.use_lane(i);
        e.load_state(*states[i]);
    }
    if (e.free_pages() != before) throw std::runtime_error("check_hybrid: leaked joint pages");
    std::printf("check_hybrid: %zu joint windows matched twice, including lane changes and eviction\n", expected.size());
}
} // namespace fnx
