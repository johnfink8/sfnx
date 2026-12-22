// Hold prompt and decode work fixed. Compare the same windows run after prefill and
// submitted while its streams are busy. Include the next prompt logits and proposals.
#pragma once

namespace fnx {
inline void check_nano_mix(Engine& e, const Mtp& mtp, const std::vector<int>& ref) {
    if (ref.empty() || batch_drafts() != BatchDrafts::mtp || !env_flag("FNX_NANO_MIX"))
        throw std::runtime_error("check_mix needs tokens, batched MTP and FNX_NANO_MIX");
    if (env_int("FNX_BATCH_FIXED", -1) < 1)
        throw std::runtime_error("check_mix needs FNX_BATCH_FIXED >= 1 so timing cannot change the RNG sequence");
    using Clock = std::chrono::steady_clock;
    e.mtp_attach(mtp);
    const auto rows = env_int("FNX_MIX_CHECK_ROWS", 4096);
    if (rows < 256 || rows > 4096) throw std::runtime_error("check_mix needs 256..4096 prompt rows");
    const bool joint = env_flag("FNX_MIX_CHECK_JOINT");
    if (joint && (!nano_hybrid() || e.max_ctx() < 18000 || env_int("FNX_BATCH_FIXED", -1) < 2))
        throw std::runtime_error("joint mix check needs hybrid attention, 18K context and at least two drafts");
    std::vector<int> prompt(rows);
    for (int j = 0; j < rows; ++j) prompt[j] = ref[j % ref.size()];
    std::vector<std::shared_ptr<Engine::SeqState>> saved;
    std::vector<std::vector<int>> inputs;
    std::vector<int> ids;
    for (int i = 0; i < 5; ++i) {
        ids.push_back(e.add_lane());
        e.use_lane(ids.back());
        auto& p = inputs.emplace_back((joint ? 16400 : 1960) + i * 21);
        for (size_t j = 0; j < p.size(); ++j) p[j] = ref[(j + i * 971) % ref.size()];
        e.prefill({p.begin(), p.end() - 1}, p.back());
        saved.push_back(e.save_state(false));
    }
    for (int n : {1, 2, 3, 5}) {
        std::vector<int> expected;
        std::vector<float> reference;
        for (int run = -1; run < 6; ++run) {
            const int windows = 12;
            std::vector<int> stamp;
            std::vector<BatchLane> lanes(n);
            std::vector<BatchLane*> active;
            for (int i = 0; i < n; ++i) {
                e.use_lane(ids[i]);
                e.load_state(*saved[i]);
                // Use the original owner layout as the reference, then
                // verify distributed windows beside a real prompt pass.
                if (joint) e.plan_attention(ids[i], run < 0 ? 0 : 1024);
                Sampling s;
                s.temperature = 1.f;
                s.min_p = .005f;
                lanes[i].start(ids[i], s, std::mt19937_64(1000 + i), inputs[i]);
                active.push_back(&lanes[i]);
            }
            e.use_lane(0);
            e.reset();
            BatchDecoder dec(e, 3, 15, {}, batch_drafts());
            int count = 0, tokens = 0, distributed = 0;
            auto start = Clock::now();
            auto elapsed = [&] { return std::chrono::duration<double, std::milli>(Clock::now() - start).count(); };
            double last = 0, gap = 0;
            auto step = [&] {
                if (count == windows) return false;
                BatchDecoder::fit(active);
                dec.window(active, std::vector<int>(n, INT_MAX), [&](int i, int tok) {
                    stamp.push_back(i);
                    stamp.push_back(tok);
                    ++tokens;
                });
                distributed += e.last_row_attention;
                for (const auto& l : lanes) {
                    stamp.push_back(l.shadow);
                    stamp.push_back((int) l.drafts.size());
                    stamp.insert(stamp.end(), l.drafts.begin(), l.drafts.end());
                    for (const auto& q : l.qs) {
                        stamp.push_back((int) q.ids.size());
                        stamp.insert(stamp.end(), q.ids.begin(), q.ids.end());
                        for (double p : q.p) {
                            uint64_t bits;
                            std::memcpy(&bits, &p, sizeof bits);
                            stamp.push_back((int) bits);
                            stamp.push_back((int) (bits >> 32));
                        }
                    }
                }
                double now = elapsed();
                gap = std::max(gap, now - last);
                last = now;
                ++count;
                return true;
            };
            const bool concurrent = run >= 0 && (run % 4 == 1 || run % 4 == 2);
            if (concurrent) e.on_prompt_flight = step;
            start = Clock::now();
            e.prefill(prompt, ref.front());
            e.on_prompt_flight = {};
            const double ms = elapsed();
            const int during = count, delivered = tokens;
            const int budget = (int) env_int("FNX_NANO_MIX_WINDOWS", 12);
            const int wanted = concurrent ? std::min(windows, (int) ((rows * budget + 2048) / 4096)) : 0;
            if (during != wanted || (concurrent && !during))
                throw std::runtime_error("check_mix: wrong number of concurrent windows");
            gap = std::max(gap, ms - last);
            const double pause = gap;
            while (step()) {}
            if (joint && (run >= 0) != (distributed > 0))
                throw std::runtime_error("check_mix: unexpected joint verification coverage");
            const double total = elapsed();
            auto out = e.window({ref.front()});
            auto logits = e.last_logits(1);
            e.draft(1, true, 0, out, e.pos() - 1, nullptr, true);
            for (const auto& v : e.last_draft_cands) {
                stamp.push_back(v.second);
                logits.push_back(v.first);
            }
            if (run < 0) {
                expected = stamp;
                reference = logits;
            } else if (expected != stamp || logits.size() != reference.size() ||
                       std::memcmp(logits.data(), reference.data(), logits.size() * sizeof(float)))
                throw std::runtime_error("check_mix: prompt logits or sampled proposals differ at " + std::to_string(n) + " lanes");
            std::printf("flight %d %d %d %d %d %d %.3f %.3f %.3f\n", n, run, concurrent, during, delivered, tokens, ms, total, pause);
            std::fflush(stdout);
        }
    }
}
}  // namespace fnx
