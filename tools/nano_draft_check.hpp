// The same windows with serial drafts, batched drafts and variable-length GDP segments.
// Compare proposed tokens too. A bad proposal can hide behind a correct rejection.
#pragma once

namespace fnx {
inline void check_nano_drafts(Engine& e, const Mtp& mtp, const std::vector<int>& ref) {
    if (ref.empty() || batch_drafts() != BatchDrafts::mtp) throw std::runtime_error("check_drafts needs tokens and MTP drafts");
    auto setting = [](const char* name, const char* value) {
        if (setenv(name, value, 1)) throw std::runtime_error(std::string("cannot set ") + name);
    };
    setting("FNX_NANO_DRAFT_BATCH", "1");
    e.mtp_attach(mtp);
    e.reset();
    std::vector<int> ids;
    std::vector<std::vector<int>> prompts;
    std::vector<std::shared_ptr<Engine::SeqState>> saved;
    for (int i = 0; i < 5; ++i) {
        ids.push_back(e.add_lane());
        e.use_lane(ids.back());
        auto& p = prompts.emplace_back(2047 + i * 33);
        for (size_t j = 0; j < p.size(); ++j) p[j] = ref[(j + i * 971) % ref.size()];
        e.prefill({p.begin(), p.end() - 1}, p.back());
        saved.push_back(e.save_state(false));
    }
    setting("FNX_NANO_SAMPLE_BATCH", "1");
    setting("FNX_DRAFT_SAMPLE", "1");
    for (int sample : {0, 1, 2}) for (int n : {2, 3, 5}) {
        std::vector<std::vector<int>> expected;
        for (int mode = 0; mode < 3; ++mode) {
            setting("FNX_NANO_DRAFT_BATCH", mode ? "1" : "0");
            setting("FNX_NANO_SEGMENTS", mode == 2 ? "1" : "0");
            setting("FNX_BATCH_FIXED", "3");
            std::vector<BatchLane> lanes(n);
            std::vector<BatchLane*> active;
            for (int i = 0; i < n; ++i) {
                e.use_lane(ids[i]);
                e.load_state(*saved[i]);
                Sampling s;
                if (sample == 1 || (sample == 2 && i % 2)) s.temperature = 1.f, s.min_p = .005f;
                lanes[i].start(ids[i], s, std::mt19937_64(1000 + i), prompts[i]);
                active.push_back(&lanes[i]);
            }
            e.use_lane(0);
            BatchDecoder dec(e, 3, 15, {}, batch_drafts());
            for (int w = 0; w < 36; ++w) {
                // Vary the split at constant row count to exercise graph reuse and page boundaries.
                if (w && w % 3) lanes[w % n].cut(1);
                BatchDecoder::fit(active);
                dec.window(active, std::vector<int>(n, INT_MAX), [](int, int) {});
                for (int i = 0; i < n; ++i) {
                    const auto& l = lanes[i];
                    std::vector<int> stamp{(int) l.ctx.size(), (int) l.drafts.size(), l.shadow};
                    stamp.insert(stamp.end(), l.ctx.begin() + prompts[i].size(), l.ctx.end());
                    stamp.insert(stamp.end(), l.drafts.begin(), l.drafts.end());
                    auto save = [&](const Dist& q) {
                        stamp.push_back((int) q.ids.size());
                        stamp.insert(stamp.end(), q.ids.begin(), q.ids.end());
                        for (double p : q.p) {
                            uint64_t bits;
                            std::memcpy(&bits, &p, sizeof bits);
                            stamp.push_back((int) bits);
                            stamp.push_back((int) (bits >> 32));
                        }
                    };
                    save(l.shadow_q);
                    for (const auto& q : l.qs) save(q);
                    if (!mode) expected.push_back(std::move(stamp));
                    else if (stamp != expected.at(w * n + i))
                        throw std::runtime_error("check_drafts: mismatch in mode " + std::to_string(mode) + " window " +
                                                 std::to_string(w) + " lane " + std::to_string(i));
                }
            }
        }
        std::printf("check_drafts: %d lanes, 36 windows identical (sampling %d)\n", n, sample);
    }
}
}  // namespace fnx
