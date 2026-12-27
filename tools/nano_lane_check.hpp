// Lanes that share an engine must not see each other's state: a window whose graph is held still runs on its own lanes
// after another lane stepped, and a prompt (its picture, its rows on the cards, the experts it takes from VRAM slots)
// reads as it does alone after other lanes decoded, with their windows between its passes and, with FNX_NANO_MIX, beside
// them. Run it with experts in RAM too (FNX_EXPERT_RAM_GIB): decoding then moves the experts in the slots. The cards must
// also agree with each other after the windows and prompts compared here (Engine::check_cards).
#pragma once

namespace fnx {
inline void check_nano_lanes(Engine& e, const Mtp& mtp, const std::vector<int>& ref) {
    if (ref.empty() || e.max_ctx() < 8192) throw std::runtime_error("check_lanes needs tokens and FNX_MAX_CTX >= 8192");
    auto setting = [](const char* name, const char* value) {
        if (setenv(name, value, 1)) throw std::runtime_error(std::string("cannot set ") + name);
    };
    e.mtp_attach(mtp);
    std::vector<int> ids;
    std::vector<std::vector<int>> inputs;
    std::vector<std::shared_ptr<Engine::SeqState>> saved;
    for (int i = 0; i < 4; ++i) {
        ids.push_back(e.add_lane());
        e.use_lane(ids.back());
        auto& p = inputs.emplace_back(600 + i * 21);
        for (size_t j = 0; j < p.size(); ++j) p[j] = ref[(j + i * 971) % ref.size()];
        e.prefill({p.begin(), p.end() - 1}, p.back());
        saved.push_back(e.save_state(false));
    }
    auto rewind = [&] {
        for (size_t i = 0; i < ids.size(); ++i) {
            e.use_lane(ids[i]);
            e.load_state(*saved[i]);
        }
    };
    // n lanes' windows of one row each, the other lanes stepping between them or not
    auto windows = [&](int n, bool others) {
        rewind();
        std::vector<int> lanes(ids.begin(), ids.begin() + n), rest(ids.begin() + n, ids.begin() + 2 * n), x, y;
        for (int i = 0; i < n; ++i) x.push_back(inputs[(size_t) i].back()), y.push_back(inputs[(size_t) (n + i)].back());
        std::vector<float> all;
        for (int w = 0; w < 6; ++w) {
            if (others && w % 2) y = e.step(rest, y);
            x = e.verify_rows(lanes, std::vector<int>((size_t) n, 1), x);
            const auto l = e.last_logits(n);
            all.insert(all.end(), l.begin(), l.end());
            e.check_cards(n, false);
            e.commit_rows(std::vector<int>((size_t) n, 1));
        }
        return all;
    };
    for (const char* segments : {"0", "1"})
        for (int n : {1, 2}) {
            setting("FNX_NANO_SEGMENTS", segments);
            const auto alone = windows(n, false), between = windows(n, true);
            if (alone.size() != between.size() || std::memcmp(alone.data(), between.data(), alone.size() * sizeof(float)))
                throw std::runtime_error("check_lanes: " + std::to_string(n) + " lanes' windows changed when other lanes stepped (segments " +
                                         segments + ")");
            std::printf("check_lanes: %d lanes, 6 windows identical with other lanes stepping between them (segments %s)\n", n, segments);
            std::fflush(stdout);
        }
    // the picture sits in the second pass, whose rows are embedded, and sent to the cards, while the first runs
    constexpr int side = 24, cells = side * side, at = 2 * NANO_PFR + 100;
    std::vector<int> prompt((size_t) at + cells + 1500);
    for (size_t j = 0; j < prompt.size(); ++j) prompt[j] = ref[j % ref.size()];
    std::vector<float> rows((size_t) cells * N);
    for (int c = 0; c < cells; ++c) {
        prompt[(size_t) (at + c)] = Engine::IMAGE_TOK + c;
        for (int j = 0; j < N; ++j) rows[(size_t) c * N + j] = 0.02f * std::sin(0.37f * (float) c + 0.11f * (float) j);
    }
    // one row on every lane, each lane current in turn, as the drafts' calls make it. Never the same tokens twice: experts
    // that a repeated window needs are in the slots already, so nothing would move there
    size_t turn = 0;
    auto decode = [&] {
        const int was = e.lane();
        for (int id : ids) {
            e.use_lane(id);
            e.window({ref[turn++ * 97 % ref.size()]});
        }
        e.use_lane(was);
    };
    enum Where { alone, between, beside };
    auto read = [&](Where w) {
        rewind();
        e.use_lane(0);
        e.reset();
        Engine::Image im;
        im.cell = at, im.n = cells, im.nx = im.ny = side, im.rows = rows.data();
        e.set_images({im});
        int ran = 0;
        if (w == between) e.on_prefill_chunk = [&](int) { decode(), ++ran; };
        if (w == beside) e.on_prompt_flight = [&] { return decode(), ++ran, true; };
        e.prefill(prompt, ref.front());
        e.on_prefill_chunk = {};
        e.on_prompt_flight = {};
        if (w != alone && !ran) throw std::runtime_error("check_lanes: no window ran during the prompt");
        e.check_cards(NANO_PFR, true);
        e.window({ref.front()});
        e.check_cards(1, false);
        const auto l = e.last_logits(1);
        for (int k = 0; k < 8; ++k) decode();   // the next read follows other lanes' replies
        return l;
    };
    const auto want = read(alone);
    auto same = [&](Where w, int n, const char* what) {
        for (int run = 0; run < n; ++run) {
            const auto got = read(w);
            if (want.size() != got.size() || std::memcmp(want.data(), got.data(), want.size() * sizeof(float)))
                throw std::runtime_error(std::string("check_lanes: a prompt with a picture read differently ") + what);
        }
        std::printf("check_lanes: a prompt with a picture identical over %d reads %s\n", n, what);
        std::fflush(stdout);
    };
    same(alone, 2, "after other lanes decoded");
    same(between, 3, "with other lanes' windows between its passes");
    if (env_flag("FNX_NANO_MIX")) same(beside, 8, "with other lanes' windows beside its passes");
    e.use_lane(0);
    e.reset();
    std::printf("check_lanes: ok%s\n", env_flag("FNX_NANO_MIX") ? "" : " (no FNX_NANO_MIX: windows run between passes only)");
}
}  // namespace fnx
