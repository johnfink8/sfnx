// Plain Engine::step is independent of the batched rejection sampler.
// Use disjoint seeds, even when multiple cases share the plain histogram.
#pragma once


namespace {
int number(const char* text) {
    long long value;
    if (!fnx::parse_whole(text, value) || value < 1 || value > 1000000)
        throw std::runtime_error("sample_test: positive integer up to 1000000 required");
    return (int) value;
}

Frequencies sample_panel(fnx::Engine& e, const fnx::Engine::SeqState& prefix, const std::vector<int>& prompt,
                         int seeds, int n, int width, bool mixed, bool plain) {
    using namespace fnx;
    const int stride = mixed ? width / 2 : width;
    const int stream = plain ? 0 : width + (mixed ? 6 : 0);
    Frequencies freq(n);
    long offered = 0, accepted = 0;
    const char* label = plain ? "plain" : mixed ? "mixed" : "sampled";
    for (int k = 0; k < seeds; k += stride) {
        std::vector<BatchLane> lanes(width);
        for (int i = 0; i < width; ++i) {
            e.use_lane(i);
            e.load_state(prefix);
            e.plan_attention(i, n);
            Sampling s;
            s.temperature = mixed && i % 2 ? 0.f : 1.f;
            s.min_p = .005f;
            const uint64_t seed = 1000003ull * (k + (mixed ? i/2 : i) + 1) + 7919ull * stream;
            lanes[i].start(i, s, std::mt19937_64(seed), prompt);
        }
        e.use_lane(0);
        BatchDecoder dec(e, 3, 15, {2}, BatchDrafts::mtp);
        for (;;) {
            std::vector<BatchLane*> active;
            std::vector<int> limit, ids, tokens;
            for (auto& l : lanes) {
                int used = (int) (l.ctx.size() - prompt.size());
                if (used > n) throw std::logic_error("sample_test: reply too long");
                if (used == n || (used && l.ctx.back() == 2)) continue;
                active.push_back(&l);
                limit.push_back(n - used);
                ids.push_back(l.lane);
                tokens.push_back(l.ctx.back());
            }
            if (active.empty()) break;
            if (plain) {
                e.step(ids, tokens);
                const auto candidates = e.top_tokens((int) ids.size(), {});
                for (size_t i = 0; i < active.size(); ++i) {
                    auto& l = *active[i];
                    l.ctx.push_back(sample_token(candidates[i], l.s, l.rng));
                }
            } else {
                BatchDecoder::fit(active);
                dec.window(active, limit, [](int, int) {});
            }
        }
        for (const auto& l : lanes) {
            if (!l.s.temperature) continue;
            offered += l.offered;
            accepted += l.accepted;
            std::printf("tokens %s %d %d", label, width, k + (mixed ? l.lane / 2 : l.lane));
            for (int j = 0; j < n; ++j) {
                const size_t index = prompt.size() + j;
                const int id = index < l.ctx.size() ? l.ctx[index] : ENDED;
                ++freq[j][id];
                std::printf(" %d", id);
            }
            std::printf("\n");
        }
        if ((k + stride) % 120 == 0) {
            std::fflush(stdout);
            std::fprintf(stderr, "%s %d: %d/%d seeds\n", label, width, k + stride, seeds);
        }
    }
    std::printf("coverage %s %d offered %ld accepted %ld\n", label, width, offered, accepted);
    if (!plain && (!offered || !accepted)) throw std::runtime_error("sample_test: no accepted drafts");
    return freq;
}
}  // namespace

int main(int argc, char** argv) {
    using namespace fnx;
    if (argc != 6) {
        std::fprintf(stderr, "sample_test MODEL.gguf MTP.gguf PROMPT.bin SEEDS N\n");
        return 2;
    }
    const int seeds = number(argv[4]), n = number(argv[5]);
    const long long selected = env_int("SAMPLE_TEST_LANES", 0);
    if (selected < 0 || selected > 6)
        throw std::runtime_error("SAMPLE_TEST_LANES: 0 for the panel, 1..6 for one width");
    if (selected && seeds % selected)
        throw std::runtime_error("sample_test: SEEDS must be divisible by SAMPLE_TEST_LANES");
    auto prompt = ref_tokens(argv[3]);
    if (seeds % 12 || n < 32 || prompt.size() < 2 || prompt.size() + n > 32768)
        throw std::runtime_error("sample_test: SEEDS multiple of 12, N >= 32, prompt and reply must fit 32768");
    if (!env_flag("FNX_NANO_DRAFT_BATCH") || !env_flag("FNX_NANO_SAMPLE_BATCH") ||
        !env_int("FNX_DRAFT_SAMPLE", 1) || env_int("FNX_BATCH_FIXED", -1) != -1)
        throw std::runtime_error("sample_test: enable sampled draft batching and unset FNX_BATCH_FIXED");
    Model m(argv[1]);
    const Mtp mtp(m, argv[2], "");
    Engine e(m, 32768, 6);
    e.mtp_attach(mtp);
    for (int i = 1; i < 6; ++i) e.add_lane();
    e.use_lane(0);
    e.prefill({prompt.begin(), prompt.end() - 1}, prompt.back());
    auto prefix = e.save_state(true);
    Frequencies freq[2];
    freq[1] = sample_panel(e, *prefix, prompt, seeds, n, 6, false, true);
    int failed = 0;
    const std::vector<int> widths = selected ? std::vector<int>{(int) selected} : std::vector<int>{1, 4, 3, 6, -6};
    for (int width : widths) {
        freq[0] = sample_panel(e, *prefix, prompt, seeds, n, std::abs(width), width < 0, false);
        failed |= compare(freq, n);
    }
    return failed;
}
