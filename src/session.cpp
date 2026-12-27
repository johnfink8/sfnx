#include "session.hpp"
#include "env.hpp"

#include <algorithm>
#include <cmath>
#include <random>
#include <chrono>
#include <cstdio>
#include <stdexcept>
#include <string>

namespace fnx {

namespace {
constexpr int LOOKUP_N = 3;   // n-gram length of the lookup drafts
constexpr int LOOKUP_MIN = 3;   // the fewest lookup drafts a round offers (Session::lookup)
constexpr size_t PARK_MIN = 1024;   // a conversation shorter than this is read again rather than parked
constexpr size_t ROOT_MIN = 1024;   // a first message (system prompt and tools) this long is parked on its own
// Share the system or tool prefix. Keep a first user message with its conversation
// (copying it separately cost 2 s of a 114k read).
#if FNX_NANO
constexpr int BOS = 1, SYSTEM_PROMPT = 17, AVAILABLE_TOOLS = 5;
#else
constexpr int ROLE_SYSTEM = 8678, ROLE_DEVELOPER = 33259;
#endif
// a parked first message carries checkpoints this far apart inside it: a prompt whose first message changes near its
// end (pi's system prompt ends with the AGENTS.md files) starts from the last one before the change
constexpr size_t ROOT_STEP = 4096;
// a live conversation cut back by at least this many tokens is parked first, however much the new prompt shares
constexpr size_t DROP_PARK_MIN = 2048;
constexpr size_t MAX_CKPTS = 6;     // checkpoints kept per conversation
double ms_since(std::chrono::steady_clock::time_point t0) {
    return std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
}
}  // namespace

double Dist::prob(int id) const {
    for (size_t i = 0; i < ids.size(); ++i)
        if (ids[i] == id) return p[i];
    return 0.0;
}

Dist make_dist(const std::vector<std::pair<float, int>>& cand, const Sampling& s) {
    const int k = (s.top_k <= 0 || s.top_k > (int) cand.size()) ? (int) cand.size() : s.top_k;
    int keep = k;
    const double mx = cand[0].first;
    if (s.top_p < 1.f) {
        double sum = 0.0;
        for (int i = 0; i < k; ++i) sum += std::exp((double) cand[i].first - mx);
        double cum = 0.0;
        for (int i = 0; i < k; ++i) {
            cum += std::exp((double) cand[i].first - mx) / sum;
            if (cum >= (double) s.top_p) {
                keep = i + 1;
                break;
            }
        }
    }
    if (s.min_p > 0.f) {
        const float thresh = cand[0].first + std::log(s.min_p);
        for (int i = 1; i < keep; ++i)
            if (cand[i].first < thresh) {
                keep = i;
                break;
            }
    }
    Dist d;
    const double inv_t = 1.0 / s.temperature, smx = cand[0].first * inv_t;
    double sum = 0.0;
    for (int i = 0; i < keep; ++i) {
        d.ids.push_back(cand[i].second);
        d.p.push_back(std::exp(cand[i].first * inv_t - smx));
        sum += d.p.back();
    }
    for (double& v : d.p) v /= sum;
    return d;
}

int draw(const Dist& d, double u) {
    double cum = 0.0;
    for (size_t i = 0; i < d.ids.size(); ++i) {
        cum += d.p[i];
        if (u < cum) return d.ids[i];
    }
    return d.ids.back();
}

namespace {
// each penalized token once with its count among the last n of seq
std::vector<std::pair<int, int>> window_counts(const std::vector<int>& seq, int n) {
    std::vector<std::pair<int, int>> out;
    const size_t start = seq.size() > (size_t) n ? seq.size() - n : 0;
    for (size_t i = start; i < seq.size(); ++i) {
        if (seq[i] >= Engine::IMAGE_TOK) continue;   // image cells are not vocabulary tokens
        auto it = std::find_if(out.begin(), out.end(), [&](const std::pair<int, int>& c) { return c.first == seq[i]; });
        if (it == out.end()) out.emplace_back(seq[i], 1);
        else ++it->second;
    }
    return out;
}
}  // namespace

Engine::Penalties::Row penalty_row(const std::vector<int>& seq, const Sampling& s) {
    Engine::Penalties::Row r;
    r.repeat = s.pen_repeat;
    r.freq = s.pen_freq;
    r.present = s.pen_present;
    r.counts = window_counts(seq, s.pen_last_n);
    return r;
}

bool penalizes(const Sampling& s) {
    return s.temperature > 0.f && s.pen_last_n > 0 && (s.pen_repeat != 1.f || s.pen_freq != 0.f || s.pen_present != 0.f);
}

void check_sampling(const Sampling& s) {
    auto bad = [](const std::string& what) { throw std::runtime_error("sampling: " + what); };
    if (!std::isfinite(s.temperature) || s.temperature < 0.f) bad("temperature must be a finite number >= 0");
    if (s.temperature == 0.f) return;   // greedy: the other values are not used
    if (!(s.top_p > 0.f && s.top_p <= 1.f)) bad("top_p must be in (0, 1]");
    if (!(s.min_p >= 0.f && s.min_p <= 1.f)) bad("min_p must be in [0, 1]");
    if (s.top_k < 0) bad("top_k must be >= 0");
    if (!(std::isfinite(s.pen_repeat) && s.pen_repeat > 0.f)) bad("penalty_repeat must be a finite number > 0");
    if (!std::isfinite(s.pen_freq) || !std::isfinite(s.pen_present)) bad("penalty_freq and penalty_present must be finite");
    if (s.pen_last_n < 0) bad("penalty_last_n must be >= 0");
    if (penalizes(s) && s.pen_last_n > Engine::PEN_CAP) bad("penalty_last_n above " + std::to_string(Engine::PEN_CAP));
}

int sample_token(const std::vector<std::pair<float, int>>& cand, const Sampling& s, std::mt19937_64& rng) {
    std::uniform_real_distribution<double> unif(0.0, 1.0);
    return draw(make_dist(cand, s), unif(rng));
}

const char* finish_name(Finish f) {
    switch (f) {
        case Finish::stop: return "stop";
        case Finish::length: return "length";
        case Finish::cancel: return "cancel";
    }
    return "?";
}

Session::Session(Engine& e, int K, int lookup_k, std::vector<int> eos, int turn, std::shared_ptr<ConvCache> cache, int lane)
    : e_(e), K_(K), LK_(lookup_k), eos_(std::move(eos)), turn_(turn), lane_(lane), cache_(std::move(cache)) {
    if (K_ < 1 || K_ + 1 > MAXT) throw std::runtime_error("session: K must be 1.." + std::to_string(MAXT - 1));
    if (LK_ < 0 || LK_ + 1 > MAXT) throw std::runtime_error("session: lookup drafts must be 0.." + std::to_string(MAXT - 1));
    const long long policy = env_int("FNX_PROMPT_CHECKPOINT", 0), step = env_int("FNX_CHECKPOINT_STEP", 0);
    if (policy < 0 || policy > 2) throw std::runtime_error("FNX_PROMPT_CHECKPOINT must be 0, 1 or 2");
    if (step && (step < 1024 || step > 1048576)) throw std::runtime_error("FNX_CHECKPOINT_STEP must be 0 or 1024..1048576");
    prompt_checkpoint = (int) policy;
    checkpoint_step = (int) step;
    if (!cache_) throw std::runtime_error("session: no cache");
}

Session::Session(Engine& e, int K, int lookup_k, std::vector<int> eos, int turn, size_t cache_bytes, int lane)
    : Session(e, K, lookup_k, std::move(eos), turn, std::make_shared<ConvCache>(), lane) {
    cache_->budget = cache_bytes;
}

bool Session::is_eos(int t) const { return std::find(eos_.begin(), eos_.end(), t) != eos_.end(); }

// The last draft cell depends on the next prompt token. A clone must land
// on the same checkpoint read() would accept, before paying for the copy.
static int usable_checkpoint(const std::vector<std::shared_ptr<Engine::SeqState>>& ckpts, size_t upto,
                             const std::vector<int>& prompt) {
    int best = -1;
    for (size_t i = 0; i < ckpts.size(); ++i) {
        const auto& state = *ckpts[i];
        const size_t n = state.tokens.size();
        if (n > upto || n >= prompt.size() || (state.draft_after >= 0 && state.draft_after != prompt[n])) continue;
        if (best < 0 || n >= ckpts[best]->tokens.size()) best = (int) i;
    }
    return best;
}

size_t Session::checkpoint_within(size_t tokens, const std::vector<int>& prompt) const {
    const int i = usable_checkpoint(live_.ckpts, tokens, prompt);
    return i < 0 ? 0 : live_.ckpts[i]->tokens.size();
}

void Session::read(const std::vector<int>& prompt, GenStats& st, const std::function<void(int, int)>& progress, const ReadHints& hints, int reply_budget) {
    if (prompt.empty()) throw std::runtime_error("session: an empty prompt");
    e_.use_lane(lane_);
    if ((int) prompt.size() + 1 > e_.max_ctx()) throw Refused("session: the prompt does not fit the context");
    const auto t0 = std::chrono::steady_clock::now();
    const int n = (int) prompt.size();
    const size_t body = (size_t) n - 1;   // the tokens the engine is to hold before generate()
    st.matched = st.saved = 0;
    st.save_ms = st.restore_ms = 0;
    const bool caching = cache_->budget > 0 && hints.cache;
    // how much of a conversation the prompt can start from: all of it when the prompt extends it, else its longest
    // checkpoint inside the shared prefix (ck: that checkpoint, -1 for all)
    auto usable = [&](const std::vector<int>& toks, const std::vector<State>& ckpts, int after, int& ck) -> size_t {
        size_t c = 0;
        while (c < toks.size() && c < body && toks[c] == prompt[c]) ++c;
        st.matched = std::max(st.matched, (int) c);
        ck = -1;
        // The last draft cell depends on prompt[c], even when the whole prefix matches.
        if (c == toks.size() && (after < 0 || after == prompt[c])) return c;
        ck = usable_checkpoint(ckpts, c, prompt);
        return ck < 0 ? 0 : ckpts[ck]->tokens.size();
    };
    const std::vector<int> hist = e_.history();
    int ck_live = -1;
    const size_t from_live = usable(hist, live_.ckpts, e_.draft_after(), ck_live);
    int best_parked = -1, ck_parked = -1;
    size_t from_parked = 0;
    for (size_t i = 0; i < cache_->parked.size(); ++i) {
        int ck = -1;
        const size_t u = usable(cache_->parked[i].kv->tokens, cache_->parked[i].ckpts, cache_->parked[i].kv->draft_after, ck);
        if (u > from_parked) {
            from_parked = u;
            best_parked = (int) i;
            ck_parked = ck;
        }
    }
    // the live sequence goes to host memory when the prompt leaves most of it (another conversation)
    auto park_live = [&] {
        if (caching) park_live_();
    };
    const bool rollback = (from_parked > from_live ? ck_parked : ck_live) >= 0;
    if (from_parked > from_live) {
        park_live();
        Conv c = std::move(cache_->parked[(size_t) best_parked]);
        cache_->parked.erase(cache_->parked.begin() + best_parked);
        const auto t_load = std::chrono::steady_clock::now();
        try {
            e_.load_state(*c.kv);
        } catch (const Refused&) {   // no pages for it: the lane holds what it held, and the conversation stays parked
            cache_->parked.push_back(std::move(c));
            throw;
        }
        if (ck_parked >= 0) e_.load_state(*c.ckpts[(size_t) ck_parked]);
        st.restore_ms += ms_since(t_load);
        c.kv.reset();
        live_ = std::move(c);
        std::fprintf(stderr, "conversation cache: restored %zu tokens in %.0f ms, parked=%zu bytes=%zu\n", from_parked, ms_since(t_load),
                     cache_->parked.size(), bytes_held());
    } else if (from_live < hist.size()) {
        if (from_live * 2 < hist.size() || hist.size() - from_live >= DROP_PARK_MIN) park_live();
        if (ck_live >= 0) {
            const auto begin = std::chrono::steady_clock::now();
            e_.load_state(*live_.ckpts[(size_t) ck_live]);
            st.restore_ms += ms_since(begin);
        } else {
            e_.reset();
            live_ = Conv{};
        }
    }
    // checkpoints past where the engine now is belong to the text it left
    e_.set_images(hints.images);
    const size_t at = (size_t) e_.pos();
    while (!live_.ckpts.empty() && live_.ckpts.back()->tokens.size() > at) live_.ckpts.pop_back();
    live_.used = ++cache_->clock;
    st.prompt_tokens = n;
    st.reused = (int) at;
    // the rest, with a checkpoint at the prompt's last message boundary and at keep=N; a prompt read from the start
    // also leaves its first message (the system prompt, with the tools) parked as a conversation of its own
    std::vector<size_t> cps;
    if (caching) {
        for (size_t i = body; i-- > at + 1;)
            if (prompt[i] == turn_) {
                cps.push_back(i);
                break;
            }
        if (hints.keep > (int) at && (size_t) hints.keep < body) cps.push_back((size_t) hints.keep);
    }
    if (caching && checkpoint_step)
        for (size_t k = (at / checkpoint_step + 1) * checkpoint_step; k < body; k += checkpoint_step)
            cps.push_back(k);
    size_t root = 0;
#if FNX_NANO
    const bool system = body > 1 && prompt[0] == BOS && (prompt[1] == SYSTEM_PROMPT || prompt[1] == AVAILABLE_TOOLS);
#else
    const bool system = body > 1 && prompt[0] == turn_ && (prompt[1] == ROLE_SYSTEM || prompt[1] == ROLE_DEVELOPER);
#endif
    if (caching && at == 0 && system)
        for (size_t i = 1; i < body; ++i)
            if (prompt[i] == turn_) {
                if (i >= ROOT_MIN) {
                    root = i;
                    cps.push_back(i);
                    for (size_t k = ROOT_STEP; k < root; k += ROOT_STEP) cps.push_back(k);
                }
                break;
            }
    std::sort(cps.begin(), cps.end());
    cps.erase(std::unique(cps.begin(), cps.end()), cps.end());
    cps.push_back(body);
    size_t pos = at;
    for (size_t end : cps) {
        if (end > pos) {
            std::vector<int> seg(prompt.begin() + pos, prompt.begin() + end);
            e_.on_prefill_chunk = [&, pos](int done) {
                if (progress) progress((int) pos + done, n);
            };
            try {   // progress may end the read at a chunk boundary (by throwing): the engine holds what was read
#if FNX_NANO
                e_.prefill_for_reply(seg, prompt[end], n, reply_budget);
#else
                (void) reply_budget;
                e_.prefill(seg, prompt[end]);
#endif
            } catch (...) {
                e_.on_prefill_chunk = nullptr;
                throw;
            }
            e_.on_prefill_chunk = nullptr;
            pos = end;
        }
        if (end == body) break;
        if (end == root) {
            bool have = false;
            for (const Conv& p : cache_->parked)
                if (p.kv->draft_after == e_.draft_after() && p.kv->tokens.size() == root &&
                    std::equal(p.kv->tokens.begin(), p.kv->tokens.end(), prompt.begin())) have = true;
            if (!have) {
                const auto t_root = std::chrono::steady_clock::now();
                Conv c;
                c.kv = e_.save_state(true);
                for (const State& s : live_.ckpts)   // the checkpoints inside it (every ROOT_STEP)
                    if (s->tokens.size() < root) c.ckpts.push_back(s);
                c.len = root;
                c.used = ++cache_->clock;
                cache_->parked.push_back(std::move(c));
                std::fprintf(stderr, "conversation cache: the first message (%zu tokens) parked on its own with %zu checkpoints inside, in %.0f ms\n",
                             root, cache_->parked.back().ckpts.size(), ms_since(t_root));
            }
        }
        checkpoint(live_, st);
    }
    // A client may re-render just the reply. The last turn marker can be many tool calls behind it.
    if (caching && body > at && (prompt_checkpoint == 1 || (prompt_checkpoint == 2 && rollback)))
        checkpoint(live_, st, true);
    live_.len = body;
    evict(0);
    prompt_ = prompt;
    st.prompt_ms = ms_since(t0);
    if (st.matched > st.reused || env_flag("FNX_CACHE_TRACE"))
        std::fprintf(stderr, "conversation cache: lane %d prompt %d matched %d reused %d reread %d saved %d in %.2f ms restored in %.2f ms\n",
                     lane_, n, st.matched, st.reused, st.matched - st.reused, st.saved, st.save_ms, st.restore_ms);
}

void Session::checkpoint(Conv& c, GenStats& st, bool rolling) {
    const auto begin = std::chrono::steady_clock::now();
    State next = e_.save_state(false);
    if (rolling) {
        auto old = std::find(c.ckpts.begin(), c.ckpts.end(), c.rolling.lock());
        if (old != c.ckpts.end()) c.ckpts.erase(old);
        c.rolling = next;
    }
    c.ckpts.push_back(std::move(next));
    const auto extra = c.rolling.lock();
    if (c.ckpts.size() > MAX_CKPTS && (!extra || std::find(c.ckpts.begin(), c.ckpts.end(), extra) == c.ckpts.end()))
        c.ckpts.erase(c.ckpts.begin());
    if (c.ckpts.size() > MAX_CKPTS + 1)
        c.ckpts.erase(c.ckpts.begin() + (c.ckpts.front() == extra ? 1 : 0));
    ++st.saved;
    st.save_ms += ms_since(begin);
}

size_t Session::bytes_held() const {
    size_t t = 0;
    for (const State& s : live_.ckpts) t += s->total();
    for (const Conv& c : cache_->parked) {
        t += c.kv->total();
        for (const State& s : c.ckpts) t += s->total();
    }
    return t;
}

// the live sequence to host memory, if it is long enough to be worth the copy
void Session::park_live_() {
    const std::vector<int>& hist = e_.history();
    if (cache_->budget == 0 || hist.size() < PARK_MIN) return;
    for (const Conv& p : cache_->parked)   // already parked as it is (a conversation brought back and left unchanged)
        if (p.kv->draft_after == e_.draft_after() && p.kv->tokens == hist) return;
    Conv c;
    const auto t_park = std::chrono::steady_clock::now();
    c.kv = e_.save_state(true);
    c.ckpts = live_.ckpts;
    c.rolling = live_.rolling;
    c.len = hist.size();
    c.used = live_.used;
    cache_->parked.push_back(std::move(c));
    std::fprintf(stderr, "conversation cache: parked %zu tokens in %.0f ms, parked=%zu bytes=%zu\n", hist.size(), ms_since(t_park),
                 cache_->parked.size(), bytes_held());
}

void Session::park() {
    e_.use_lane(lane_);
    park_live_();
    e_.reset();
    live_ = Conv{};
    evict(0);
}

std::shared_ptr<Engine::SeqState> Session::unload() {
    e_.use_lane(lane_);
    std::shared_ptr<Engine::SeqState> s = e_.save_state(true);
    e_.reset();
    live_ = Conv{};
    return s;
}

void Session::reload(const Engine::SeqState& s) {
    e_.use_lane(lane_);
    if (e_.pos() != 0) throw std::runtime_error("session: reload onto a lane that holds a conversation");
    e_.load_state(s);
    live_ = Conv{};
    live_.len = s.tokens.size();
    live_.used = ++cache_->clock;
}

void Session::clone_from(const Session& donor, size_t upto, const std::vector<int>& prompt) {
    if (this == &donor || lane_ == donor.lane_)
        throw std::runtime_error("session: clone_from onto its own lane");
    if (cache_ != donor.cache_) throw std::runtime_error("session: clone_from across different conversation caches");
    const int i = usable_checkpoint(donor.live_.ckpts, upto, prompt);
    if (i < 0) throw std::runtime_error("session: clone_from: no compatible checkpoint inside " + std::to_string(upto) + " tokens");
    const State& at = donor.live_.ckpts[i];
    const int was = e_.lane();
    try {
        park();   // the target's old conversation goes to the shared cache before its lane is replaced
        e_.use_lane(donor.lane_);
        std::shared_ptr<Engine::SeqState> state = e_.save_state(true);
        e_.use_lane(lane_);
        e_.load_state(*state);
        e_.load_state(*at);   // back to the checkpoint; the pages past it go back to the pool
        live_ = donor.live_;   // the checkpoints are immutable and apply to the copied K/V too
        live_.kv.reset();
        const size_t keep = at->tokens.size();
        live_.ckpts.erase(std::remove_if(live_.ckpts.begin(), live_.ckpts.end(), [&](const State& s) { return s->tokens.size() > keep; }),
                          live_.ckpts.end());
        e_.use_lane(was);
    } catch (...) {
        e_.use_lane(was);
        throw;
    }
}

// least recently used parked conversations out until the held states and `need` more fit the budget
void Session::evict(size_t need) {
    while (bytes_held() + need > cache_->budget && !cache_->parked.empty()) {
        size_t old = 0;
        for (size_t i = 1; i < cache_->parked.size(); ++i)
            if (cache_->parked[i].used < cache_->parked[old].used) old = i;
        std::fprintf(stderr, "conversation cache: evicted %zu tokens\n", cache_->parked[old].len);
        cache_->parked.erase(cache_->parked.begin() + old);
        ++cache_->evictions;
    }
    while (bytes_held() + need > cache_->budget && !live_.ckpts.empty()) live_.ckpts.erase(live_.ckpts.begin());
}

CacheStats Session::cache_stats() const {
    CacheStats s;
    s.checkpoints = (int) live_.ckpts.size();
    for (const Conv& c : cache_->parked) s.checkpoints += (int) c.ckpts.size();
    s.parked = (int) cache_->parked.size();
    s.bytes = bytes_held();
    s.evictions = cache_->evictions;
    return s;
}

namespace {
// The occurrences of a 3-gram in a growing token sequence (ctx in Session::generate): for every 3-gram the latest
// start it occurs at, each start chained to the occurrence before it. A draft lookup of a window's context finds the
// occurrences of its tail 3-gram latest first without scanning the context (a backwards scan is O(context) a round:
// 0.3 ms at 100k tokens, a few percent of a long context's round); it is exact: the same occurrences, same order.
// Built over the context once the rounds it saves outweigh the build (a few scans of it), then extended as ctx grows.
class TrigramIndex {
public:
    bool active() const { return !tab_.empty(); }
    void build(const std::vector<int>& ctx) { rebuild(ctx, ctx.size() - LOOKUP_N); }
    // cover the occurrence starts ctx has grown past (the tokens emitted a round: a few)
    void extend(const std::vector<int>& ctx) {
        const size_t upto = ctx.size() - LOOKUP_N;
        if (upto <= n_) return;
        if (upto * 2 > tab_.size()) {   // keep the load under a half
            rebuild(ctx, upto);
            return;
        }
        next_.resize(upto, -1);
        for (size_t i = n_; i < upto; ++i) insert(ctx, i);
        n_ = upto;
    }
    // the latest occurrence start of ctx's tail 3-gram, -1 when it does not occur
    int latest(const std::vector<int>& ctx) const {
        const size_t n0 = ctx.size() - LOOKUP_N, mask = tab_.size() - 1;
        for (size_t h = hash(ctx, n0) & mask;; h = (h + 1) & mask) {
            const int p = tab_[h];
            if (p < 0) return -1;
            if (same(ctx, (size_t) p, n0)) return p;
        }
    }
    int prev(int p) const { return next_[(size_t) p]; }   // the occurrence before p of its 3-gram, -1 none
private:
    std::vector<int> tab_;   // open addressing, -1 empty: a 3-gram's latest occurrence start
    std::vector<int> next_;  // per occurrence start: the previous start of the same 3-gram, -1 none
    size_t n_ = 0;           // the starts covered: 0 .. n_ - 1
    static uint64_t hash(const std::vector<int>& ctx, size_t i) {
        uint64_t h = (uint64_t) (uint32_t) ctx[i] * 0x9e3779b97f4a7c15ull;
        h ^= (uint64_t) (uint32_t) ctx[i + 1] * 0xc2b2ae3d27d4eb4full;
        h ^= (uint64_t) (uint32_t) ctx[i + 2] * 0x165667b19e3779f9ull;
        h ^= h >> 33;
        h *= 0xff51afd7ed558ccdull;
        return h ^ (h >> 33);
    }
    static bool same(const std::vector<int>& ctx, size_t a, size_t b) {
        return ctx[a] == ctx[b] && ctx[a + 1] == ctx[b + 1] && ctx[a + 2] == ctx[b + 2];
    }
    void insert(const std::vector<int>& ctx, size_t i) {
        const size_t mask = tab_.size() - 1;
        for (size_t h = hash(ctx, i) & mask;; h = (h + 1) & mask) {
            if (tab_[h] < 0) {
                tab_[h] = (int) i;
                next_[i] = -1;
                return;
            }
            if (same(ctx, (size_t) tab_[h], i)) {
                next_[i] = tab_[h];
                tab_[h] = (int) i;
                return;
            }
        }
    }
    void rebuild(const std::vector<int>& ctx, size_t upto) {
        size_t cap = 8;
        while (cap < upto * 2) cap <<= 1;
        tab_.assign(cap, -1);
        next_.assign(upto, -1);
        for (size_t i = 0; i < upto; ++i) insert(ctx, i);
        n_ = upto;
    }
};

// the occurrence starts lookup_drafts walks, latest first: backwards from ctx's end (a scan) or the index's chain
struct ScanStarts {
    size_t p;
    explicit ScanStarts(size_t n0) : p(n0) {}
    bool next(size_t& s) {
        if (p == 0) return false;
        s = --p;
        return true;
    }
};
struct IndexStarts {
    const TrigramIndex& ix;
    int p;
    IndexStarts(const TrigramIndex& i, const std::vector<int>& ctx) : ix(i), p(i.latest(ctx)) {}
    bool next(size_t& s) {
        if (p < 0) return false;
        s = (size_t) p;
        p = ix.prev(p);
        return true;
    }
};
// the drafts of the latest occurrence of ctx's tail 3-gram that follows them (d1: its first token; -1: whatever it
// is), over the occurrence starts `starts` yields
template <class Starts>
std::vector<int> lookup_over(const std::vector<int>& ctx, int lk, int d1, Starts starts) {
    std::vector<int> r;
    const size_t n0 = ctx.size() - LOOKUP_N;
    auto make_r = [&](size_t s) {
        int m = LOOKUP_N;
        while (m < lk && (size_t) (m - LOOKUP_N) < s && ctx[s - 1 - (m - LOOKUP_N)] == ctx[n0 - 1 - (m - LOOKUP_N)]) ++m;
        const int k = std::min(lk, std::max(LOOKUP_MIN, m));
        r.assign(ctx.begin() + s + LOOKUP_N, ctx.begin() + std::min(ctx.size(), s + LOOKUP_N + k));
    };
    auto erase_image = [&]() {   // an image cell is never a draft (nor anything after it)
        r.erase(std::find_if(r.begin(), r.end(), [](int t) { return t >= Engine::IMAGE_TOK; }), r.end());
    };
    for (size_t s; starts.next(s);)
        if (std::equal(ctx.begin() + s, ctx.begin() + s + LOOKUP_N, ctx.begin() + n0)) {
            if (d1 >= 0) {
                // d1 rejects this continuation: keep looking back for an occurrence that agrees with it
                if (s + LOOKUP_N >= ctx.size() || ctx[s + LOOKUP_N] != d1) continue;
                make_r(s);
                erase_image();
                if (!r.empty()) return r;   // truncated to nothing past an image: try older occurrences
                continue;
            }
            if (s + LOOKUP_N < ctx.size()) make_r(s);
            break;
        }
    erase_image();
    return r;
}
}  // namespace

// A window's cost grows with its rows (Q4: 8 rows ~20 ms, 16 ~34): in a run being copied (a code edit) the match is long
// and the drafts are kept, a short match (new code) is mostly a coincidence
std::vector<int> lookup_drafts(const std::vector<int>& ctx, int lk, int d1) {
    if (lk == 0 || (int) ctx.size() <= LOOKUP_N) return {};
    return lookup_over(ctx, lk, d1, ScanStarts(ctx.size() - LOOKUP_N));
}

Finish Session::generate(int max_new, const Sampling& s, const std::function<void(int)>& emit, const std::atomic<bool>* stop,
                         GenStats& st) {
    if (prompt_.empty()) throw std::runtime_error("session: generate without a prompt read");
    e_.use_lane(lane_);
    if (max_new < 1) throw std::runtime_error("session: max_new must be at least 1");
    const bool sample = s.temperature > 0.f;
    int produced = 0;   // this call's tokens (st may carry an earlier call's)
    check_sampling(s);
    const bool penalize = penalizes(s);
    // When sampling, MTP drafts are drawn from the draft head's own distribution at s (FNX_DRAFT_SAMPLE=0: its argmax),
    // with s's penalties applied to its logits (FNX_DRAFT_PEN=0: without). Either way the output's distribution is the
    // model's: the verify accepts a draft with min(1, p / q) and otherwise draws from max(0, p - q)
    const bool pen_drafts = penalize && env_int("FNX_DRAFT_PEN", 1) != 0;
    const bool samp_drafts = sample && env_int("FNX_DRAFT_SAMPLE", 1) != 0;
    // The MTP chain's length follows acceptance: per chain position, how often a draft that got there stood (decayed,
    // so it follows the text), and each round the length 1..K with the most tokens expected per ms. A round costs about
    // ROUND_MS, a verify row DRAFT_ROW_MS more and a draft call after d1 DRAFT_CALL_MS (Q4, lab, 2026-10-25, prose with
    // K fixed at 1 / 2 / 3 / 4: 12.47 / 14.76 / 16.60 / 18.34 ms a round). FNX_DRAFT_ADAPT=0: always K. The three costs
    // and the exploration cadence are tuned over FNX_DRAFT_ROUND_MS / _ROW_MS / _CALL_MS / _EXPLORE (defaults as measured)
    const bool adapt = env_int("FNX_DRAFT_ADAPT", 1) != 0;
    auto cost_ms = [](const char* name, double def) {
        const double v = env_num(name, def);
        if (!(v > 0.0 && v <= 1000.0))
            throw std::runtime_error(std::string(name) + ": " + std::to_string(v) + ", not over 0 and at most 1000 ms");
        return v;
    };
    const double ROUND_MS = cost_ms("FNX_DRAFT_ROUND_MS", 11.2);
    const double DRAFT_ROW_MS = cost_ms("FNX_DRAFT_ROW_MS", 1.3);
    const double DRAFT_CALL_MS = cost_ms("FNX_DRAFT_CALL_MS", 0.65);
    constexpr double DECAY = 0.97;
    const long long explore = env_int("FNX_DRAFT_EXPLORE", 4);
    if (explore < 1 || explore > 1000)
        throw std::runtime_error("FNX_DRAFT_EXPLORE: " + std::to_string(explore) + ", not 1 to 1000");
    std::vector<double> tried(MAXT, 1.0), stood(MAXT, 0.7);   // a prior of 70% at every position
    auto chain_len = [&]() {
        int best = K_;
        double best_rate = -1.0, expect = 1.0, reach = 1.0;
        for (int k = 1; k <= K_; ++k) {   // at least d1: its acceptance stays measured (it pays above ~8% anyway)
            reach *= stood[(size_t) k - 1] / tried[(size_t) k - 1], expect += reach;
            const double rate = expect / (ROUND_MS + k * DRAFT_ROW_MS + std::max(0, k - 1) * DRAFT_CALL_MS);
            if (rate > best_rate) best_rate = rate, best = k;
        }
        return best;
    };
    std::mt19937_64 rng(s.seed ? *s.seed : std::random_device{}());
    std::uniform_real_distribution<double> unif(0.0, 1.0);
    const auto t0 = std::chrono::steady_clock::now();
    timing_ = &st;
    std::vector<int> ctx(std::move(prompt_));   // every token so far, the next window's first row last
    prompt_.clear();
    int x = ctx.back();
    // draft lookup: occurrences of ctx's tail 3-gram, scanned backwards until the context is long enough to index
    TrigramIndex lut;
    size_t scanned = 0;   // context tokens looked up without the index
    auto lookup_now = [&](int d1) -> std::vector<int> {
        if (LK_ == 0 || ctx.size() <= (size_t) LOOKUP_N) return {};
        const size_t n0 = ctx.size() - LOOKUP_N;
        if (!lut.active() && scanned > 8 * n0) lut.build(ctx);
        if (!lut.active()) {
            scanned += n0;
            return lookup_drafts(ctx, LK_, d1);
        }
        lut.extend(ctx);
        return lookup_over(ctx, LK_, d1, IndexStarts(lut, ctx));
    };
    std::vector<int> drafts;
    std::vector<Dist> qs;   // per draft, the distribution it was drawn from; empty: a fixed draft (lookup, argmax)
    bool mtp_round = false;   // the drafts are an MTP chain (its acceptance feeds chain_len)
    int mtp_chains = 0;
    // one draft from the draft layer for the token after pen_seq (the penalty window before it)
    auto draft_one = [&](int T, bool from_main, int src_row, const std::vector<int>& toks, int pos0, const std::vector<int>& pen_seq,
                         Dist& q) {
        Engine::Penalties::Row pen;
        if (pen_drafts) pen = penalty_row(pen_seq, s);
        int d = e_.draft(T, from_main, src_row, toks, pos0, pen_drafts ? &pen : nullptr, samp_drafts);
        st.draft_ms += e_.last_draft_ms, st.draft_gpu_ms += e_.last_draft_gpu_ms, ++st.draft_calls;
        q = Dist{};
        if (samp_drafts) {
            q = make_dist(e_.last_draft_cands, s);
            d = draw(q, unif(rng));
        }
        return d;
    };
    Finish fin = Finish::length;
    for (;;) {
        if (stop && stop->load()) {
            fin = Finish::cancel;
            break;
        }
        // drafts that would run past the context are cut; a window must fit at least its first row
        const int room = e_.max_ctx() - e_.pos() - 1;
        if (room < 0) break;
        if ((int) drafts.size() > room) drafts.resize(room), qs.resize(room);
        std::vector<int> rows{x};
        rows.insert(rows.end(), drafts.begin(), drafts.end());
        const int p = e_.pos();
        const auto tv = std::chrono::steady_clock::now();
        std::vector<int> o = e_.verify(rows);
        st.verify_ms += ms_since(tv);
        st.verify_gpu_ms += e_.last_gpu_ms;
        st.launch_ms += e_.last_launch_ms;
        int n = 1;
        if (!sample) {
            while (n < (int) rows.size() && rows[n] == o[n - 1]) ++n;
        } else {
            // speculative sampling: draft rows[j + 1], drawn from q_j (a fixed draft: q_j is all on it), stands with
            // probability min(1, p_j / q_j); else row j's token is drawn from max(0, p_j - q_j) normalized, and the window
            // ends there. All standing: one more from the last row
            const int T = (int) rows.size();
            Engine::Penalties pen;
            if (penalize) {
                std::vector<int> seq(ctx.size() > (size_t) s.pen_last_n ? ctx.end() - s.pen_last_n : ctx.begin(), ctx.end());
                for (int j = 0; j < T; ++j) {
                    if (j > 0) seq.push_back(rows[j]);
                    pen.rows.push_back(penalty_row(seq, s));
                }
            }
            const auto cand = e_.top_tokens(T, pen);
            for (n = 0; n < T; ++n) {
                Dist d = make_dist(cand[n], s);
                if (n + 1 < T) {
                    const int dr = rows[n + 1];
                    const Dist& q = qs[(size_t) n];
                    const bool fixed = q.ids.empty();
                    if (unif(rng) * (fixed ? 1.0 : q.prob(dr)) < d.prob(dr)) {
                        o[n] = dr;
                        continue;
                    }
                    const Dist p0 = d;
                    double rest = 0.0;
                    for (size_t i = 0; i < d.ids.size(); ++i) {
                        const double qi = fixed ? (d.ids[i] == dr ? 1.0 : 0.0) : q.prob(d.ids[i]);
                        d.p[i] = std::max(0.0, d.p[i] - qi);
                        rest += d.p[i];
                    }
                    // p <= q everywhere means p == q, where a draft is never rejected but by rounding: draw from p
                    if (rest > 1e-12) for (double& v : d.p) v /= rest;
                    else d = p0;
                }
                o[n] = draw(d, unif(rng));
                ++n;
                break;
            }
        }
        if (mtp_round) {   // chain position j was reached if every draft before it stood
            const int acc = n - 1;
            for (int j = 0; j < (int) drafts.size() && j <= acc; ++j) {
                tried[(size_t) j] = tried[(size_t) j] * DECAY + 1.0;
                stood[(size_t) j] = stood[(size_t) j] * DECAY + (j < acc ? 1.0 : 0.0);
            }
        }
        // emit the accepted drafts' successors in order until a stop: the window keeps the rows before the last emitted
        int used = 0;
        bool done = false;
        for (int j = 0; j < n && !done; ++j) {
            emit(o[j]);
            ++used;
            ++st.generated;
            ++produced;
            if (is_eos(o[j])) {
                fin = Finish::stop;
                done = true;
            } else if (produced >= max_new) {
                fin = Finish::length;
                done = true;
            }
        }
        const auto tc = std::chrono::steady_clock::now();
        e_.commit(used);
        st.commit_ms += ms_since(tc);
        ++st.rounds;
        st.drafts_offered += (long) drafts.size();
        st.drafts_accepted += used - 1;
        ctx.insert(ctx.end(), o.begin(), o.begin() + used);
        x = o[used - 1];
        if (done) {
#if FNX_NANO
            // A continuation can reuse the terminal window, including its draft cells.
            e_.draft_seed(used, 0, std::vector<int>(o.begin(), o.begin() + used), p);
#endif
            break;
        }
        // the next window's rows read ahead as its tokens become known (FNX_NGRAM=disk; nothing otherwise): x now, the
        // drafts as the draft layer makes them, so verify waits only for what the last of them still needs
        const bool ahead = e_.ngram_reads_ahead();
        auto prefetch = [&]() {
            if (!ahead) return;
            std::vector<int> w{x};
            w.insert(w.end(), drafts.begin(), drafts.end());
            e_.ngram_prefetch(w);
        };
        drafts.clear();
        prefetch();
        // the draft layer reads the kept rows either way (its cells stay current for later turns)
        std::vector<int> pen_seq;   // the penalty window before the next token: the context's last pen_last_n
        if (pen_drafts) pen_seq.assign(ctx.size() > (size_t) s.pen_last_n ? ctx.end() - s.pen_last_n : ctx.begin(), ctx.end());
        Dist q1;
        const int d1 = draft_one(used, true, 0, std::vector<int>(o.begin(), o.begin() + used), p, pen_seq, q1);
        mtp_round = false;
        if (!speculate) {
            drafts.clear(), qs.clear();
            continue;
        }
        drafts = lookup_now(d1);
        qs.assign(drafts.size(), Dist{});
        if (!drafts.empty()) {   // the tokens after d1 follow from it and the context: fixed
            ++st.lookup_rounds;
            prefetch();
            qs[0] = std::move(q1);
            continue;
        }
        // the MTP chain: each draft from the draft layer's own row for the one before
        // every explore-th chain one draft longer, so the position past the chosen length stays measured (the full K
        // every 4th chain cost prose ~0.9 ms a round)
        const int k = !adapt ? K_ : std::min(K_, chain_len() + (++mtp_chains % explore ? 0 : 1));   // every 16th: code stuck at ~3
        mtp_round = true;
        drafts = {d1}, qs = {std::move(q1)};
        prefetch();
        for (int j = 1; j < k; ++j) {
            if (pen_drafts) pen_seq.push_back(drafts.back());
            Dist q;
            drafts.push_back(draft_one(1, false, j == 1 ? used - 1 : 0, {drafts.back()}, p + used - 1 + j, pen_seq, q));
            qs.push_back(std::move(q));
            prefetch();   // the last draft's too: they read while verify launches and runs layer 0 (FNX_NGRAM=disk)
        }
    }
    timing_ = nullptr;
    st.decode_ms = ms_since(t0);
    return fin;
}

}  // namespace fnx
