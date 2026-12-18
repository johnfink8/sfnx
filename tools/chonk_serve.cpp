// bin/chonk_serve: a NemoChonk process that speaks the front end's engine protocol on stdin/stdout, so
// front/server.py (--engine sfnx) can serve it. The forward is the standalone two-card pass (chonk_forward.hpp), one
// sequence kept between requests: a prompt that starts with the tokens the last one left in the state is served from
// it (plan_reuse below), and the rest of it is read -- the caches need no copy, they are read only below the position
// in flight, so the recurrent state's checkpoints are what a shared prefix costs.
//
//   bin/chonk_serve MODEL.gguf --gpus 1,2 [--max-context 262144] [--batch 2]
//
// The protocol (front/server.py): INFO key=value ...; READY <max_context> stop; per request
// `GEN <max_new>[ key=value ...] <ids>` (tokens, comma separated), `RESUME <n>` (the prompt tokens the state already
// serves: the read starts at n), `T <id>` per generated token, and
// `DONE <generated> <prompt_tokens> <prompt_ms> <decode_ms> <finish> 0 0 <reused>`. `STOP` cancels; `QUIT` exits.
//
// Speculation (greedy requests only): the window is the pending token and the n-gram lookup's drafts of it (src/
// chonk_lookup.hpp), verified together by Forward::verify, and the longest prefix the verify's own greedy tokens
// agree with is kept, with the verify row's own next token as the correction -- exactly what decoding one token at a
// time emits, so the token stream does not change.  --lookup-k is the longest draft run offered (0: no speculation);
// a request's own `lookup_k=` overrides it (an A/B of the widths against one resident engine, no reload).
// A sampled request (temperature > 0) decodes one token at a time: accepting a draft there needs the engine's
// min(1, p/q) rule over each row's distribution, which this forward does not expose (Forward::sample reads the head of
// the last row only), and the stream must not depend on the speculation.
//
// --batch 2 adds a second slot: `BGEN <slot> <max_new>[ key=value ...] <ids>` admits a request the way tools/sfnx.cpp
// does (the first token as `T`, its `DONE`, then `BADM <slot> 1|0` on the control lines; the rest as
// `BT <slot> <id>` and `BDONE <slot> <produced> <finish> <ms> 0 0 0`), so two requests are in flight.  Two Forwards
// do not fit the cards (one is ~26.8 GB of their 2x32 GB), so the two slots are served by the one sequence, in the
// order their lines arrive, one request at a time: a fair FIFO (the pipe is the queue; nothing overtakes anything).
// While a request runs, STOP, BSTOP <its slot> and QUIT that arrive end it at the next token with finish `cancel`;
// the front end hands a solo request it stopped on to a batch slot (BGEN with the prompt and what came of it), so a
// request that was alone does not make the one behind it wait for all of it.
#include <poll.h>
#include <unistd.h>

#include <algorithm>
#include <cerrno>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <deque>
#include <random>
#include <stdexcept>
#include <string>
#include <vector>

#include "../src/chonk_forward.hpp"
#include "../src/chonk_lookup.hpp"
#include "../src/chonk_model.hpp"
#include "../src/chonk_plan.hpp"

namespace {

constexpr int EOS = 2;

std::vector<int> parse_ids(const std::string& s) {
    std::vector<int> v;
    size_t p = 0;
    while (p < s.size()) {
        size_t q = s.find(',', p);
        const std::string t = s.substr(p, q == std::string::npos ? std::string::npos : q - p);
        if (!t.empty()) v.push_back(std::stoi(t));
        if (q == std::string::npos) break;
        p = q + 1;
    }
    return v;
}

// The draw from the request's seeded stream that the device sampler (Forward::sample) takes: src/session.cpp's inverse
// CDF over the candidates, so the same stream names the same tokens as the engine's sampler does.
double draw_u(std::mt19937& rng) { return std::uniform_real_distribution<double>(0.0, 1.0)(rng); }

std::string command_of(const std::string& line) { return line.substr(0, line.find(' ')); }

// stdin as whole lines, buffered: a running request looks for the lines that end it without taking the ones that come
// after its own (a later GEN/BGEN belongs to the next request, and the STOPs after it to that one).
class Lines {
public:
    explicit Lines(int fd) : fd_(fd) {}

    // every whole line the pipe has now, in order (no waiting)
    void pump() {
        while (more(false)) {
        }
    }

    // the next line, in order: one already read, else the pipe's (waiting); false at end of file
    bool next(std::string& line) {
        while (pending_.empty() && !eof_) more(true);
        if (pending_.empty()) return false;
        line = std::move(pending_.front());
        pending_.pop_front();
        return true;
    }

    const std::deque<std::string>& pending() const { return pending_; }

private:
    // one read; false when nothing came (no data now, or end of file)
    bool more(bool wait) {
        if (eof_) return false;
        struct pollfd p = {fd_, POLLIN, 0};
        int r;
        do {
            r = ::poll(&p, 1, wait ? -1 : 0);
        } while (r < 0 && errno == EINTR);
        if (r <= 0) return false;
        char chunk[1 << 16];
        ssize_t n;
        do {
            n = ::read(fd_, chunk, sizeof chunk);
        } while (n < 0 && errno == EINTR);
        if (n <= 0) {
            eof_ = true;
            return false;
        }
        buf_.append(chunk, (size_t) n);
        size_t start = 0;
        for (size_t nl; (nl = buf_.find('\n', start)) != std::string::npos; start = nl + 1) {
            std::string l = buf_.substr(start, nl - start);
            if (!l.empty() && l.back() == '\r') l.pop_back();
            pending_.push_back(std::move(l));
        }
        buf_.erase(0, start);
        return true;
    }

    int fd_;
    std::string buf_;
    std::deque<std::string> pending_;
    bool eof_ = false;
};

enum class Halt { none, stop, quit };

// Does a running request stop here? STOP, BSTOP for this request's slot, or QUIT, up to the next request's line.
Halt halt_of(Lines& in, int slot) {
    in.pump();
    for (const std::string& l : in.pending()) {
        const std::string cmd = command_of(l);
        if (cmd == "GEN" || cmd == "BGEN" || cmd == "GENI" || cmd == "BGENI") break;
        if (cmd == "QUIT") return Halt::quit;
        if (cmd == "STOP") return Halt::stop;
        if (cmd == "BSTOP" && slot >= 0) {
            const size_t sp = l.find(' ');
            if (sp != std::string::npos && std::atoi(l.c_str() + sp + 1) == slot) return Halt::stop;
        }
    }
    return Halt::none;
}

struct Request {
    bool batched = false;
    int slot = -1;
    int max_new = 0;
    float temp = 0.0f, top_p = 1.0f;
    int top_k = 0;
    int keep = -1;      // the prompt's closing-notes boundary: a checkpoint the next conversation can start from
    int lookup_k = -1;  // this request's longest draft run (-1: the server's --lookup-k)
    std::vector<int> ids;
};

// GEN <max_new>[ key=value ...] <ids>, BGEN <slot> <max_new>[ key=value ...] <ids>; false when malformed
bool parse_request(const std::string& line, bool batched, Request& r) {
    std::vector<std::string> f;
    size_t p = 0;
    while (p < line.size()) {
        size_t q = line.find(' ', p);
        f.push_back(line.substr(p, q == std::string::npos ? std::string::npos : q - p));
        if (q == std::string::npos) break;
        p = q + 1;
    }
    const size_t base = batched ? 2 : 1;   // where max_new sits
    if (f.size() < base + 2) return false;
    try {
        r.batched = batched;
        r.slot = batched ? std::stoi(f[1]) : -1;
        r.max_new = std::stoi(f[base]);
        for (size_t i = base + 1; i + 1 < f.size(); ++i) {
            const std::string& kv = f[i];
            const size_t eq = kv.find('=');
            if (eq == std::string::npos) continue;
            const std::string k = kv.substr(0, eq), v = kv.substr(eq + 1);
            if (k == "temperature") r.temp = std::stof(v);
            else if (k == "top_p") r.top_p = std::stof(v);
            else if (k == "top_k") r.top_k = std::stoi(v);
            else if (k == "keep") r.keep = std::stoi(v);
            else if (k == "lookup_k") r.lookup_k = std::max(0, std::stoi(v));
        }
        r.ids = parse_ids(f.back());
    } catch (const std::exception&) {
        return false;
    }
    return true;
}

double ms_since(std::chrono::steady_clock::time_point t) {
    return std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t).count();
}

// `DONE`'s eight fields (front/server.py's EngineDone); the last is the RESUME count
void done_line(int generated, size_t prompt_tokens, double prompt_ms, double decode_ms, const char* finish,
               size_t reused) {
    std::printf("DONE %d %zu %.3f %.3f %s 0 0 %zu\n", generated, prompt_tokens, prompt_ms, decode_ms, finish, reused);
    std::fflush(stdout);
}

// Prefix reuse: the tokens the one sequence holds, and the checkpoints inside them.  A checkpoint is the recurrent
// state at a position (Forward::ckpt_save); the K/V and indexer key caches need none, they are read only below the
// position in flight.
constexpr int CKPT_EVERY = 256;   // a checkpoint every 256 tokens of a prompt read and of a reply
constexpr int CKPT_RING = 8;      // the newest 8 of those; slot CKPT_RING holds the prompt's keep= anchor

struct Seq {
    std::vector<int> ids;          // the tokens at positions 0..ids.size()-1: the buffers' state is after them
    std::vector<int> ckpt_pos;     // per device slot: the tokens it holds, -1 when it holds none
    std::deque<int> ring;          // the slots of CKPT_RING, oldest first
    std::vector<int> keep_ids;     // the prefix the keep= slot holds (it outlives the tokens it was taken from)

    Seq() : ckpt_pos((size_t) CKPT_RING + 1, -1) {}
};

// save the state after `pos` tokens (256 boundary: the ring; keep=: its own slot, never evicted)
void ckpt_here(fnx::chonk::Forward& fwd, Seq& s, int pos, bool keep) {
    for (const int p : s.ckpt_pos)
        if (p == pos) return;
    int slot = CKPT_RING;
    if (!keep) {
        if (s.ring.size() < (size_t) CKPT_RING) {
            slot = (int) s.ring.size();
            s.ring.push_back(slot);
        } else {
            slot = s.ring.front();
            s.ring.pop_front();
            s.ring.push_back(slot);
        }
    }
    fwd.ckpt_save(slot);
    s.ckpt_pos[(size_t) slot] = pos;
}

// the newest ring checkpoint at or below `c` (-1: none)
int ckpt_below(const Seq& s, size_t c) {
    int slot = -1;
    size_t at = 0;
    for (int i = 0; i < CKPT_RING; ++i)
        if (s.ckpt_pos[(size_t) i] >= 0 && (size_t) s.ckpt_pos[(size_t) i] <= c &&
            (size_t) s.ckpt_pos[(size_t) i] >= at)
            at = (size_t) s.ckpt_pos[(size_t) i], slot = i;
    return slot;
}

// RESUME's number: how many of the prompt's tokens the engine already holds, and the checkpoint to restore first
// (-1: the live state already is the prompt's prefix).  The caches are kept, not copied: a prefix under the position
// in flight is exactly what its tokens produced.
size_t plan_reuse(fnx::chonk::Forward& fwd, Seq& s, const Request& r, int& slot) {
    slot = -1;
    if (r.ids.empty()) {                        // a refusal path with no prompt: nothing to build on
        if (!s.ids.empty() || fwd.cur_pos() >= 0) fwd.reset();
        s.ids.clear();
        for (int& p : s.ckpt_pos) p = -1;
        s.keep_ids.clear();
        return 0;
    }
    const size_t body = r.ids.size() - 1;       // the last prompt token is always read: its logits are the first T
    size_t c = 0;
    while (c < s.ids.size() && c < body && s.ids[c] == r.ids[c]) ++c;
    size_t n = 0;
    if (c == s.ids.size()) {
        n = c;                                  // the prompt extends what the engine holds: the live state, no copy
    } else {
        const int ring = ckpt_below(s, c);
        if (ring >= 0) {
            n = (size_t) s.ckpt_pos[(size_t) ring];
            slot = ring;
        }
        // the keep= anchor is never evicted; it is usable while its prefix is still in the prompt and in the caches
        // (k <= c: the K/V below it is the held sequence's, which the prompt's first c tokens have just been shown
        // to match)
        const size_t k = s.keep_ids.size();
        if (k > n && k <= c && s.ckpt_pos[(size_t) CKPT_RING] >= 0 &&
            std::equal(s.keep_ids.begin(), s.keep_ids.end(), r.ids.begin())) {
            n = k;
            slot = CKPT_RING;
        }
    }
    for (int i = 0; i <= CKPT_RING; ++i)        // a checkpoint past where the prompt now starts belongs to text it left
        if (i != slot && (size_t) s.ckpt_pos[(size_t) i] > n) s.ckpt_pos[(size_t) i] = -1;
    if (n == 0) {
        fwd.reset();
        s.ids.clear();
    } else {
        if (slot >= 0) fwd.ckpt_load(slot, (int) n);
        if (s.ids.size() < n) s.ids.assign(r.ids.begin(), r.ids.begin() + (long) n);
        else s.ids.resize(n);
    }
    if (std::getenv("CHONK_DEBUG_REUSE"))
        std::fprintf(stderr, "reuse: %zu of %zu (common %zu, slot %d, held %zu)\n", n, r.ids.size(), c, slot,
                     s.ids.size());
    return n;
}

constexpr int kPromptChunk = 64;    // rows a prompt chunk: Forward::rows' widest batched set (kRowsMax)
// CHONK_ATTN_MAXPOS (src/chonk_attn.cuh): the dense attention's last position. No chunk crosses it, so every chunk
// takes one path -- the batched dense attention below it, the indexer's selected one above -- as one-token reads do.
constexpr int kAttnDenseMax = 2048;

// the prompt from `from..`, kPromptChunk rows a chunk, split so a checkpoint lands exactly on every CKPT_EVERY
// tokens and on keep=, and so no chunk straddles kAttnDenseMax; PP every 256 (the front's read meter), and the halt
// that ends the read.  `slot` is -1 on the solo path.  False when a STOP ended it: prompt_tokens as far as the read
// got.
bool read_prompt(fnx::chonk::Forward& fwd, Seq& s, const Request& r, size_t from, int slot, Lines& in,
                 double& prompt_ms, size_t& prompt_tokens, Halt& halt) {
    const auto t0 = std::chrono::steady_clock::now();
    const size_t keep_at = r.keep > 0 && (size_t) r.keep < r.ids.size() ? (size_t) r.keep : SIZE_MAX;
    auto save_keep = [&] {
        fwd.ckpt_save(CKPT_RING);
        s.ckpt_pos[(size_t) CKPT_RING] = (int) keep_at;
        s.keep_ids.assign(r.ids.begin(), r.ids.begin() + (long) keep_at);
    };
    if (keep_at == from) save_keep();
    for (size_t i = from; i < r.ids.size();) {
        size_t n = std::min<size_t>(kPromptChunk, r.ids.size() - i);
        n = std::min<size_t>(n, (size_t) CKPT_EVERY - i % CKPT_EVERY);
        if (keep_at > i) n = std::min<size_t>(n, keep_at - i);
        if (i < (size_t) kAttnDenseMax) n = std::min<size_t>(n, (size_t) kAttnDenseMax - i);
        fwd.rows(r.ids.data() + i, (int) n);
        s.ids.insert(s.ids.end(), r.ids.begin() + (long) i, r.ids.begin() + (long) (i + n));
        i += n;
        if ((i % CKPT_EVERY) == 0) ckpt_here(fwd, s, (int) i, false);
        if (i == keep_at) save_keep();
        if ((i & 255) == 0) {
            std::printf("PP %zu %zu\n", i, r.ids.size());
            std::fflush(stdout);
            prompt_tokens = i;
            prompt_ms = ms_since(t0);
            halt = halt_of(in, slot);
            if (halt != Halt::none) return false;
        }
    }
    prompt_tokens = r.ids.size();
    prompt_ms = ms_since(t0);
    return true;
}

// ---- speculation -------------------------------------------------------------------------------------------------
//
// A verified window is the pending token (the one the state has not fed yet) and the lookup's drafts after it
// (src/chonk_lookup.hpp): Forward::verify runs the rows together and returns the greedy next token after each, so the
// drafts that stand are rows[1..n) with rows[i] == o[i - 1], and o[n - 1] is the row we stop at -- its own next token,
// which sequential decoding would have produced.  Keeping n rows keeps exactly the tokens o[0..n) as emitted.
struct Round {
    std::vector<int> rows, o;   // the window, and the verify's greedy token after each row
    int n = 1;                  // the rows that stood (rows[1..n) each equal o[i - 1]); o[n - 1] is the correction
};

struct SpecStats {
    long rounds = 0, drafts = 0, stood = 0;
    double verify_ms = 0;
};

// The rows a window may run: the context left, the next checkpoint boundary (so the ring's positions are still hit
// exactly), and the request's remaining tokens
int window_room(int pos, int max_ctx, int produced, int max_new) {
    return std::min(max_ctx - pos, std::min(CKPT_EVERY - pos % CKPT_EVERY, max_new - produced));
}

// The window from this request's history (every known token, the pending one last): its drafts, at most room - 1 of
// them, then the verify and the longest accepted prefix
Round spec_round(fnx::chonk::Forward& fwd, const std::vector<int>& hist, int lk, int room, SpecStats& st) {
    Round r;
    std::vector<int> drafts = fnx::chonk::lookup_drafts(hist, lk);
    if ((int) drafts.size() > room - 1) drafts.resize((size_t) std::max(0, room - 1));
    r.rows.reserve(drafts.size() + 1);
    r.rows.push_back(hist.back());
    r.rows.insert(r.rows.end(), drafts.begin(), drafts.end());
    const auto t0 = std::chrono::steady_clock::now();
    r.o = fwd.verify(r.rows);
    st.verify_ms += ms_since(t0);
    r.n = 1;
    while (r.n < (int) r.rows.size() && r.rows[(size_t) r.n] == r.o[(size_t) r.n - 1]) ++r.n;
    ++st.rounds;
    st.drafts += (long) drafts.size();
    st.stood += r.n - 1;
    if (std::getenv("CHONK_SPEC_TRACE"))
        std::fprintf(stderr, "round pos=%d T=%zu n=%d o0=%d\n", (int) hist.size() - 1, r.rows.size(), r.n,
                     r.o.empty() ? -1 : r.o[0]);
    return r;
}

// keep the first `used` rows of the window: the forward's state, the sequence's tokens, and the history the next
// window drafts from (the fed tokens and the correction last).  Nothing emitted (a STOP between the window and its
// tokens): abandon the window, which leaves the sequence where it was.
void commit_round(fnx::chonk::Forward& fwd, Seq& seq, std::vector<int>& hist, const Round& r, int used, int& pos) {
    fwd.commit(used);
    if (used == 0) return;
    seq.ids.insert(seq.ids.end(), r.rows.begin(), r.rows.begin() + used);
    hist.insert(hist.end(), r.rows.begin() + 1, r.rows.begin() + used);
    hist.push_back(r.o[(size_t) used - 1]);
    pos += used;
    if (pos % CKPT_EVERY == 0) ckpt_here(fwd, seq, pos, false);
}

// The sequential path feeds a token before it emits the next one, so it ends with every reply token fed (the last one
// included, unless it is EOS or the context is full), and that is what the next request's reuse compares seq.ids with.
// A window leaves its last correction unfed (it is the next window's first row): feed it here, at the request's end.
void feed_last(fnx::chonk::Forward& fwd, Seq& seq, int last, int& pos, int max_ctx) {
    if (last < 0 || last == EOS || pos >= max_ctx) return;
    fwd.token(last, pos++);
    seq.ids.push_back(last);
    if (pos % CKPT_EVERY == 0) ckpt_here(fwd, seq, pos, false);
}

// temperature > 0 is never speculated over (see the top): said once, so a run that turns it on knows why nothing sped
// up
void sampled_note(int lk, float temp) {
    static bool said = false;
    if (lk <= 0 || temp <= 0.0f || said) return;
    said = true;
    std::fprintf(stderr, "chonk_serve: temperature > 0 decodes one token at a time (no speculation): the acceptance "
                         "rule needs each row's distribution\n");
}

// one line of what the speculation did, for a run that measures it
void spec_line(const SpecStats& st, int produced) {
    if (st.rounds == 0) return;
    const double rounds = (double) st.rounds;
    std::fprintf(stderr, "spec: %ld rounds, %ld tok, %.2f tok/round, %.1f drafts/round, %.1f%% stood, verify %.2f ms\n",
                 st.rounds, (long) produced, (double) produced / rounds, (double) st.drafts / rounds,
                 100.0 * (double) st.stood / (double) std::max(1L, st.drafts), st.verify_ms);
}

// GEN: the prompt and every token on the control lines, then DONE.
void generate_solo(fnx::chonk::Forward& fwd, Seq& seq, const Request& r, Lines& in, std::mt19937& rng, int max_ctx,
                   int lk, Halt& halt) {
    int slot = -1;
    const size_t reused = plan_reuse(fwd, seq, r, slot);
    std::printf("RESUME %zu\n", reused);
    std::fflush(stdout);
    size_t prompt_tokens = 0;
    double prompt_ms = 0;
    if (!read_prompt(fwd, seq, r, reused, -1, in, prompt_ms, prompt_tokens, halt)) {
        done_line(0, prompt_tokens, prompt_ms, 0, "cancel", reused);
        return;
    }
    const auto t1 = std::chrono::steady_clock::now();
    int pos = (int) seq.ids.size();
    int produced = 0;
    std::string finish = "length";
    // a draft stands only where the verify's row produces that same greedy token; speculating a sampled request needs
    // each row's distribution (min(1, p / q)), which this forward does not put on the host (see the top)
    const bool spec = lk > 0 && r.temp <= 0.0f && !seq.ids.empty();
    sampled_note(lk, r.temp);
    if (!spec) {
        for (int s = 0; s < r.max_new; ++s) {
            halt = halt_of(in, -1);
            if (halt != Halt::none) {
                finish = "cancel";
                break;
            }
            const int id =
                    r.temp <= 0.0f ? fwd.argmax() : fwd.sample(r.temp, r.top_p, r.top_k, 0.f, draw_u(rng));
            std::printf("T %d\n", id);
            std::fflush(stdout);
            ++produced;
            if (id == EOS) {
                finish = "stop";
                break;
            }
            if (pos >= max_ctx) break;
            fwd.token(id, pos++);
            seq.ids.push_back(id);
            if (pos % CKPT_EVERY == 0) ckpt_here(fwd, seq, pos, false);
        }
    } else {
        // the reply's first token is the prompt's argmax: it was not fed yet, so it is the window's first row
        SpecStats st;
        std::vector<int> hist(seq.ids);
        int x = fwd.argmax();
        hist.push_back(x);
        bool done = false;
        int last = -1;   // the reply's last token emitted
        if (produced < r.max_new) {
            std::printf("T %d\n", x);
            std::fflush(stdout);
            ++produced;
            last = x;
            if (x == EOS) finish = "stop", done = true;
        }
        while (!done) {
            if (produced >= r.max_new || pos >= max_ctx) break;   // finish stays "length"
            halt = halt_of(in, -1);
            if (halt != Halt::none) {
                finish = "cancel";
                break;
            }
            const Round rd = spec_round(fwd, hist, lk, window_room(pos, max_ctx, produced, r.max_new), st);
            int used = 0;
            for (int j = 0; j < rd.n; ++j) {
                halt = halt_of(in, -1);
                if (halt != Halt::none) {
                    finish = "cancel";
                    done = true;
                    break;
                }
                std::printf("T %d\n", rd.o[(size_t) j]);
                std::fflush(stdout);
                last = rd.o[(size_t) j];
                ++used;
                ++produced;
                if (rd.o[(size_t) j] == EOS) {
                    finish = "stop";
                    done = true;
                    break;
                }
                if (produced >= r.max_new) {
                    done = true;
                    break;
                }
            }
            commit_round(fwd, seq, hist, rd, used, pos);
        }
        if (produced > (int) (seq.ids.size() - r.ids.size())) feed_last(fwd, seq, last, pos, max_ctx);
        if (std::getenv("CHONK_SPEC_STATS")) spec_line(st, produced);
    }
    done_line(produced, r.ids.size(), prompt_ms, ms_since(t1), finish.c_str(), reused);
}

// BGEN: the admission (prompt, first token as T, its DONE, BADM), then the rest as BT and BDONE -- tools/sfnx.cpp's
// shape, which front/server.py's generate_batched reads.
void generate_slot(fnx::chonk::Forward& fwd, Seq& seq, const Request& r, Lines& in, std::mt19937& rng, int max_ctx,
                   int lk, Halt& halt) {
    int slot = -1;
    const size_t reused = plan_reuse(fwd, seq, r, slot);
    std::printf("RESUME %zu\n", reused);   // the batched control reader ignores it and takes DONE's field
    std::fflush(stdout);
    size_t prompt_tokens = 0;
    double prompt_ms = 0;
    if (!read_prompt(fwd, seq, r, reused, r.slot, in, prompt_ms, prompt_tokens, halt)) {
        done_line(0, prompt_tokens, prompt_ms, 0, "cancel", reused);
        std::printf("BADM %d 0\n", r.slot);
        std::fflush(stdout);
        return;
    }
    if (r.ids.empty()) {
        done_line(0, 0, 0, 0, "cancel", reused);
        std::printf("BADM %d 0\n", r.slot);
        std::fflush(stdout);
        return;
    }
    const auto t1 = std::chrono::steady_clock::now();
    int id = r.temp <= 0.0f ? fwd.argmax() : fwd.sample(r.temp, r.top_p, r.top_k, 0.f, draw_u(rng));
    std::printf("T %d\n", id);
    const double first_ms = ms_since(t1);
    const bool more = id != EOS && r.max_new > 1;
    done_line(1, r.ids.size(), prompt_ms, first_ms, id == EOS ? "stop" : "length", reused);
    std::printf("BADM %d %d\n", r.slot, more ? 1 : 0);
    std::fflush(stdout);
    if (!more) return;
    int pos = (int) seq.ids.size();
    int produced = 1;
    std::string finish = "length";
    const bool spec = lk > 0 && r.temp <= 0.0f && !seq.ids.empty();
    sampled_note(lk, r.temp);
    if (!spec) {
        for (int s = 1; s < r.max_new; ++s) {
            if (pos >= max_ctx) break;
            fwd.token(id, pos++);
            seq.ids.push_back(id);
            if (pos % CKPT_EVERY == 0) ckpt_here(fwd, seq, pos, false);
            halt = halt_of(in, r.slot);
            if (halt != Halt::none) {
                finish = "cancel";
                break;
            }
            id = r.temp <= 0.0f ? fwd.argmax() : fwd.sample(r.temp, r.top_p, r.top_k, 0.f, draw_u(rng));
            std::printf("BT %d %d\n", r.slot, id);
            std::fflush(stdout);
            ++produced;
            if (id == EOS) {
                finish = "stop";
                break;
            }
        }
    } else {
        // the admitted request's first token is the window's first row, as the prompt's argmax is on the solo path
        SpecStats st;
        std::vector<int> hist(seq.ids);
        hist.push_back(id);
        bool done = false;
        int last = id;   // the first token is emitted (and its DONE sent) before this point
        while (!done) {
            if (produced >= r.max_new || pos >= max_ctx) break;
            halt = halt_of(in, r.slot);
            if (halt != Halt::none) {
                finish = "cancel";
                break;
            }
            const Round rd = spec_round(fwd, hist, lk, window_room(pos, max_ctx, produced, r.max_new), st);
            int used = 0;
            for (int j = 0; j < rd.n; ++j) {
                halt = halt_of(in, r.slot);
                if (halt != Halt::none) {
                    finish = "cancel";
                    done = true;
                    break;
                }
                std::printf("BT %d %d\n", r.slot, rd.o[(size_t) j]);
                std::fflush(stdout);
                last = rd.o[(size_t) j];
                ++used;
                ++produced;
                if (rd.o[(size_t) j] == EOS) {
                    finish = "stop";
                    done = true;
                    break;
                }
                if (produced >= r.max_new) {
                    done = true;
                    break;
                }
            }
            commit_round(fwd, seq, hist, rd, used, pos);
        }
        if (produced > (int) (seq.ids.size() - r.ids.size())) feed_last(fwd, seq, last, pos, max_ctx);
        if (std::getenv("CHONK_SPEC_STATS")) spec_line(st, produced);
    }
    std::printf("BDONE %d %d %s %.3f 0 0 0\n", r.slot, produced, finish.c_str(), ms_since(t1));
    std::fflush(stdout);
}

}  // namespace

int main(int argc, char** argv) {
    std::string model;
    std::vector<int> gpus{1, 2};
    int max_ctx = 262144;
    int batch = 0;
    // the lookup's longest offer: the draft run a window may verify past the pending token (one row more than this,
    // so the window is kSpecWinMax rows at most)
    int lk = fnx::chonk::kSpecWinMax - 1;
    for (int i = 1; i < argc; ++i) {
        const std::string a = argv[i];
        if (a == "--gpus" && i + 1 < argc) {
            gpus.clear();
            for (int t : parse_ids(argv[++i])) gpus.push_back(t);
        } else if (a == "--serve") {
            // the front's marker for a resident engine; this binary is always one
        } else if (a == "--max-context" && i + 1 < argc) {
            max_ctx = std::stoi(argv[++i]);
        } else if (a == "--batch" && i + 1 < argc) {
            batch = std::stoi(argv[++i]);
        } else if (a == "--lookup-k" && i + 1 < argc) {
            lk = std::max(0, std::stoi(argv[++i]));   // 0: decode one token at a time
        } else if (a[0] != '-' && model.empty()) {
            model = a;
        } else {
            std::fprintf(stderr, "chonk_serve: unknown argument %s\n", a.c_str());
            return 2;
        }
    }
    if (lk > fnx::chonk::kSpecWinMax - 1) {
        std::fprintf(stderr, "chonk_serve: --lookup-k %d exceeds a window (one pending row plus %d); using %d\n", lk,
                     fnx::chonk::kSpecWinMax - 1, fnx::chonk::kSpecWinMax - 1);
        lk = fnx::chonk::kSpecWinMax - 1;
    }
    if (model.empty()) {
        std::fprintf(stderr,
                     "usage: chonk_serve MODEL.gguf --gpus 1,2 [--max-context 262144] [--batch 2] [--lookup-k 15]\n");
        return 2;
    }
    // one KV state: two slots is what the queue can use (a request decoding, one admitted behind it); the front end's
    // own --batch may ask for more, and this says how many it got.
    const int slots = std::min(std::max(batch, 0), 2);

    try {
        fnx::Gguf g(model);
        const fnx::chonk::Geometry geo = fnx::chonk::read_geometry(g);
        fnx::chonk::check_tensors(g, geo);
        const fnx::chonk::CardPlan plan = fnx::chonk::plan_cards(g, geo, (int) gpus.size());
        fnx::chonk::Forward fwd(g, geo, plan, gpus, max_ctx);
        fwd.ckpt_reserve(CKPT_RING + 1);   // 8 boundaries + the keep= anchor, on the cards, ~18.4 MB each
        Seq seq;
        if (std::getenv("CHONK_DEBUG_REUSE"))
            std::fprintf(stderr, "checkpoints: %d slots x %lld B = %.1f MB a card\n", fwd.ckpt_slots(),
                         (long long) fwd.ckpt_bytes(), 1e-6 * (double) fwd.ckpt_bytes() * fwd.ckpt_slots());
        if (slots > 0) {
            std::printf("INFO engine=chonk cards=%zu model=nemochonk-95b batch_slots=%d mode=fifo\n", gpus.size(),
                        slots);
        } else {
            std::printf("INFO engine=chonk cards=%zu model=nemochonk-95b\n", gpus.size());
        }
        std::printf("READY %d stop\n", max_ctx);
        std::fflush(stdout);

        std::mt19937 rng(1234);
        Lines in(STDIN_FILENO);
        Halt halt = Halt::none;
        std::string line;
        while (halt != Halt::quit && in.next(line)) {
            const std::string cmd = command_of(line);
            if (cmd == "QUIT") break;
            if (cmd == "STOP" || cmd == "BSTOP" || cmd == "BYIELD") continue;
            const bool batched = cmd == "BGEN";
            if (cmd != "GEN" && !batched) {
                if (cmd == "GENI" || cmd == "BGENI") {   // no vision encoder behind this engine
                    std::printf("ERR %s: not supported by chonk_serve (no vision)\n", cmd.c_str());
                    std::fflush(stdout);
                }
                continue;
            }
            if (std::getenv("CHONK_DEBUG")) std::fprintf(stderr, "stdin: %s\n", line.c_str());
            Request r;
            if (!parse_request(line, batched, r)) {
                std::printf("ERR malformed %s\n", cmd.c_str());
                std::fflush(stdout);
                continue;
            }
            if (batched && (r.slot < 0 || r.slot >= slots)) {   // front/server.py's #1994 refusal, same text
                std::printf("ERR BGEN: no such free slot %d (--batch %d)\n", r.slot, slots);
                std::fflush(stdout);
                continue;
            }
            halt = Halt::none;   // this request's own halt (QUIT stays with the loop's condition below)
            const int want = r.lookup_k >= 0 ? std::min(r.lookup_k, fnx::chonk::kSpecWinMax - 1) : lk;
            if (batched) {
                generate_slot(fwd, seq, r, in, rng, max_ctx, want, halt);
            } else {
                generate_solo(fwd, seq, r, in, rng, max_ctx, want, halt);
            }
            if (halt == Halt::quit) break;
        }
    } catch (const std::exception& e) {
        std::fprintf(stderr, "chonk_serve: %s\n", e.what());
        return 1;
    }
    return 0;
}
