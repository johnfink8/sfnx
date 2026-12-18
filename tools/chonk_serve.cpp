// bin/chonk_serve: a NemoChonk process that speaks the front end's engine protocol on stdin/stdout, so
// front/server.py (--engine sfnx) can serve it. The forward is the standalone two-card pass (chonk_forward.hpp),
// reset between requests.
//
//   bin/chonk_serve MODEL.gguf --gpus 1,2 [--max-context 262144] [--batch 2]
//
// The protocol (front/server.py): INFO key=value ...; READY <max_context> stop; per request
// `GEN <max_new>[ key=value ...] <ids>` (tokens, comma separated), `T <id>` per generated token, and
// `DONE <generated> <prompt_tokens> <prompt_ms> <decode_ms> <finish> 0 0 0`. `STOP` cancels; `QUIT` exits.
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

int sample(const std::vector<float>& lg, float temp, float top_p, int top_k, std::mt19937& rng) {
    if (temp <= 0.0f) {
        return (int) (std::max_element(lg.begin(), lg.end()) - lg.begin());
    }
    top_k = std::min<int>(top_k <= 0 ? 50 : top_k, 200);
    std::vector<int> idx((size_t) lg.size());
    for (size_t i = 0; i < idx.size(); ++i) idx[i] = (int) i;
    std::partial_sort(idx.begin(), idx.begin() + top_k, idx.end(),
                      [&](int a, int b) { return lg[(size_t) a] > lg[(size_t) b]; });
    idx.resize((size_t) top_k);
    float mx = lg[(size_t) idx[0]];
    std::vector<float> pr(idx.size());
    double sum = 0;
    for (size_t i = 0; i < idx.size(); ++i) {
        pr[i] = std::exp((lg[(size_t) idx[i]] - mx) / temp);
        sum += pr[i];
    }
    for (float& p : pr) p = (float) (p / sum);
    // nucleus: keep the shortest prefix whose mass reaches top_p
    float acc = 0;
    size_t n = pr.size();
    for (size_t i = 0; i < pr.size(); ++i) {
        acc += pr[i];
        if (acc >= top_p) {
            n = i + 1;
            break;
        }
    }
    std::discrete_distribution<size_t> d(pr.begin(), pr.begin() + (long) n);
    return idx[d(rng)];
}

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

// `DONE`'s eight fields (front/server.py's EngineDone)
void done_line(int generated, size_t prompt_tokens, double prompt_ms, double decode_ms, const char* finish) {
    std::printf("DONE %d %zu %.3f %.3f %s 0 0 0\n", generated, prompt_tokens, prompt_ms, decode_ms, finish);
    std::fflush(stdout);
}

// the prompt, at positions 0..; PP every chunk (the front's read meter), and the halt that ends the read.  `slot` is
// -1 on the solo path.  False when a STOP ended it: prompt_tokens as far as the read got.
bool read_prompt(fnx::chonk::Forward& fwd, const Request& r, int slot, Lines& in, double& prompt_ms,
                 size_t& prompt_tokens, Halt& halt) {
    const auto t0 = std::chrono::steady_clock::now();
    for (size_t i = 0; i < r.ids.size(); i += 16) {
        const size_t n = std::min<size_t>(16, r.ids.size() - i);
        fwd.rows(r.ids.data() + i, (int) n);
        if (((i + n) & 255) == 0) {
            std::printf("PP %zu %zu\n", i + n, r.ids.size());
            std::fflush(stdout);
            prompt_tokens = i + n;
            prompt_ms = ms_since(t0);
            halt = halt_of(in, slot);
            if (halt != Halt::none) return false;
        }
    }
    prompt_tokens = r.ids.size();
    prompt_ms = ms_since(t0);
    return true;
}

// GEN: the prompt and every token on the control lines, then DONE.
void generate_solo(fnx::chonk::Forward& fwd, const Request& r, Lines& in, std::mt19937& rng, int max_ctx,
                   Halt& halt) {
    fwd.reset();
    size_t prompt_tokens = 0;
    double prompt_ms = 0;
    if (!read_prompt(fwd, r, -1, in, prompt_ms, prompt_tokens, halt)) {
        done_line(0, prompt_tokens, prompt_ms, 0, "cancel");
        return;
    }
    const auto t1 = std::chrono::steady_clock::now();
    int pos = (int) r.ids.size();
    int produced = 0;
    std::string finish = "length";
    std::vector<float> lg;
    for (int s = 0; s < r.max_new; ++s) {
        halt = halt_of(in, -1);
        if (halt != Halt::none) {
            finish = "cancel";
            break;
        }
        const int id = r.temp <= 0.0f ? fwd.argmax() : (fwd.logits(lg), sample(lg, r.temp, r.top_p, r.top_k, rng));
        std::printf("T %d\n", id);
        std::fflush(stdout);
        ++produced;
        if (id == EOS) {
            finish = "stop";
            break;
        }
        if (pos >= max_ctx) break;
        fwd.token(id, pos++);
    }
    done_line(produced, r.ids.size(), prompt_ms, ms_since(t1), finish.c_str());
}

// BGEN: the admission (prompt, first token as T, its DONE, BADM), then the rest as BT and BDONE -- tools/sfnx.cpp's
// shape, which front/server.py's generate_batched reads.
void generate_slot(fnx::chonk::Forward& fwd, const Request& r, Lines& in, std::mt19937& rng, int max_ctx,
                   Halt& halt) {
    fwd.reset();
    size_t prompt_tokens = 0;
    double prompt_ms = 0;
    if (!read_prompt(fwd, r, r.slot, in, prompt_ms, prompt_tokens, halt)) {
        done_line(0, prompt_tokens, prompt_ms, 0, "cancel");
        std::printf("BADM %d 0\n", r.slot);
        std::fflush(stdout);
        return;
    }
    if (r.ids.empty()) {
        done_line(0, 0, 0, 0, "cancel");
        std::printf("BADM %d 0\n", r.slot);
        std::fflush(stdout);
        return;
    }
    const auto t1 = std::chrono::steady_clock::now();
    std::vector<float> lg;
    int id = r.temp <= 0.0f ? fwd.argmax() : (fwd.logits(lg), sample(lg, r.temp, r.top_p, r.top_k, rng));
    std::printf("T %d\n", id);
    const double first_ms = ms_since(t1);
    const bool more = id != EOS && r.max_new > 1;
    done_line(1, r.ids.size(), prompt_ms, first_ms, id == EOS ? "stop" : "length");
    std::printf("BADM %d %d\n", r.slot, more ? 1 : 0);
    std::fflush(stdout);
    if (!more) return;
    int pos = (int) r.ids.size();
    int produced = 1;
    std::string finish = "length";
    for (int s = 1; s < r.max_new; ++s) {
        if (pos >= max_ctx) break;
        fwd.token(id, pos++);
        halt = halt_of(in, r.slot);
        if (halt != Halt::none) {
            finish = "cancel";
            break;
        }
        id = r.temp <= 0.0f ? fwd.argmax() : (fwd.logits(lg), sample(lg, r.temp, r.top_p, r.top_k, rng));
        std::printf("BT %d %d\n", r.slot, id);
        std::fflush(stdout);
        ++produced;
        if (id == EOS) {
            finish = "stop";
            break;
        }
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
        } else if (a[0] != '-' && model.empty()) {
            model = a;
        } else {
            std::fprintf(stderr, "chonk_serve: unknown argument %s\n", a.c_str());
            return 2;
        }
    }
    if (model.empty()) {
        std::fprintf(stderr, "usage: chonk_serve MODEL.gguf --gpus 1,2 [--max-context 262144] [--batch 2]\n");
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
            if (batched) {
                generate_slot(fwd, r, in, rng, max_ctx, halt);
            } else {
                generate_solo(fwd, r, in, rng, max_ctx, halt);
            }
            if (halt == Halt::quit) break;
        }
    } catch (const std::exception& e) {
        std::fprintf(stderr, "chonk_serve: %s\n", e.what());
        return 1;
    }
    return 0;
}
