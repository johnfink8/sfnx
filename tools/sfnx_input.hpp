// sfnx's stdin (tools/sfnx.cpp): the control lines that act at once and the queue of the rest, with the request numbers
// that tie each flag to the request it is for. Plain C++ (tools/sfnx_input_test.cpp tests it without a GPU)
#pragma once

#include <atomic>
#include <chrono>
#include <condition_variable>
#include <cstdint>
#include <cstdio>
#include <deque>
#include <iostream>
#include <mutex>
#include <string>
#include <vector>

namespace sfnx {

constexpr int MAX_SLOTS = 8;
constexpr long MAX_RAW_IDS = 1L << 24;

// a queued line and its request number (0: not a request). A request line that ends in raw=N has its token ids right
// behind it, N little-endian int32 with nothing after them
struct Line {
    std::string text;
    long n = 0;
    std::vector<int32_t> ids;
};

// the N of a request line's closing raw=N, 0: it has none, -1: one that is no count
inline long raw_count(const std::string& line) {
    const size_t at = line.rfind(" raw=");
    if (at == std::string::npos) return 0;
    const std::string v = line.substr(at + 5);
    if (v.empty() || v.size() > 9 || v.find_first_not_of("0123456789") != std::string::npos) return -1;
    const long n = std::stol(v);
    return n >= 1 && n <= MAX_RAW_IDS ? n : -1;
}

// stdin: STOP, BSTOP <slot> and BYIELD <slot> act the moment they arrive; every other line is queued with its number
// (request lines are counted in arrival order). A flag holds the number of the latest request it is for, so nothing ever
// clears it and one sent before a request's line never acts on that request, while one sent after does however long
// the request waits in the queue: STOP is for the latest request line in and no other (the front end sends a request's
// line and its STOP under one control lock, so the latest line is the request it means; an older one still queued is
// another client's), BSTOP <slot> and BYIELD <slot> for that slot's latest BGEN / BGENI, and BYIELD also for the latest
// GEN / GENI (a solo read gives way, its part read waiting in the slot named)
struct Input {
    std::mutex mu;
    std::condition_variable cv;
    std::deque<Line> lines;
    bool eof = false;
    std::string broken;   // why the input cannot be read any further (with eof; under mu)
    long seq = 0;       // request lines queued (under mu)
    long running = 0;   // the request the engine is on (begin / end; under mu), 0: none
    // the reader's own: the numbers of the latest GEN / GENI and of each slot's latest BGEN / BGENI
    long solo_seq = 0, slot_seq[MAX_SLOTS] = {};
    std::atomic<long> stop_upto{0}, solo_yield_upto{0}, bstop_upto[MAX_SLOTS], yield_upto[MAX_SLOTS];
    std::atomic<int> solo_yield_slot{-1};
    // STOP for the running request, as Session::generate takes it: set by begin() and by a STOP while it runs
    std::atomic<bool> stop_now{false};
    Input() {
        for (int i = 0; i < MAX_SLOTS; ++i) {
            bstop_upto[i] = 0;
            yield_upto[i] = 0;
        }
    }
    void run(std::istream& is = std::cin) {
        std::string line;
        while (std::getline(is, line)) {
            if (!line.empty() && line.back() == '\r') line.pop_back();
            if (line == "STOP") {
                std::lock_guard<std::mutex> lk(mu);
                stop_upto = seq;
                if (running > 0 && running == seq) stop_now = true;
                continue;
            }
            int slot = -1;
            if (std::sscanf(line.c_str(), "BSTOP %d", &slot) == 1) {
                if (slot >= 0 && slot < MAX_SLOTS) bstop_upto[slot] = slot_seq[slot];
                else std::fprintf(stderr, "sfnx: '%s': no slot %d (0..%d): nothing stopped\n", line.c_str(), slot, MAX_SLOTS - 1);
                continue;
            }
            if (std::sscanf(line.c_str(), "BYIELD %d", &slot) == 1) {
                if (slot >= 0 && slot < MAX_SLOTS) {
                    yield_upto[slot] = slot_seq[slot];
                    solo_yield_slot = slot;   // before the number: whoever sees the number sees this slot or a later one
                    solo_yield_upto = solo_seq;
                } else {
                    std::fprintf(stderr, "sfnx: '%s': no slot %d (0..%d): nothing yields\n", line.c_str(), slot, MAX_SLOTS - 1);
                }
                continue;
            }
            const std::string cmd = line.substr(0, line.find(' '));
            const bool request = cmd == "GEN" || cmd == "GENI" || cmd == "BGEN" || cmd == "BGENI";
            std::vector<int32_t> ids;
            if (request) {
                const long raw = raw_count(line);
                if (raw > 0) {
                    ids.resize((size_t) raw);
                    is.read(reinterpret_cast<char*>(ids.data()), (std::streamsize) (ids.size() * sizeof(int32_t)));
                }
                // what follows can no longer be told from token ids
                if (raw < 0 || (raw > 0 && !is)) {
                    std::lock_guard<std::mutex> lk(mu);
                    broken = cmd + (raw < 0 ? ": raw= is not a number of token ids" : ": the input ended inside the token ids");
                    eof = true;
                    cv.notify_one();
                    return;
                }
            }
            std::lock_guard<std::mutex> lk(mu);
            long n = 0;
            if (request) {
                n = ++seq;
                if (cmd == "GEN" || cmd == "GENI") solo_seq = n;
                else if (std::sscanf(line.c_str() + cmd.size(), " %d", &slot) == 1 && slot >= 0 && slot < MAX_SLOTS)
                    slot_seq[slot] = n;
            }
            lines.push_back({line, n, std::move(ids)});
            cv.notify_one();
        }
        std::lock_guard<std::mutex> lk(mu);
        eof = true;
        cv.notify_one();
    }
    // the next queued line: waiting for one (at most `most`) when wait, else only if one is there
    bool next(Line& line, bool wait, std::chrono::milliseconds most = std::chrono::milliseconds::max()) {
        std::unique_lock<std::mutex> lk(mu);
        if (wait && most == std::chrono::milliseconds::max()) cv.wait(lk, [&] { return !lines.empty() || eof; });
        else if (wait) cv.wait_for(lk, most, [&] { return !lines.empty() || eof; });
        if (lines.empty()) return false;
        line = std::move(lines.front());
        lines.pop_front();
        return true;
    }
    bool closed() {
        std::lock_guard<std::mutex> lk(mu);
        return eof && lines.empty();
    }
    std::string why_broken() {
        std::lock_guard<std::mutex> lk(mu);
        return broken;
    }
    // the engine starts on request n / is done with it (stop_now follows STOP for it in between)
    void begin(long n) {
        std::lock_guard<std::mutex> lk(mu);
        running = n;
        stop_now = stop_upto == n;
    }
    void end() {
        std::lock_guard<std::mutex> lk(mu);
        running = 0;
        stop_now = false;
    }
    bool bstopped(int slot, long n) const { return bstop_upto[slot] >= n; }
    bool yielded(int slot, long n) const { return yield_upto[slot] >= n; }
    // the slot a BYIELD named for solo request n, -1: none came for it
    int solo_yield(long n) const { return solo_yield_upto >= n ? solo_yield_slot.load() : -1; }
};

// begin() for a request, end() however its handling returns
struct Running {
    Input& in;
    Running(Input& i, long n) : in(i) { in.begin(n); }
    ~Running() { in.end(); }
};

}  // namespace sfnx
