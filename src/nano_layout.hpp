// A Layout (src/nano_model.hpp) read back from tools/gguf_layout.py's text, so a real file's layout is checked
// without the file (data/nano-layout/*.txt, made from the first bytes of the files on the Hub).
#pragma once

#include <charconv>
#include <fstream>
#include <sstream>
#include <stdexcept>
#include <string>

#include "nano_model.hpp"

namespace fnx::nano {

inline uint32_t type_named(const std::string& name) {
    for (uint32_t t = 0; t < 64; ++t)
        if (type_name(t) == name) return t;
    throw std::runtime_error("layout: no ggml type named " + name);
}

// a word that is all of one int64, neither past its range nor followed by more text
inline int64_t whole_int(const std::string& w, const std::string& at) {
    int64_t v = 0;
    const auto r = std::from_chars(w.data(), w.data() + w.size(), v);
    if (r.ec != std::errc() || r.ptr != w.data() + w.size())
        throw std::runtime_error(at + "'" + w + "' is not an int64");
    return v;
}

inline Layout read_layout(const std::string& path) {
    std::ifstream f(path);
    if (!f) throw std::runtime_error("layout: cannot open " + path);
    Layout L;
    std::string line;
    int no = 0;
    while (std::getline(f, line)) {
        ++no;
        if (line.empty()) continue;
        std::istringstream in(line);
        std::string what, name, kind;
        in >> what >> name >> kind;
        const std::string at = path + ":" + std::to_string(no) + ": ";
        if (what == "kv") {
            L.keys.insert(name);
            if (kind == "other") {
            } else if (kind == "int") {
                std::string w;
                if (!(in >> w)) throw std::runtime_error(at + "no integer");
                L.ints[name] = whole_int(w, at);
            } else if (kind == "float") {
                double v;
                if (!(in >> v)) throw std::runtime_error(at + "no float");
                L.floats[name] = v;
            } else if (kind == "str") {
                std::string v;
                std::getline(in >> std::ws, v);
                L.strs[name] = v;
            } else if (kind == "ints") {
                std::vector<int64_t> v;
                for (std::string w; in >> w;) v.push_back(whole_int(w, at));
                if (v.empty()) throw std::runtime_error(at + "an empty array");
                L.arrays[name] = v;
            } else {
                throw std::runtime_error(at + "kind '" + kind + "'");
            }
        } else if (what == "t") {
            TensorDesc d;
            d.type = type_named(kind);
            int n = 0;
            for (std::string w; in >> w;) {
                if (n == 4) throw std::runtime_error(at + "more than 4 dimensions");
                d.ne[n++] = whole_int(w, at);
            }
            if (n == 0) throw std::runtime_error(at + "no dimensions");
            L.tensors[name] = d;
        } else {
            throw std::runtime_error(at + "a line that is neither kv nor t");
        }
        // a value read whole: a number list stops at the first word that is not one, which must be the line's end
        if (kind != "str" && !(in >> std::ws).eof()) throw std::runtime_error(at + "text after the value");
    }
    return L;
}

}  // namespace fnx::nano
