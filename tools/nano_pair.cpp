// Compare two builds using the same follow-up logits and seeded continuations.
#include "../src/engine.hpp"
#include "../src/session.hpp"
#include "ref_tokens.hpp"
#include <chrono>
#include <cmath>
#include <fstream>
#include <iostream>

using namespace fnx;

int main(int argc, char** argv) try {
    if (argc != 4) throw std::runtime_error("nano_pair MODEL.gguf MTP.gguf OUTPUT_PREFIX");
    const std::string tag = argv[3];
    auto tape = ref_tokens("ref/nano_long6k.bin");
    const auto prompt = ref_tokens("ref/nano_prose.bin");
    const int after = tape.at(4096);
    tape.resize(4096);
    Model m(argv[1]);
    const Mtp mtp(m, argv[2], "");
    Engine e(m, 16384, 1);
    e.mtp_attach(mtp);
    std::ofstream logits(tag + ".logits", std::ios::binary), output(tag + ".tokens");
    for (auto f : {&logits, &output}) f->exceptions(std::ios::failbit | std::ios::badbit);
    double read_ms = 0, decode_ms = 0;
    for (int i = 0; i < 5; ++i) {
        e.reset();
        const auto start = std::chrono::steady_clock::now();
        e.prefill(tape, after);
        const double ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - start).count();
        if (i) read_ms += ms;
        const int x = e.window({after})[0];
        auto v = e.last_logits(1);
        for (float y : v) if (!std::isfinite(y)) throw std::runtime_error("nonfinite logit");
        logits.write((const char*) v.data(), v.size() * sizeof(float));
        std::cout << "prefill " << i << " " << ms << " " << x << std::endl;
    }
    logits.close();
    for (int seed = 0; seed <= 5; ++seed) {
        e.reset();
        Sampling smp;
        smp.temperature = 1.f;
        smp.min_p = .005f;
        smp.seed = seed;
        Session s(e, 3, 15, {}, 3);
        GenStats st;
        s.read(prompt, st);
        const int n = seed ? 512 : 128;
        s.generate(n, smp, [&](int t) { output << t << " "; }, nullptr, st);
        output << std::endl;
        if (st.generated != n) throw std::runtime_error("wrong length");
        if (seed) decode_ms += st.decode_ms;
        std::cout << "decode " << seed << " " << st.generated << " " << st.rounds << " " << st.decode_ms << " "
                  << st.verify_ms << " " << st.draft_ms << " " << st.drafts_accepted << " " << st.drafts_offered << std::endl;
    }
    output.close();
    std::cout << "prefill " << 4096 * 4000 / read_ms << " tok/s, prose " << 512 * 5000 / decode_ms << " tok/s\n";
    return 0;
} catch (const std::exception& ex) {
    std::cerr << ex.what() << std::endl;
    return 1;
}
