// Nano's loader contract (src/nano_model.cpp) on the CPU, against the layouts of the files people download
// (data/nano-layout: Unsloth's UD-Q4_K_XL with its draft GGUF, ggml-org's MXFP4 with the draft block inside), on every
// card count, and against those layouts broken one way at a time, each refused with its own reason.
//   make FNX_MODEL=nano bin/nano_contract_test && bin/nano_contract_test
#include "../src/nano_layout.hpp"
#include "../src/nano_index.hpp"
#include "../src/nano_model.hpp"

#include <cstdio>
#include <functional>
#include <stdexcept>
#include <string>

using namespace fnx;
using namespace fnx::nano;

namespace {

int fails = 0;
void failed(const std::string& what) {
    std::printf("FAIL: %s\n", what.c_str());
    ++fails;
}

const std::string DIR = std::string(FNX_DIR) + "/data/nano-layout/";
// Mistral's params.json hybrid_layer_pattern, M-M-M*EMEMEM*E...EMEM-M-, in the plan's letters
const std::string PAT = "G-G-G.AEGEGEG.AEGEGEGEG.AEGEGEGEG.AEGEGEGEG.AEGEGEGEG.AEGEGEGEG.AEGEGEG.AEGEG-G-";

void passes(const std::string& name, const Layout& m, const Layout* d, int ncard, Draft want_draft) {
    try {
        const Plan p = plan(m, d, ncard);
        if (p.pattern() != PAT) failed(name + ": pattern " + p.pattern());
        if (p.draft != want_draft) failed(name + ": the draft block's source");
        if ((int) p.cards.size() != ncard) failed(name + ": " + std::to_string(p.cards.size()) + " cards");
        int gh = 0, q = 0, fe = 0, fd = 0, v = 0;
        for (const CardSplit& c : p.cards) {
            if (c.gh0 != gh || c.q0 != q || c.fe0 != fe || c.fd0 != fd || c.v0 != v) failed(name + ": the cards' runs do not join");
            if (c.gh1 <= c.gh0 || c.q1 <= c.q0 || c.fe1 <= c.fe0 || c.fd1 <= c.fd0 || c.fe0 % 32 || c.fd0 % 32)
                failed(name + ": an empty or unaligned run");
            gh = c.gh1, q = c.q1, fe = c.fe1, fd = c.fd1, v = c.v1;
        }
        if (gh != GH || q != NQH || fe != FFE || fd != FFD || v != VOCAB) failed(name + ": the runs do not cover the model");
    } catch (const std::exception& e) {
        failed(name + ": refused: " + e.what());
    }
}

void refused(const std::string& name, const Layout& m, const Layout* d, int ncard, const std::string& want) {
    try {
        plan(m, d, ncard);
        failed(name + ": passed, want '" + want + "'");
    } catch (const std::exception& e) {
        if (std::string(e.what()).find(want) == std::string::npos)
            failed(name + ": refused without '" + want + "': " + e.what());
    }
}

}  // namespace

int main() {
    if (index_begin(0) != 0 || index_begin(3) != 2048) failed("incomplete index partition");
    for (int i = 0; i < 3; ++i) {
        int rows = index_begin(i + 1) - index_begin(i);
        if (index_begin(i) % 16 || (rows != 672 && rows != 688)) failed("misaligned index partition");
    }
    if (index_peer(2047, 65536) || index_peer(2048, 10239) || !index_peer(2048, 10240) ||
        !index_peer(2048, 524288) || !index_narrow(65536) || index_narrow(65537)) failed("wrong index exchange boundary");
    for (int capacity : {2049, 8193, 32768, 524287, 524288}) {
        const int allocated = std::min(2048, (1 << 24) / capacity / 16 * 16);
        for (int end = IDX_TOP + 1; end <= capacity; ++end) {
            const auto batch = score_batch(end, capacity, allocated, 2048, 16);
            if (batch.width < end || batch.width > capacity || batch.rows < allocated || batch.rows > 2048 ||
                batch.rows % 16 || (size_t) batch.rows * batch.width > (size_t) allocated * capacity) {
                failed("index score batch exceeds scratch or loses rows");
                break;
            }
        }
    }
    try {
        score_batch(4097, 4096, 32, 2048, 16);
        failed("index score past context accepted");
    } catch (const std::invalid_argument&) {
    }
    try {
        const Layout us = read_layout(DIR + "unsloth-UD-Q4_K_XL.txt");
        const Layout ud = read_layout(DIR + "unsloth-mtp-Q8_0.txt");
        const Layout go = read_layout(DIR + "ggml-org-MXFP4.txt");
        for (int n : {2, 3, 4, 6, 8}) {
            const std::string c = " on " + std::to_string(n) + " cards";
            passes("Unsloth with its draft GGUF" + c, us, &ud, n, Draft::FILE);
            passes("Unsloth alone" + c, us, nullptr, n, Draft::NONE);
            passes("ggml-org" + c, go, nullptr, n, Draft::MAIN);
        }

        // three cards as the plan in .wt has them: GDP heads 8/8/8, query heads 6/5/5, the experts' FF 43/43/42 blocks
        const Plan p3 = plan(us, &ud, 3);
        const int want[3][6] = {{0, 8, 0, 6, 0, 1376}, {8, 16, 6, 11, 1376, 2752}, {16, 24, 11, 16, 2752, 4096}};
        for (int s = 0; s < 3; ++s) {
            const CardSplit& c = p3.cards[(size_t) s];
            if (c.gh0 != want[s][0] || c.gh1 != want[s][1] || c.q0 != want[s][2] || c.q1 != want[s][3] ||
                c.fe0 != want[s][4] || c.fe1 != want[s][5] || c.fd1 - c.fd0 != FFD / 3)
                failed("three cards: card " + std::to_string(s) + "'s split");
        }
        // UD-Q4_K_XL is 53.3 GB of weights, 0.86 GB of them the embeddings left in host memory: about 17 GiB a card
        for (const CardSplit& c : p3.cards)
            if (c.bytes < (size_t) 16 << 30 || c.bytes > (size_t) 18 << 30)
                failed("three cards: card bytes " + std::to_string(c.bytes));

        auto broken = [&](const std::string& name, const std::function<void(Layout&, Layout&)>& f, const std::string& msg,
                          int ncard = 3) {
            Layout m = us, d = ud;
            f(m, d);
            refused(name, m, &d, ncard, msg);
        };
        broken("Q4_K experts", [](Layout& m, Layout&) { m.tensors["blk.4.ffn_up_exps.weight"].type = T_Q4_K; },
               "blk.4.ffn_up_exps.weight is Q4_K, want MXFP4");
        broken("a missing norm", [](Layout& m, Layout&) { m.tensors.erase("blk.5.ssm_norm.weight"); },
               "no tensor blk.5.ssm_norm.weight");
        broken("a tensor it does not know", [](Layout& m, Layout&) { m.tensors["blk.3.attn_q_norm.weight"] = {T_F32, {256, 1, 1, 1}}; },
               "blk.3.attn_q_norm.weight (F32 [256]) is not one the engine knows");
        broken("a GDP query of attention's width", [](Layout& m, Layout&) { m.tensors["blk.0.attn_q.weight"].ne[1] = 4096; },
               "blk.0.attn_q.weight is [3072, 4096], want [3072, 3072]");
        broken("a block with both FFNs", [](Layout& m, Layout&) { m.arrays["nemochonk.feed_forward_length"][4] = FFD; },
               "block 4: both a dense FFN and experts");
        broken("the router's bias on the logits", [](Layout& m, Layout&) { m.strs["nemochonk.router_bias_space"] = "logit"; },
               "router_bias_space is 'logit', want 'score'");
        broken("a GDP decay floor", [](Layout& m, Layout&) {
                   m.keys.insert("nemochonk.ssm.decay_min");
                   m.floats["nemochonk.ssm.decay_min"] = -5;
               }, "ssm.decay_min is set");
        broken("a key the engine does not read", [](Layout& m, Layout&) {
                   m.keys.insert("nemochonk.attn_logit_softcapping");
                   m.floats["nemochonk.attn_logit_softcapping"] = 30;
               }, "nemochonk.attn_logit_softcapping: a key the engine does not read");
        broken("a float array the engine does not read", [](Layout& m, Layout&) { m.keys.insert("nemochonk.rope.dimension_sections"); },
               "nemochonk.rope.dimension_sections: a key the engine does not read");
        broken("a draft block without its routed path's norm", [](Layout&, Layout& d) { d.tensors.erase("blk.40.ffn_pre_exp_norm.weight"); },
               "no tensor blk.40.ffn_pre_exp_norm.weight");
        broken("a block count past int", [](Layout& m, Layout&) { m.ints["nemochonk.block_count"] = (int64_t(1) << 32) + 40; },
               "block_count = 4294967336: the engine takes 1 to 64 trunk blocks");
        broken("a negative block count", [](Layout& m, Layout&) { m.ints["nemochonk.block_count"] = -1; },
               "block_count = -1: the engine takes 1 to 64 trunk blocks");
        broken("eight experts a token", [](Layout& m, Layout&) { m.ints["nemochonk.expert_used_count"] = 8; },
               "expert_used_count = 8, want 10");
        broken("another architecture", [](Layout& m, Layout&) { m.strs["general.architecture"] = "qwen35moe"; },
               "general.architecture is 'qwen35moe', want 'nemochonk'");
        broken("an attention block with two K/V heads", [](Layout& m, Layout&) { m.arrays["nemochonk.attention.head_count_kv"][3] = 2; },
               "block 3: head_count_kv 2, want 0 (GDP) or 1 (MQA)");
        broken("five cards", [](Layout&, Layout&) {}, "FNX_NCARD=5", 5);
        broken("a draft GGUF of other blocks", [](Layout&, Layout& d) { d.arrays["nemochonk.attention.head_count_kv"][2] = 1; },
               "attention.head_count_kv: block 2 differs from the main GGUF's");
        broken("a draft GGUF's head of another type", [](Layout&, Layout& d) { d.tensors["output.weight"].type = T_BF16; },
               "output.weight is BF16, the main GGUF's Q8_0");
        broken("a draft GGUF missing its projection", [](Layout&, Layout& d) { d.tensors.erase("blk.40.nextn.eh_proj.weight"); },
               "draft GGUF: draft GGUF: no tensor blk.40.nextn.eh_proj.weight");
        broken("a draft GGUF of another eps", [](Layout&, Layout& d) { d.floats["nemochonk.attention.layer_norm_rms_epsilon"] = 1e-6; },
               "layer_norm_rms_epsilon: differs from the main GGUF's");
        // the layout reader: a number past int64 or with text after it is refused, never read short
        for (const char* line : {"t x Q8_0 3072 1536 1 18446744073709551615", "t x Q8_0 3072 15x36",
                                 "kv nemochonk.block_count int 40 junk", "kv a ints 1 2 99999999999999999999"}) {
            const std::string f = std::string(FNX_DIR) + "/bin/nano_layout_bad.txt";
            std::FILE* o = std::fopen(f.c_str(), "w");
            if (!o) throw std::runtime_error("cannot write " + f);
            std::fprintf(o, "%s\n", line);
            std::fclose(o);
            try {
                read_layout(f);
                failed(std::string("layout line read: ") + line);
            } catch (const std::runtime_error&) {
            }
        }
        refused("two draft blocks", go, &ud, 3, "carries a draft block (nextn_predict_layers 1) and a draft GGUF was given too");
    } catch (const std::exception& e) {
        failed(std::string("threw: ") + e.what());
    }
    if (fails) {
        std::printf("nano_contract_test: %d failed\n", fails);
        return 1;
    }
    std::printf("nano_contract_test: ok\n");
    return 0;
}
