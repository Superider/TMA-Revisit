// Granite 3.3 2B research harness. All modes use the normal llama.cpp graph.
#include "llama.h"
#include "ggml-backend.h"
#include <algorithm>
#include <chrono>
#include <cmath>
#include <fstream>
#include <iostream>
#include <stdexcept>
#include <string>
#include <vector>

using namespace std;
constexpr int layers = 40, width = 8192;
struct Stats {
    vector<double> energy = vector<double>(layers * width);
    int count[layers] = {};
    vector<unsigned char> mask;
    ofstream * trace = nullptr;
};

static bool capture(ggml_tensor * t, bool ask, void * user) {
    string name = t->name;
    if (name.find("ffn_swiglu-") != 0) return false;
    if (ask) return true;
    int layer = stoi(name.substr(name.find('-') + 1));
    if (layer < 0 || layer >= layers || t->ne[0] != width ||
        t->type != GGML_TYPE_F32 || !ggml_is_contiguous(t)) abort();
    auto & s = *static_cast<Stats *>(user);
    vector<float> h(ggml_nelements(t));
    ggml_backend_tensor_get(t, h.data(), 0, h.size() * sizeof(float));
    if (s.trace) {
        int n = int(h.size() / width);
        s.trace->write((char *)&layer, 4);
        s.trace->write((char *)&n, 4);
        s.trace->write((char *)h.data(), h.size() * sizeof(float));
    }
    if (!s.mask.empty()) {
        auto keep = s.mask.data() + layer * width;
        for (size_t i = 0; i < h.size(); ++i)
            if (!keep[i % width]) h[i] = 0;
        ggml_backend_tensor_set(t, h.data(), 0, h.size() * sizeof(float));
    }
    for (size_t i = 0; i < h.size(); ++i)
        s.energy[layer * width + i % width] += double(h[i]) * h[i];
    s.count[layer] += int(h.size() / width);
    return true;
}

int main(int argc, char ** argv) try {
    if (argc < 5 || argc > 6) throw runtime_error("probe capture|trace|logits|speed|choice model.gguf corpus.txt output [masks]");
    string mode = argv[1];
    if (mode != "capture" && mode != "logits" && mode != "speed" && mode != "choice" && mode != "trace") throw runtime_error("mode");
    const bool masked = argc == 6;
    const bool observe = masked || mode == "capture" || mode == "trace";
    if (masked && mode != "logits") throw runtime_error("masks require logits");
    ifstream masks;
    if (masked) {
        masks.open(argv[5], ios::binary);
        if (!masks || masks.peek() == EOF) throw runtime_error("missing masks");
    }
    ifstream input(argv[3]);
    if (!input) throw runtime_error("missing input");
    if (ifstream(argv[4]).good()) throw runtime_error("output exists");
    llama_backend_init();
    auto mp = llama_model_default_params();
    mp.n_gpu_layers = 99;
    auto * model = llama_model_load_from_file(argv[2], mp);
    if (!model || llama_model_n_layer(model) != layers) throw runtime_error("model");
    Stats stats;
    auto cp = llama_context_default_params();
    cp.n_ctx = 4096;
    cp.n_batch = cp.n_ubatch = 512;
    cp.flash_attn_type = LLAMA_FLASH_ATTN_TYPE_ENABLED;
    if (observe) {
        cp.cb_eval = capture;
        cp.cb_eval_user_data = &stats;
    }
    auto * ctx = llama_init_from_model(model, cp);
    if (!ctx) throw runtime_error("context");
    auto * vocab = llama_model_get_vocab(model);
    int nv = llama_vocab_n_tokens(vocab);
    int pass = 0;
    do {
        string path = argv[4];
        if (masked) {
            path += "." + to_string(pass++);
            if (ifstream(path).good()) throw runtime_error("mask output exists");
            stats.mask.resize(layers * width);
            masks.read((char *)stats.mask.data(), stats.mask.size());
            if (!masks || *max_element(stats.mask.begin(), stats.mask.end()) > 1)
                throw runtime_error("invalid binary mask");
            fill_n(stats.count, layers, 0);
            input.clear();
            input.seekg(0);
        }
        ofstream out(path, ios::binary);
        out.exceptions(ios::badbit | ios::failbit);
        if (mode == "trace") stats.trace = &out;
        int total = 0, lines = 0;
        string text;
        while (getline(input, text)) {
            if (!text.empty() && text.back() == '\r') text.pop_back();
            if (text.empty()) continue;
            vector<llama_token> ids(512);
            int n = llama_tokenize(vocab, text.data(), int(text.size()), ids.data(), 512, true, false);
            if (n < 2) throw runtime_error("each line must have 2 to 512 tokens");
            llama_memory_clear(llama_get_memory(ctx), true);
            auto batch = llama_batch_get_one(ids.data(), n);
            vector<int8_t> mask(n, 1);
            if (mode == "logits" || observe) batch.logits = mask.data();
            if (llama_decode(ctx, batch)) throw runtime_error("prefill");
            if (mode == "logits") {
                out.write((char *)&nv, 4);
                out.write((char *)&n, 4);
                out.write((char *)ids.data(), n * 4);
                out.write((char *)llama_get_logits(ctx), size_t(n-1) * nv * 4);
            } else if (mode == "choice") {
                auto * v = llama_get_logits_ith(ctx, -1);
                for (char c : string("ABCD")) {
                    string label = string(" ") + c;
                    llama_token id;
                    if (llama_tokenize(vocab, label.data(), 2, &id, 1, false, false) != 1)
                        throw runtime_error("label must be one token");
                    out << v[id] << (c == 'D' ? '\n' : ' ');
                }
            } else if (mode == "speed") {
                auto next = [&]() {
                    auto * v = llama_get_logits_ith(ctx, -1);
                    return llama_token(max_element(v, v + nv) - v);
                };
                llama_token tok = next();
                auto start = chrono::steady_clock::now();
                for (int i = 0; i < 96; ++i) {
                    if (llama_decode(ctx, llama_batch_get_one(&tok, 1))) throw runtime_error("decode");
                    tok = next();
                }
                double sec = chrono::duration<double>(chrono::steady_clock::now() - start).count();
                if (lines) out << n << " 96 " << sec << "\n"; // first prompt warms up
            }
            total += n;
            ++lines;
        }
        if (lines < 1 || (mode == "speed" && lines < 2)) throw runtime_error("insufficient prompts");
        if (observe) {
            for (int n : stats.count) {
                if (n != total) throw runtime_error("incomplete activation capture " + to_string(n));
            }
            if (mode == "capture")
                out.write((char *)stats.energy.data(), stats.energy.size() * sizeof(double));
        }
        cout << lines << " sequences, " << total << " input tokens\n";
        out.close();
    } while (masked && masks.peek() != EOF);
    llama_free(ctx);
    llama_model_free(model);
    llama_backend_free();
    return 0;
} catch (const exception & e) {
    cerr << e.what() << endl;
    return 1;
}
