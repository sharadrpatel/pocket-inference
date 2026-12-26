#pragma once
#include "kernels.hpp"
#include "tokenizer.hpp"

#include <memory>
#include <string>
#include <vector>

namespace pocket {

struct Config {
    DType dtype;
    int vocab, dim, layers, heads, kv_heads, hidden, max_context;
    int bos, eos, im_start; // token ids used by the chat template
    float rope_theta, norm_eps;
    int head_dim() const { return dim / heads; }
};

// The weights. Memory-mapped, so loading is instant and several processes can share them.
class Model {
public:
    explicit Model(const std::string& path);
    ~Model();
    Model(const Model&) = delete;
    Model& operator=(const Model&) = delete;

    struct Layer {
        const float* attn_norm;
        Matrix wq, wk, wv, wo;
        const float* ffn_norm;
        Matrix gate, up, down;
    };

    Config config{};
    Tokenizer tokenizer;
    Matrix embedding{}, output{};
    const float* final_norm = nullptr;
    std::vector<Layer> layers;
    size_t file_bytes = 0;

private:
    void* map_ = nullptr;
};

// One conversation: the KV cache plus working buffers.
class Session {
public:
    Session(const Model& model, int context, int threads);

    // Processes one token and returns the scores for the next one (vocab entries).
    // Pass want_logits=false inside a prompt to skip the expensive output layer.
    const float* forward(int token, bool want_logits = true);

    void reset() { pos_ = 0; }
    int position() const { return pos_; }
    int context() const { return context_; }

private:
    void attention(int layer);
    void feed_forward(int layer);
    void rms_norm(float* out, const float* x, const float* weight) const;

    const Model& m_;
    const Config& c_;
    int context_, pos_ = 0;
    Pool pool_;
    // Keys and values of every past token, [layer][position][kv_heads * head_dim].
    std::vector<float> keys_, values_;
    std::vector<float> rope_cos_, rope_sin_; // [position][head_dim / 2]
    std::vector<float> x_, normed_, q_, out_, up_, gate_, scores_, logits_;
    std::vector<Q8Block> scratch_;
};

} // namespace pocket
