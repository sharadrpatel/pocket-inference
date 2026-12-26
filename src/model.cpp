#include "model.hpp"
#include "reader.hpp"

#include <algorithm>
#include <cmath>
#include <fcntl.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>

namespace pocket {

Model::Model(const std::string& path) {
    const int fd = open(path.c_str(), O_RDONLY);
    if (fd < 0) throw std::runtime_error("cannot open " + path);
    struct stat st{};
    fstat(fd, &st);
    file_bytes = static_cast<size_t>(st.st_size);
    map_ = mmap(nullptr, file_bytes, PROT_READ, MAP_PRIVATE, fd, 0);
    close(fd);
    if (map_ == MAP_FAILED) {
        map_ = nullptr;
        throw std::runtime_error("cannot map " + path);
    }

    Reader in(static_cast<const char*>(map_), file_bytes);
    if (std::string(in.take(4), 4) != "PKT1") throw std::runtime_error(path + " is not a .pkt model file");
    auto u32 = [&] { return static_cast<int>(in.get<uint32_t>()); };
    Config& c = config;
    c.dtype = static_cast<DType>(u32());
    c.vocab = u32();
    c.dim = u32();
    c.layers = u32();
    c.heads = u32();
    c.kv_heads = u32();
    c.hidden = u32();
    c.max_context = u32();
    c.bos = u32();
    c.eos = u32();
    c.im_start = u32();
    const bool tied = u32();
    c.rope_theta = in.get<float>();
    c.norm_eps = in.get<float>();
    if (c.dtype > DType::Q4 || c.heads < 1 || c.kv_heads < 1 || c.dim % c.heads || c.heads % c.kv_heads ||
        (c.dtype != DType::F32 && (c.dim % kBlock || c.hidden % kBlock)))
        throw std::runtime_error(path + " has an unsupported configuration");
    tokenizer.load(in, static_cast<uint32_t>(c.vocab));

    auto vec = [&](int n) {
        in.align(64);
        return reinterpret_cast<const float*>(in.take(size_t(n) * sizeof(float)));
    };
    auto mat = [&](int rows, int cols) {
        in.align(64);
        Matrix m{c.dtype, rows, cols, nullptr};
        m.data = in.take(m.row_bytes() * size_t(rows));
        return m;
    };
    const int kv_dim = c.kv_heads * c.head_dim();
    embedding = mat(c.vocab, c.dim);
    for (int l = 0; l < c.layers; ++l) {
        Layer layer{};
        layer.attn_norm = vec(c.dim);
        layer.wq = mat(c.dim, c.dim);
        layer.wk = mat(kv_dim, c.dim);
        layer.wv = mat(kv_dim, c.dim);
        layer.wo = mat(c.dim, c.dim);
        layer.ffn_norm = vec(c.dim);
        layer.gate = mat(c.hidden, c.dim);
        layer.up = mat(c.hidden, c.dim);
        layer.down = mat(c.dim, c.hidden);
        layers.push_back(layer);
    }
    final_norm = vec(c.dim);
    output = tied ? embedding : mat(c.vocab, c.dim);
}

Model::~Model() {
    if (map_) munmap(map_, file_bytes);
}

Session::Session(const Model& model, int context, int threads)
    : m_(model), c_(model.config), context_(std::min(context, model.config.max_context)), pool_(threads) {
    const size_t kv_dim = size_t(c_.kv_heads) * c_.head_dim();
    keys_.resize(size_t(c_.layers) * context_ * kv_dim);
    values_.resize(keys_.size());
    x_.resize(c_.dim);
    normed_.resize(c_.dim);
    q_.resize(c_.dim);
    out_.resize(c_.dim);
    up_.resize(c_.hidden);
    gate_.resize(c_.hidden);
    scores_.resize(size_t(c_.heads) * context_);
    logits_.resize(c_.vocab);

    const int half = c_.head_dim() / 2;
    rope_cos_.resize(size_t(context_) * half);
    rope_sin_.resize(size_t(context_) * half);
    for (int p = 0; p < context_; ++p)
        for (int i = 0; i < half; ++i) {
            const double angle = p / std::pow(double(c_.rope_theta), double(i) / half);
            rope_cos_[size_t(p) * half + i] = static_cast<float>(std::cos(angle));
            rope_sin_[size_t(p) * half + i] = static_cast<float>(std::sin(angle));
        }
}

void Session::rms_norm(float* out, const float* x, const float* weight) const {
    const float scale = 1.0f / std::sqrt(dot(x, x, c_.dim) / static_cast<float>(c_.dim) + c_.norm_eps);
    for (int i = 0; i < c_.dim; ++i) out[i] = x[i] * scale * weight[i];
}

// normed_ -> out_
void Session::attention(int l) {
    const Model::Layer& layer = m_.layers[l];
    const int hd = c_.head_dim(), half = hd / 2, kv_dim = c_.kv_heads * hd;
    const int shared = c_.heads / c_.kv_heads; // query heads that share one key/value head
    float* keys = &keys_[size_t(l) * context_ * kv_dim];
    float* values = &values_[size_t(l) * context_ * kv_dim];
    float* k = keys + size_t(pos_) * kv_dim;

    matvec(q_.data(), layer.wq, normed_.data(), scratch_, pool_);
    matvec(k, layer.wk, normed_.data(), scratch_, pool_);
    matvec(values + size_t(pos_) * kv_dim, layer.wv, normed_.data(), scratch_, pool_);

    // Rotary position embedding: rotate pairs (i, i + half) by an angle that depends on position.
    const float* cs = &rope_cos_[size_t(pos_) * half];
    const float* sn = &rope_sin_[size_t(pos_) * half];
    auto rotate = [&](float* v) {
        for (int i = 0; i < half; ++i) {
            const float a = v[i], b = v[i + half];
            v[i] = a * cs[i] - b * sn[i];
            v[i + half] = b * cs[i] + a * sn[i];
        }
    };
    for (int h = 0; h < c_.heads; ++h) rotate(&q_[size_t(h) * hd]);
    for (int h = 0; h < c_.kv_heads; ++h) rotate(k + h * hd);

    const float norm = 1.0f / std::sqrt(static_cast<float>(hd));
    pool_.ranges(c_.heads, [&](int begin, int end) {
        for (int h = begin; h < end; ++h) {
            const float* q = &q_[size_t(h) * hd];
            float* score = &scores_[size_t(h) * context_];
            float* mixed = &normed_[size_t(h) * hd]; // the input is no longer needed, so reuse it
            const int kv_offset = h / shared * hd;
            float peak = -INFINITY;
            for (int p = 0; p <= pos_; ++p) {
                score[p] = norm * dot(q, keys + size_t(p) * kv_dim + kv_offset, hd);
                peak = std::max(peak, score[p]);
            }
            float total = 0;
            for (int p = 0; p <= pos_; ++p) total += score[p] = std::exp(score[p] - peak);
            std::fill_n(mixed, hd, 0.0f);
            for (int p = 0; p <= pos_; ++p)
                add_scaled(mixed, values + size_t(p) * kv_dim + kv_offset, score[p] / total, hd);
        }
    });
    matvec(out_.data(), layer.wo, normed_.data(), scratch_, pool_);
}

// normed_ -> out_, as down(silu(gate(x)) * up(x))
void Session::feed_forward(int l) {
    const Model::Layer& layer = m_.layers[l];
    matvec(gate_.data(), layer.gate, normed_.data(), scratch_, pool_);
    matvec(up_.data(), layer.up, normed_.data(), scratch_, pool_);
    for (int i = 0; i < c_.hidden; ++i) up_[i] *= gate_[i] / (1.0f + std::exp(-gate_[i]));
    matvec(out_.data(), layer.down, up_.data(), scratch_, pool_);
}

const float* Session::forward(int token, bool want_logits) {
    if (pos_ >= context_) throw std::runtime_error("context is full");
    if (token < 0 || token >= c_.vocab) throw std::runtime_error("token id out of range");
    read_row(m_.embedding, token, x_.data());
    for (int l = 0; l < c_.layers; ++l) {
        rms_norm(normed_.data(), x_.data(), m_.layers[l].attn_norm);
        attention(l);
        add_scaled(x_.data(), out_.data(), 1.0f, c_.dim);
        rms_norm(normed_.data(), x_.data(), m_.layers[l].ffn_norm);
        feed_forward(l);
        add_scaled(x_.data(), out_.data(), 1.0f, c_.dim);
    }
    ++pos_;
    if (!want_logits) return nullptr;
    rms_norm(normed_.data(), x_.data(), m_.final_norm);
    matvec(logits_.data(), m_.output, normed_.data(), scratch_, pool_);
    return logits_.data();
}

} // namespace pocket
