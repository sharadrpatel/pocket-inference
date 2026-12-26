#include "model.hpp"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <fstream>
#include <iostream>
#include <iterator>
#include <numeric>
#include <random>
#include <sstream>
#include <stdexcept>

using namespace pocket;
using Clock = std::chrono::steady_clock;

namespace {

const char* kUsage = R"(usage: pocket <command> <model.pkt> [options]

commands
  chat          talk to the model
  generate      continue --prompt
  bench         measure generation speed
  perplexity    score the model on --file (lower is better)
  tokenize      print token ids for each line of stdin (\n and \\ are escapes)
  logits        print the scores after --prompt, one per line

options
  --prompt TEXT   --file PATH
  --tokens N      how many tokens to generate (default 200) or score
  --context N     most tokens the session can hold (default 2048)
  --threads N     (default 4)
  --temp X        0 always picks the likeliest token (default 0.2)
  --top-p X       (default 0.9)
  --seed N        (default 1)
  --no-kv         recompute the whole history for every token
  --no-simd       use plain C++ loops
)";

struct Options {
    std::string command, model, prompt = "Once upon a time", file;
    int tokens = 200, context = 2048, threads = 4;
    float temp = 0.2f, top_p = 0.9f;
    uint64_t seed = 1;
    bool kv = true;
};

Options parse(int argc, char** argv) {
    if (argc < 3) throw std::invalid_argument("need a command and a model file");
    Options o;
    o.command = argv[1];
    o.model = argv[2];
    for (int i = 3; i < argc; ++i) {
        const std::string key = argv[i];
        auto val = [&]() -> std::string {
            if (++i >= argc) throw std::invalid_argument(key + " needs a value");
            return argv[i];
        };
        if (key == "--no-kv") o.kv = false;
        else if (key == "--no-simd") set_simd(false);
        else if (key == "--prompt") o.prompt = val();
        else if (key == "--file") o.file = val();
        else if (key == "--tokens") o.tokens = std::stoi(val());
        else if (key == "--context") o.context = std::stoi(val());
        else if (key == "--threads") o.threads = std::stoi(val());
        else if (key == "--temp") o.temp = std::stof(val());
        else if (key == "--top-p") o.top_p = std::stof(val());
        else if (key == "--seed") o.seed = std::stoull(val());
        else throw std::invalid_argument("unknown option: " + key);
    }
    return o;
}

class Sampler {
public:
    Sampler(float temp, float top_p, uint64_t seed) : temp_(temp), top_p_(top_p), rng_(seed) {}

    int pick(const float* logits, int n) {
        const int best = static_cast<int>(std::max_element(logits, logits + n) - logits);
        if (temp_ <= 0) return best;
        // Keep the likeliest tokens until they cover top_p of the probability, then sample.
        // Tokens far below the peak have negligible probability, so drop them before sorting.
        cand_.clear();
        for (int i = 0; i < n; ++i) {
            const float z = (logits[i] - logits[best]) / temp_;
            if (z > -15) cand_.push_back({std::exp(z), i});
        }
        std::sort(cand_.begin(), cand_.end(), std::greater<>());
        float total = 0;
        for (auto& [p, id] : cand_) total += p;
        float kept = 0;
        size_t count = 0;
        while (count < cand_.size() && kept < top_p_ * total) kept += cand_[count++].first;
        float u = std::uniform_real_distribution<float>(0, kept)(rng_);
        for (size_t i = 0; i < count; ++i)
            if ((u -= cand_[i].first) < 0) return cand_[i].second;
        return best;
    }

private:
    float temp_, top_p_;
    std::mt19937_64 rng_;
    std::vector<std::pair<float, int>> cand_;
};

const float* feed(Session& s, const std::vector<int>& tokens) {
    const float* logits = nullptr;
    for (size_t i = 0; i < tokens.size(); ++i) logits = s.forward(tokens[i], i + 1 == tokens.size());
    return logits;
}

// Generates until the end token, the token limit or a full context.
int generate(const Model& m, Session& s, Sampler& sampler, const float* logits, int limit) {
    int made = 0;
    while (made < limit) {
        const int token = sampler.pick(logits, m.config.vocab);
        if (token == m.config.eos || token == m.config.bos || s.position() >= s.context()) break;
        std::cout << m.tokenizer.decode(token) << std::flush;
        logits = s.forward(token);
        ++made;
    }
    return made;
}

void run_generate(const Model& m, const Options& o) {
    Session s(m, o.context, o.threads);
    Sampler sampler(o.temp, o.top_p, o.seed);
    const std::vector<int> prompt = m.tokenizer.encode(o.prompt);
    if (prompt.empty()) throw std::invalid_argument("the prompt is empty");
    std::cout << o.prompt << std::flush;
    const auto start = Clock::now();
    const int made = generate(m, s, sampler, feed(s, prompt), o.tokens);
    const double secs = std::chrono::duration<double>(Clock::now() - start).count();
    fprintf(stderr, "\n\n[%zu prompt + %d new tokens in %.2f s]\n", prompt.size(), made, secs);
}

void chat(const Model& m, const Options& o) {
    Session s(m, o.context, o.threads);
    Sampler sampler(o.temp, o.top_p, o.seed);
    std::vector<int> pending;
    auto say = [&](const std::string& role, const std::string& text) {
        pending.push_back(m.config.im_start);
        for (int t : m.tokenizer.encode(role + "\n" + text)) pending.push_back(t);
        pending.push_back(m.config.eos);
        for (int t : m.tokenizer.encode("\n")) pending.push_back(t);
    };
    say("system", "You are a helpful AI assistant named SmolLM, trained by Hugging Face");
    printf("Type a message, or q to quit.\n");
    for (std::string line; printf("\n> "), fflush(stdout), std::getline(std::cin, line) && line != "q";) {
        if (line.empty()) continue;
        say("user", line);
        pending.push_back(m.config.im_start);
        for (int t : m.tokenizer.encode("assistant\n")) pending.push_back(t);
        if (s.position() + static_cast<int>(pending.size()) >= s.context()) {
            printf("The conversation no longer fits. Restart, or pass a larger --context.\n");
            return;
        }
        const float* logits = feed(s, pending);
        const auto start = Clock::now();
        const int made = generate(m, s, sampler, logits, o.tokens);
        const double secs = std::chrono::duration<double>(Clock::now() - start).count();
        printf("\n[%.1f tokens/s]\n", made / secs);
        pending = {m.config.eos};
        for (int t : m.tokenizer.encode("\n")) pending.push_back(t);
    }
}

void bench(const Model& m, const Options& o) {
    Session s(m, o.context, o.threads);
    std::vector<int> history = m.tokenizer.encode(o.prompt);
    // Greedy, and end tokens are ignored, so every configuration does the same amount of work.
    const float* logits = feed(s, history);
    const auto start = Clock::now();
    for (int i = 0; i < o.tokens; ++i) {
        history.push_back(static_cast<int>(std::max_element(logits, logits + m.config.vocab) - logits));
        if (o.kv) {
            logits = s.forward(history.back());
        } else {
            s.reset();
            logits = feed(s, history);
        }
    }
    const double secs = std::chrono::duration<double>(Clock::now() - start).count();
    printf("{\"tokens_per_s\": %.3f, \"tokens\": %d, \"simd\": \"%s\", \"threads\": %d, \"kv\": %s, \"file_mb\": %.1f}\n",
           o.tokens / secs, o.tokens, simd_name(), o.threads, o.kv ? "true" : "false", m.file_bytes / 1e6);
}

std::string read_file(const std::string& path) {
    std::ifstream f(path, std::ios::binary);
    if (!f) throw std::runtime_error("cannot open " + path);
    return {std::istreambuf_iterator<char>(f), {}};
}

void perplexity(const Model& m, const Options& o) {
    std::vector<int> t = m.tokenizer.encode(read_file(o.file));
    const int n = std::min({static_cast<int>(t.size()) - 1, o.tokens, o.context});
    if (n < 1) throw std::runtime_error("not enough text to score");
    Session s(m, o.context, o.threads);
    double loss = 0;
    for (int i = 0; i < n; ++i) {
        const float* logits = s.forward(t[i]);
        const float peak = *std::max_element(logits, logits + m.config.vocab);
        double total = 0;
        for (int v = 0; v < m.config.vocab; ++v) total += std::exp(logits[v] - peak);
        loss -= logits[t[i + 1]] - peak - std::log(total);
    }
    printf("{\"perplexity\": %.4f, \"tokens\": %d}\n", std::exp(loss / n), n);
}

void tokenize(const Model& m) {
    for (std::string line; std::getline(std::cin, line);) {
        std::string text;
        for (size_t i = 0; i < line.size(); ++i) {
            if (line[i] == '\\' && i + 1 < line.size()) text += line[++i] == 'n' ? '\n' : line[i];
            else text += line[i];
        }
        const char* sep = "";
        for (int t : m.tokenizer.encode(text)) printf("%s%d", sep, t), sep = " ";
        printf("\n");
    }
}

} // namespace

int main(int argc, char** argv) {
    try {
        const Options o = parse(argc, argv);
        const Model m(o.model);
        if (o.command == "chat") chat(m, o);
        else if (o.command == "generate") run_generate(m, o);
        else if (o.command == "bench") bench(m, o);
        else if (o.command == "perplexity") perplexity(m, o);
        else if (o.command == "tokenize") tokenize(m);
        else if (o.command == "logits") {
            Session s(m, o.context, o.threads);
            const float* logits = feed(s, m.tokenizer.encode(o.prompt));
            if (!logits) throw std::invalid_argument("the prompt is empty");
            for (int i = 0; i < m.config.vocab; ++i) printf("%.6f\n", logits[i]);
        } else throw std::invalid_argument("unknown command: " + o.command);
    } catch (const std::exception& e) {
        fprintf(stderr, "error: %s\n\n%s", e.what(), kUsage);
        return 1;
    }
}
