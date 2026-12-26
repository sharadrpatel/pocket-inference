#pragma once
#include <algorithm>
#include <atomic>
#include <cstdint>
#include <functional>
#include <thread>
#include <vector>

namespace pocket {

// One token needs a few hundred parallel sections of roughly 50 microseconds each.
// Putting threads to sleep and waking them would cost about as much as the work, so
// idle threads spin briefly before sleeping.
class Pool {
public:
    explicit Pool(int threads) : size_(std::max(threads, 1)) {
        for (int i = 1; i < size_; ++i) workers_.emplace_back([this, i] { loop(i); });
    }
    ~Pool() {
        stop_ = true;
        generation_.fetch_add(1, std::memory_order_release);
        generation_.notify_all();
        for (auto& w : workers_) w.join();
    }
    Pool(const Pool&) = delete;
    Pool& operator=(const Pool&) = delete;

    int size() const { return size_; }

    // Splits [0, n) into one contiguous range per thread and calls f(begin, end) on each.
    void ranges(int n, const std::function<void(int, int)>& f) {
        if (size_ == 1 || n < size_) return f(0, n);
        job_ = &f;
        n_ = n;
        pending_.store(size_ - 1, std::memory_order_relaxed);
        generation_.fetch_add(1, std::memory_order_release);
        generation_.notify_all();
        f(0, n / size_);
        for (int spins = 0; pending_.load(std::memory_order_acquire) != 0;)
            if (++spins > kSpins) std::this_thread::yield();
    }

private:
    static constexpr int kSpins = 20000;

    void loop(int index) {
        uint32_t seen = 0;
        for (;;) {
            for (int spins = 0; generation_.load(std::memory_order_acquire) == seen;)
                if (++spins > kSpins) generation_.wait(seen, std::memory_order_acquire);
            ++seen;
            if (stop_) return;
            const int begin = static_cast<int>(int64_t(n_) * index / size_);
            const int end = static_cast<int>(int64_t(n_) * (index + 1) / size_);
            (*job_)(begin, end);
            pending_.fetch_sub(1, std::memory_order_release);
        }
    }

    int size_;
    std::vector<std::thread> workers_;
    std::atomic<uint32_t> generation_{0};
    std::atomic<int> pending_{0};
    std::atomic<bool> stop_{false};
    const std::function<void(int, int)>* job_ = nullptr;
    int n_ = 0;
};

} // namespace pocket
