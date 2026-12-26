#pragma once
#include <cstring>
#include <stdexcept>
#include <string>

namespace pocket {

// A bounds-checked cursor over the memory-mapped model file.
class Reader {
public:
    Reader(const char* data, size_t size) : data_(data), size_(size) {}

    template <class T> T get() {
        T v;
        std::memcpy(&v, take(sizeof(T)), sizeof(T));
        return v;
    }
    const char* take(size_t n) {
        if (n > size_ - pos_) throw std::runtime_error("model file is truncated or corrupt");
        const char* p = data_ + pos_;
        pos_ += n;
        return p;
    }
    void align(size_t a) { take((a - pos_ % a) % a); }
    bool at_end() const { return pos_ == size_; }

private:
    const char* data_;
    size_t size_, pos_ = 0;
};

} // namespace pocket
