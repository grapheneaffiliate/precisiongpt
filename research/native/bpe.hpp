#pragma once
#include <algorithm>
#include <array>
#include <cstdint>
#include <fstream>
#include <filesystem>
#include <limits>
#include <string>
#include <vector>
#include <stdexcept>
#include <unordered_map>
#include <utility>

namespace precision {
inline void need(bool ok, const std::string &what) {
    if (!ok)
        throw std::runtime_error(what);
}
inline void read_exact(std::istream &f, void *dst, size_t n) {
    if (n == 0)
        return;
    need(n <= (1ULL << 31), "Unexpectedly large field");
    f.read(static_cast<char *>(dst), static_cast<std::streamsize>(n));
    need(bool(f), "Truncated file");
}
template <class T> T scalar(std::istream &s) {
    T x{};
    read_exact(s, &x, sizeof(T));
    return x;
}
inline std::string bytes(std::istream &s, size_t n) {
    std::string v(n, '\0');
    read_exact(s, v.data(), n);
    return v;
}

class BPE {
    std::vector<std::pair<uint32_t, uint8_t>> spans;
    std::unordered_map<uint32_t, std::pair<int, int>> joins;
    std::vector<std::string> vocab;
    std::array<int, 256> by{};
    uint8_t kind(uint32_t c) const {
        auto it = std::upper_bound(spans.begin(), spans.end(), c,
                                   [](uint32_t a, const auto &b) { return a < b.first; });
        return (it - 1)->second;
    }
    static uint32_t key(int l, int r) { return uint32_t(l) * 65536u + uint32_t(r); }
    void merge(const std::string &s, size_t begin, size_t end, std::vector<int> &result) const {
        need(end >= begin && end - begin <= 32768, "Word is too long");
        std::vector<int> current;
        for (size_t i = begin; i < end; i++)
            current.push_back(by[uint8_t(s[i])]);
        while (current.size() > 1) {
            int best = 50001, id = -1;
            uint32_t chosen = 0;
            for (size_t i = 1; i < current.size(); i++) {
                uint32_t k = key(current[i - 1], current[i]);
                auto item = joins.find(k);
                if (item != joins.end() && item->second.first < best) {
                    best = item->second.first;
                    id = item->second.second;
                    chosen = k;
                }
            }
            if (id < 0)
                break;
            size_t out = 0;
            for (size_t j = 0; j < current.size();) {
                if (j + 1 < current.size() && key(current[j], current[j + 1]) == chosen) {
                    current[out++] = id;
                    j += 2;
                } else {
                    current[out++] = current[j++];
                }
            }
            current.resize(out);
        }
        result.insert(result.end(), current.begin(), current.end());
    }
    void ordinary(const std::string &s, std::vector<int> &result) const {
        // GPT-2's Unicode pre-tokenizer. Keep original UTF-8 byte offsets.
        std::vector<size_t> offsets;
        std::vector<uint8_t> tags;
        for (size_t i = 0; i < s.size();) {
            offsets.push_back(i);
            uint32_t c = uint8_t(s[i++]);
            int extra = c >= 240 ? 3 : c >= 224 ? 2 : c >= 192 ? 1 : 0;
            if (extra)
                c &= (1u << (6 - extra)) - 1;
            for (int j = 0; j < extra; j++) {
                need(i < s.size() && (uint8_t(s[i]) & 192) == 128, "Use UTF-8 input");
                c = (c << 6) | (uint8_t(s[i++]) & 63);
            }
            need(c <= 0x10ffff, "Invalid UTF-8");
            tags.push_back(kind(c));
        }
        offsets.push_back(s.size());
        for (size_t i = 0; i < tags.size();) {
            size_t j = i;
            if (s[offsets[i]] == '\'') {
                for (const char *suffix : {"'s", "'t", "'re", "'ve", "'m", "'ll", "'d"}) {
                    size_t n = std::char_traits<char>::length(suffix);
                    if (s.compare(offsets[i], n, suffix) == 0) {
                        j = i + n;
                        break;
                    }
                }
            }
            if (i == j) {
                if (s[offsets[i]] == ' ' && i + 1 < tags.size() && tags[i + 1] != 3)
                    ++j;
                int type = tags[j++];
                while (j < tags.size() && tags[j] == type)
                    ++j;
                if (type == 3 && j < tags.size() && j - i >= 2)
                    --j;
            }
            merge(s, offsets[i], offsets[j], result);
            i = j;
        }
    }

  public:
    explicit BPE(const std::filesystem::path &path) {
        std::ifstream f(path, std::ios::binary);
        need(bool(f), "Could not open tokenizer " + path.u8string());
        need(bytes(f, 8) == "GPT2BPE1", "Unrecognized tokenizer");
        auto v = scalar<uint32_t>(f), n = scalar<uint32_t>(f), m = scalar<uint32_t>(f);
        need(v == 50257 && n == 50000 && m > 0 && m < 20000, "Invalid tokenizer dimensions");
        by.fill(-1);
        for (int j = 0; j < int(v); j++) {
            auto b = bytes(f, scalar<uint8_t>(f));
            need(!b.empty(), "Empty token");
            vocab.push_back(b);
            if (b.size() == 1)
                by[uint8_t(b.front())] = j;
        }
        for (int j : by)
            need(j >= 0, "Missing byte token");
        for (int i = 0; i < int(n); i++) {
            auto l = scalar<uint32_t>(f), r = scalar<uint32_t>(f), k = scalar<uint32_t>(f);
            need(l < v && r < v && k < v && vocab[l] + vocab[r] == vocab[k], "Invalid merge");
            joins.emplace(key(int(l), int(r)), std::make_pair(i, int(k)));
        }
        for (uint32_t i = 0; i < m; i++) {
            uint32_t start = scalar<uint32_t>(f);
            auto type = scalar<uint8_t>(f);
            need(type <= 3 && start < 0x110000u && (i ? start > spans.back().first : start == 0),
                 "Invalid Unicode range");
            spans.emplace_back(start, type);
        }
        need(f.peek() == EOF, "Trailing tokenizer bytes");
    }
    std::vector<int> encode(const std::string &text) const {
        need(text.size() <= 32768, "Prompt is too long");
        std::vector<int> r;
        const std::string special = "<|endoftext|>";
        for (size_t start = 0; start < text.size();) {
            auto end = text.find(special, start);
            ordinary(text.substr(start, end == std::string::npos ? end : end - start), r);
            if (end == std::string::npos)
                break;
            r.push_back(50256);
            start = end + special.size();
        }
        return r;
    }
    std::string decode(int id) const {
        need(id >= 0 && id < 50257, "Invalid token");
        return vocab[id];
    }
};
} // namespace precision
