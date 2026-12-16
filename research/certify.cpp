// Independent, serial interval checker for the supplied 24-switch instance.
// Compile as in certify.sh. Requires ordinary IEEE binary64 arithmetic with
// gradual underflow. No platform exp, log, SIMD dot, GEMM, or optimizer calls.
// All finite input binary64 values are interpreted as exact real dyadics.
#include <array>
#include <algorithm>
#include <cstdint>
#include <cstring>
#include <cfenv>
#include <cfloat>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <limits>
#include <cmath>
#include <numeric>
#include <stdexcept>
#include <string>
#include <vector>
#ifdef __FAST_MATH__
#error Fast math invalidates this audit
#endif
using std::array;
using std::vector;
using i64 = int64_t;
using u32 = uint32_t;
constexpr int N = 64, V = 50257, K = 24, D = 32, M = N * V, Q = 52;
constexpr double margin = 0x1p-38;
constexpr int proposed = 459204;
constexpr std::array<int, 3> finalists = {proposed, 4653508, 328132};
inline void insist(bool ok, const char *msg) {
    if (!ok)
        throw std::runtime_error(msg);
}
constexpr double inf = std::numeric_limits<double>::infinity();
inline double down(double x) { return std::nextafter(x, -inf); }
inline double up(double x) { return std::nextafter(x, inf); }
struct I {
    double l = 0, h = 0;
};
inline I one(double a) { return {a, a}; }
inline I neg(I a) { return {-a.h, -a.l}; }
inline I add(I a, I b) { return {down(a.l + b.l), up(a.h + b.h)}; }
inline I sub(I a, I b) { return {down(a.l - b.h), up(a.h - b.l)}; }
inline I mul(I a, I b) {
    const double v0 = a.l * b.l, v1 = a.l * b.h, v2 = a.h * b.l, v3 = a.h * b.h;
    return {down(std::min(std::min(v0, v1), std::min(v2, v3))),
            up(std::max(std::max(v0, v1), std::max(v2, v3)))};
}
inline I pos(I a, double s) { return {down(a.l * s), up(a.h * s)}; }    // s >= 0
inline I divpos(I a, double s) { return {down(a.l / s), up(a.h / s)}; } // s > 0
inline I divide(I a, I b) {
    insist(b.l > 0, "Denominator crosses zero");
    return mul(a, {down(1 / b.h), up(1 / b.l)});
}
inline double mag(I a) { return std::max(std::abs(a.l), std::abs(a.h)); }
inline bool valid(I a) { return std::isfinite(a.l) && std::isfinite(a.h) && a.l <= a.h; }
I expI(I a) {
    insist(valid(a) && mag(a) < 500, "exp input out of range");
    int m = 0;
    while (mag(a) > .125) {
        a = pos(a, .5);
        ++m;
    }
    // For |a| <= 1/8 the absolute degree-14 Taylor tail is at most
    // 2 (1/8)^15 / 15! < 2^-80.
    I s = one(1.);
    for (int i = 14; i >= 1; i--)
        s = add(one(1.), divpos(mul(a, s), i));
    s = add(s, {-0x1p-80, 0x1p-80});
    for (int i = 0; i < m; i++)
        s = mul(s, s);
    insist(valid(s) && s.l > 0, "Exp enclosure failed");
    return s;
}
I logI(I a) {
    // Only used for ratios near one.
    insist(a.l >= .5 && a.h <= 2, "Expected a ratio in [1/2,2]");
    const I u = divide(sub(a, one(1.)), add(a, one(1.)));
    insist(mag(u) <= .5, "log series out of range");
    const I u2 = mul(u, u);
    I total{};
    for (int j = 35; j >= 0; j--)
        total = add(divpos(one(1.), 2 * j + 1), mul(u2, total));
    // 2 * (1/2)^73 / (73 * (1 - 1/4)) < 2^-76.
    return add(pos(mul(u, total), 2), {-0x1p-76, 0x1p-76});
}
template <class T> void readN(std::istream &in, T *dst, size_t n) {
    in.read(reinterpret_cast<char *>(dst), std::streamsize(n * sizeof(T)));
    insist(bool(in), "Truncated panel data");
}
template <class T> void readV(std::istream &in, vector<T> &v) { readN(in, v.data(), v.size()); }
void input_end(std::istream &f) { insist(f.peek() == EOF && !f.bad(), "Unexpected file length"); }

struct Panel {
    vector<I> teacher, anchor;
    vector<double> center; // Row-major by position, vocabulary id and switch.
    static vector<I> normalize(std::istream &f) {
        vector<double> raw(V);
        vector<I> out(M);
        for (int n = 0; n < N; n++) {
            readV(f, raw);
            for (double x : raw)
                insist(std::isfinite(x) && std::abs(x) < 400, "Bad logit");
            const double top = *std::max_element(raw.begin(), raw.end());
            I z{};
            for (int j = 0; j < V; j++) {
                I e = expI(sub(one(raw[j]), one(top)));
                z = add(z, e);
                out[n * V + j] = e;
            }
            for (int j = 0; j < V; j++) {
                I &q = out[n * V + j];
                q = divide(q, z);
                insist(valid(q) && q.l > 0, "Softmax normalization failed");
            }
        }
        return out;
    }
    I delta(int row, int k) const {
        const double d = center[size_t(row) * K + k];
        // A one-ulp product enclosure plus the independent absolute slack.
        return {down(down(d) - margin), up(up(d) + margin)};
    }
    explicit Panel(const char *name, const char *raw) {
        std::ifstream f(name, std::ios::binary);
        insist(bool(f), "Cannot open panel");
        char sig[8];
        readN(f, sig, 8);
        insist(!std::memcmp(sig, "PROOFT24", 8), "Not this finite instance");
        u32 hdr[5];
        readN(f, hdr, 5);
        insist(hdr[0] == N && hdr[1] == V && hdr[2] == K && hdr[3] == D && hdr[4] == 39,
               "Invalid shape or dyadic exponent");
        teacher = normalize(f);
        anchor = normalize(f);
        vector<i64> a(N * K * D);
        vector<double> scales(V * K);
        vector<int8_t> wt(V * K * D);
        readV(f, a);
        readV(f, scales);
        readV(f, wt);
        input_end(f);
        for (i64 x : a)
            insist(x > -(i64(1) << 40) && x < (i64(1) << 40), "Unexpected rescaled operand");
        for (double x : scales)
            insist(x == 0. || (std::abs(x) <= 1. && std::abs(x) >= 0x1p-24), "Unexpected scale");
        center.resize(size_t(M) * K);
        for (int n = 0; n < N; n++)
            for (int j = 0; j < V; j++)
                for (int k = 0; k < K; k++) {
                    // 32 products, each below 2^47 in magnitude. The signed integer
                    // dot fits in 52 bits, so conversion to double is exact.
                    i64 dot = 0;
                    for (int l = 0; l < D; l++)
                        dot += a[(n * K + k) * D + l] * i64(wt[(j * K + k) * D + l]);
                    const double scale = std::ldexp(scales[j * K + k], -39);
                    const double v = double(dot) * scale;
                    insist(std::abs(v) <= 2., "Displacement outside expected range");
                    center[size_t(n * V + j) * K + k] = v;
                }
        if (raw) {
            std::ifstream ln(raw, std::ios::binary);
            insist(bool(ln), "Cannot open observed logit changes");
            vector<double> values(M);
            double largest = 0;
            for (int k = 0; k < K; k++) {
                readV(ln, values);
                for (int j = 0; j < M; j++) {
                    auto x = delta(j, k);
                    insist(x.l <= values[j] && values[j] <= x.h, "BLAS change outside interval");
                    largest =
                        std::max(largest, up(std::abs(values[j] - center[size_t(j) * K + k])));
                }
            }
            input_end(ln);
            std::cerr << "All " << size_t(M) * K
                      << " stored shifts enclosed. Maximum center difference " << largest << "\n";
        }
        std::cerr << "Read panel and enclosed both reference distributions.\n";
    }
    I objective_gap(int mask) const {
        I total{};
        for (int n = 0; n < N; n++) {
            I ratio{}, teacher_mean{};
            for (int j = n * V; j < (n + 1) * V; j++) {
                I step{};
                for (int k = 0; k < K; k++)
                    if ((mask >> k) & 1)
                        step = add(step, delta(j, k));
                ratio = add(ratio, mul(anchor[j], expI(step)));
                teacher_mean = add(teacher_mean, mul(teacher[j], step));
            }
            total = add(total, sub(logI(ratio), teacher_mean));
        }
        return divpos(total, N);
    }
};

using IQ = array<I, K>;
using IM = array<IQ, K>;
using ZM = array<array<i64, K>, K>;
ZM integer_floor(const Panel &p, const vector<int> &active) {
    // If H is the matrix from the binary bound, L/2^52 <= H
    // entrywise. Every bit product is nonnegative. This remains a
    // valid quadratic lower bound for every binary vector.
    const int nvar = int(active.size());
    IM H{};
    vector<IQ> c(V);
    for (int n = 0; n < N; n++) {
        IQ g{}, center{};
        for (int j = 0; j < V; j++) {
            int r = n * V + j;
            const I q = p.anchor[r], dq = sub(q, p.teacher[r]);
            for (int i = 0; i < nvar; i++) {
                I v = p.delta(r, active[i]);
                c[j][i] = v;
                center[i] = add(center[i], mul(q, v));
                g[i] = add(g[i], mul(dq, v));
            }
        }
        IM gram{};
        for (int j = 0; j < V; j++) {
            double L = 0.;
            for (int i = 0; i < nvar; i++) {
                auto &v = c[j][i];
                v = sub(v, center[i]);
                L = up(L + std::max(0., -v.l));
            }
            // Use a fixed lower weight. The quadratic form with this
            // weight is below the original one for all possible c.
            const double w = down(p.anchor[n * V + j].l / up(2. + L));
            insist(w >= 0 && std::isfinite(w), "Bad moment weight");
            for (int i = 0; i < nvar; i++) {
                I weighted = pos(c[j][i], w);
                for (int k = 0; k <= i; k++)
                    gram[i][k] = add(gram[i][k], mul(weighted, c[j][k]));
            }
        }
        double U = 0.;
        for (int i = 0; i < nvar; i++)
            for (int j = 0; j <= i; j++)
                U = up(U + (i == j ? 1. : 2.) * std::max(0., gram[i][j].h));
        double factor = down(2. / up(2. + U));
        insist(factor > 0 && factor <= 1, "Nonpositive log factor");
        for (int i = 0; i < nvar; i++) {
            H[i][i] = add(H[i][i], g[i]);
            for (int j = 0; j <= i; j++)
                H[i][j] = add(H[i][j], pos(gram[i][j], factor));
        }
        if ((n + 1) % 16 == 0)
            std::cerr << nvar << " free switches, moments " << n + 1 << " / " << N << "\n";
    }
    ZM z{};
    for (int i = 0; i < nvar; i++)
        for (int j = 0; j <= i; j++) {
            I w = divpos(H[i][j], N);
            // With all entries below 1/8, even summing 24^2 absolute
            // fixed-point coefficients is safely below 2^63.
            insist(valid(w) && mag(w) < .125, "Coefficient enclosure out of range");
            z[i][j] = z[j][i] = i64(std::floor(std::ldexp(w.l, Q)));
        }
    return z;
}

i64 conditional(const ZM &h, int forced) {
    vector<int> rest;
    array<i64, K> size{};
    for (int j = 0; j < K; j++)
        if (j != forced) {
            rest.push_back(j);
            for (int k = 0; k < K; k++)
                if (k != forced)
                    size[j] += std::abs(h[j][k]);
        }
    std::stable_sort(rest.begin(), rest.end(), [&](int a, int b) { return size[a] > size[b]; });
    i64 lb = h[forced][forced];
    for (size_t i = 0; i < rest.size(); ++i) {
        int j = rest[i];
        i64 cost = h[j][j] + 2 * h[j][forced];
        for (size_t t = i + 1; t < rest.size(); t++)
            cost += std::min<i64>(0, 2 * h[j][rest[t]]);
        lb += std::min<i64>(cost, 0);
    }
    return lb;
}
void put_matrix(const ZM &matrix, int n) {
    std::cout << "[";
    for (int i = 0; i < n; i++) {
        std::cout << (i ? ",[" : "[");
        for (int j = 0; j < n; j++)
            std::cout << (j ? "," : "") << matrix[i][j];
        std::cout << "]";
    }
    std::cout << "]";
}
void put_interval(I a) {
    // Print 17 decimal digits after one further outward step.
    std::cout << "[" << down(a.l) << "," << up(a.h) << "]";
}
int main(int argc, char **argv) try {
    static_assert(sizeof(double) == 8 && std::numeric_limits<double>::is_iec559);
    static_assert(FLT_EVAL_METHOD == 0, "Do not use excess precision");
    const uint16_t endian = 1;
    insist(*reinterpret_cast<const uint8_t *>(&endian) == 1, "Little-endian CPU required");
    insist(std::fegetround() == FE_TONEAREST, "Use round-to-nearest");
    volatile double tiny = std::numeric_limits<double>::denorm_min();
    insist(tiny + tiny > tiny && tiny > 0, "Disable flush-to-zero");
    insist(argc == 2 || argc == 3, "Usage: certify panel.bin [observed.bin]");
    std::cout << std::setprecision(17);
    Panel p(argv[1], argc == 3 ? argv[2] : nullptr);
    vector<int> all(K);
    std::iota(all.begin(), all.end(), 0);
    ZM h = integer_floor(p, all);
    vector<int> free, drop;
    std::cout << "{\n\"coefficient_exponent\":" << Q << ",\"dyadic_slack\":" << margin
              << ",\"full_lower\":";
    put_matrix(h, K);
    std::cout << ",\n\"conditional_integer_floors\":[";
    for (int j = 0; j < K; j++) {
        i64 a = conditional(h, j);
        if (a > 0)
            drop.push_back(j);
        else
            free.push_back(j);
        std::cout << (j ? "," : "") << a;
    }
    insist(drop == vector<int>({1, 9, 11, 13, 15}),
           "First elimination differs from supplied instance");
    std::cout << "],\n\"removed\":[1,9,11,13,15],\"reduced_lower\":";
    std::cerr << "Eliminated all masks containing any of five forbidden switches.\n";
    ZM refined = integer_floor(p, free);
    int k = int(free.size());
    put_matrix(refined, k);
    i64 lowest = std::numeric_limits<i64>::max();
    int seen = 0, lowmask = -1;
    for (int i = 0; i < (1 << k); ++i) {
        int mask = 0;
        i64 f = 0;
        for (int j = 0; j < k; j++)
            if ((i >> j) & 1) {
                mask |= 1 << free[j];
                f += refined[j][j];
                for (int l = 0; l < j; l++)
                    if ((i >> l) & 1)
                        f += 2 * refined[j][l];
            }
        if (std::find(finalists.begin(), finalists.end(), mask) != finalists.end()) {
            seen++;
            continue;
        }
        if (f < lowest) {
            lowest = f;
            lowmask = mask;
        }
    }
    insist(seen == 3, "Unexpected finalist");
    I lb = divpos({down(double(lowest)), up(double(lowest))}, double(i64(1) << Q));
    std::cout << ",\n\"remaining_count\":" << (1 << k) << ",\"other_floor_integer\":" << lowest
              << ",\"other_minimizer\":" << lowmask << ",\"other_floor_interval\":";
    put_interval(lb);
    std::cout << ",\n\"finalist_deltas\":{";
    double second_floor = std::min(0., lb.l);
    I winner{};
    for (int m : finalists) {
        I delta = p.objective_gap(m);
        insist(valid(delta), "Bad objective interval");
        if (m == proposed)
            winner = delta;
        else
            second_floor = std::min(second_floor, delta.l);
        std::cout << (m == proposed ? "" : ",") << "\"" << m << "\":";
        put_interval(delta);
        std::cerr << "Change for " << m << " in [" << std::setprecision(14) << delta.l << ", "
                  << delta.h << "]\n";
    }
    const double separation = down(second_floor - winner.h);
    insist(separation > 0, "No certified separation");
    std::cout << "},\n\"winner\":" << proposed << ",\"strict_gap_lower\":" << down(separation)
              << ",\"certified_masks\":" << (1 << K) << ",\"status\":\"PASS\"}\n";
    std::cerr << "Unique minimum. Every competitor is worse by at least " << separation
              << " mean nats.\n";
    return 0;
} catch (const std::exception &e) {
    std::cerr << "Audit failed. " << e.what() << "\n";
    return 1;
}
