// GGML CPU dot kernels for the packed GPT-2 and Qwen3 projection formats.
// Dense activations are converted to Q8_0 (Q4_0, Q5_0) or Q8_K (Q3_K, Q4_K, Q5_K)
// on every call. No floating-point fallback or dense persistent shadow.
#include <ggml.h>
#include <ggml-cpu.h>
#include <cstdint>
#include <vector>
#include <stdexcept>

static ggml_type type_for(int b) {
    switch (b) {
    case 3:
        return GGML_TYPE_Q3_K;
    case 4:
        return GGML_TYPE_Q4_0;
    case 5:
        return GGML_TYPE_Q5_0;
    case 6:
        return GGML_TYPE_Q6_K;
    case 8:
        return GGML_TYPE_Q8_0;
    // The architecture follow-up uses these internal codes for the K family.
    case 14:
        return GGML_TYPE_Q4_K;
    case 15:
        return GGML_TYPE_Q5_K;
    default:
        return GGML_TYPE_COUNT;
    }
}

extern "C" {
int ready(int b) {
    ggml_cpu_init();
    const auto t = type_for(b);
    if (t == GGML_TYPE_COUNT)
        return 0;
    const auto *tr = ggml_get_type_traits_cpu(t);
    return tr && tr->vec_dot && ggml_get_type_traits_cpu(tr->vec_dot_type)->from_float &&
           ggml_get_type_traits(t)->to_float;
}
int bytes_per_row(int b, int k) {
    const auto t = type_for(b);
    if (t == GGML_TYPE_COUNT || k <= 0 || k % ggml_blck_size(t))
        return -1;
    return int(ggml_row_size(t, k));
}
int encode_weight(int b, int m, int k, const float *w, uint8_t *buf) {
    const auto t = type_for(b);
    if (m <= 0 || bytes_per_row(b, k) <= 0)
        return 0;
    const auto written = ggml_quantize_chunk(t, w, buf, 0, m, k, nullptr);
    return written == m * ggml_row_size(t, k);
}
int encode_weight_weighted(int b, int m, int k, const float *w, uint8_t *buf,
                           const float *weights) {
    const auto t = type_for(b);
    if (m <= 0 || bytes_per_row(b, k) <= 0 || !weights)
        return 0;
    const auto written = ggml_quantize_chunk(t, w, buf, 0, m, k, weights);
    return written == m * ggml_row_size(t, k);
}
void decode_weight(int b, int m, int k, const uint8_t *buf, float *w) {
    const auto t = type_for(b);
    const auto *tr = ggml_get_type_traits(t);
    const auto rb = ggml_row_size(t, k);
    for (int i = 0; i < m; ++i)
        tr->to_float(buf + i * rb, w + i * k, k);
}
int gather_packed(int b, int m, int k, int n, const uint8_t *data, const int64_t *ids, float *out) {
    const auto t = type_for(b);
    if (m <= 0 || n <= 0 || bytes_per_row(b, k) <= 0)
        return 0;
    const auto *tr = ggml_get_type_traits(t);
    const auto rb = ggml_row_size(t, k);
    for (int i = 0; i < n; ++i) {
        if (ids[i] < 0 || ids[i] >= m)
            return 0;
        tr->to_float(data + ids[i] * rb, out + i * k, k);
    }
    return 1;
}
void mul_packed(int b, int m, int k, int n, const uint8_t *weights, const float *x, float *out,
                int threads) {
    const auto t = type_for(b);
    const auto *tr = ggml_get_type_traits_cpu(t);
    const auto *act = ggml_get_type_traits_cpu(tr->vec_dot_type);
    const auto wb = ggml_row_size(t, k);
    const auto xb = ggml_row_size(tr->vec_dot_type, k);
    std::vector<uint8_t> buf(n * xb);
    for (int i = 0; i < n; ++i)
        act->from_float(x + i * k, buf.data() + i * xb, k);
// Block across output channels to reuse the same packed row.
#pragma omp parallel for schedule(static) num_threads(threads) if (threads > 1)
    for (int j = 0; j < m; ++j) {
        for (int i = 0; i < n; ++i)
            tr->vec_dot(k, out + i * m + j, 0, weights + j * wb, 0, buf.data() + i * xb, 0, 1);
    }
}
}
