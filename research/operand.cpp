// Expose exactly the Q8_K operand computed by the linked CPU kernels.
// Used only for scientific checks, not for inference.
#include <ggml.h>
#include <ggml-cpu.h>
#define GGML_COMMON_DECL_CPP
#include "ggml-common.h"
#include <vector>
extern "C" int operand_q8_k(int n, int k, const float *input, float *output) {
    if (n < 1 || k < 1 || k % QK_K)
        return 0;
    const auto *tr = ggml_get_type_traits_cpu(GGML_TYPE_Q5_K);
    if (!tr || tr->vec_dot_type != GGML_TYPE_Q8_K)
        return 0;
    const auto *fn = ggml_get_type_traits_cpu(tr->vec_dot_type);
    if (!fn || !fn->from_float)
        return 0;
    std::vector<block_q8_K> buf(k / QK_K);
    for (int j = 0; j < n; ++j) {
        fn->from_float(input + j * k, buf.data(), k);
        for (int b = 0; b < k / QK_K; ++b)
            for (int i = 0; i < QK_K; ++i)
                output[j * k + b * QK_K + i] = buf[b].d * buf[b].qs[i];
    }
    return 1;
}

extern "C" int operand_q8_0(int n, int k, const float *input, float *output) {
    if (n < 1 || k < 1 || k % 32)
        return 0;
    const auto *tr = ggml_get_type_traits_cpu(GGML_TYPE_Q8_0);
    if (!tr || tr->vec_dot_type != GGML_TYPE_Q8_0 || !tr->from_float)
        return 0;
    const auto *rw = ggml_get_type_traits(GGML_TYPE_Q8_0);
    if (!rw || !rw->to_float)
        return 0;
    std::vector<block_q8_0> buf(k / 32);
    for (int j = 0; j < n; ++j) {
        tr->from_float(input + j * k, buf.data(), k);
        rw->to_float(buf.data(), output + j * k, k);
    }
    return 1;
}
