/* Test-only adapter to the llama.cpp b13726 ggml reference library. */
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include "ggml.h"

/* Q8_K has a public dequantizer but no ggml_type_traits to_float callback. */
extern void dequantize_row_q8_K(const void * x, float * y, int64_t k);
extern void quantize_row_q8_K_ref(const float * x, void * y, int64_t k);
extern size_t quantize_q3_K(const float * src, void * dst, int64_t nrow,
                            int64_t n_per_row, const float * quant_weights);
extern size_t quantize_q2_K(const float * src, void * dst, int64_t nrow,
                            int64_t n_per_row, const float * quant_weights);
extern size_t quantize_q4_K(const float * src, void * dst, int64_t nrow,
                            int64_t n_per_row, const float * quant_weights);
extern size_t quantize_q6_K(const float * src, void * dst, int64_t nrow,
                            int64_t n_per_row, const float * quant_weights);
extern size_t quantize_q4_0(const float * src, void * dst, int64_t nrow,
                            int64_t n_per_row, const float * quant_weights);
extern size_t quantize_q4_1(const float * src, void * dst, int64_t nrow,
                            int64_t n_per_row, const float * quant_weights);
extern size_t quantize_q5_0(const float * src, void * dst, int64_t nrow,
                            int64_t n_per_row, const float * quant_weights);
extern size_t quantize_q5_1(const float * src, void * dst, int64_t nrow,
                            int64_t n_per_row, const float * quant_weights);
extern size_t quantize_q5_K(const float * src, void * dst, int64_t nrow,
                            int64_t n_per_row, const float * quant_weights);
extern size_t quantize_iq4_nl(const float * src, void * dst, int64_t nrow,
                              int64_t n_per_row, const float * quant_weights);
extern size_t quantize_iq4_xs(const float * src, void * dst, int64_t nrow,
                              int64_t n_per_row, const float * quant_weights);
extern size_t quantize_iq3_s(const float * src, void * dst, int64_t nrow,
                             int64_t n_per_row, const float * quant_weights);
extern size_t quantize_iq3_xxs(const float * src, void * dst, int64_t nrow,
                               int64_t n_per_row, const float * quant_weights);
extern size_t quantize_iq2_xxs(const float * src, void * dst, int64_t nrow,
                               int64_t n_per_row, const float * quant_weights);
extern size_t quantize_iq2_xs(const float * src, void * dst, int64_t nrow,
                              int64_t n_per_row, const float * quant_weights);
extern size_t quantize_iq1_s(const float * src, void * dst, int64_t nrow,
                             int64_t n_per_row, const float * quant_weights);
extern size_t quantize_iq1_m(const float * src, void * dst, int64_t nrow,
                              int64_t n_per_row, const float * quant_weights);
extern size_t quantize_iq2_s(const float * src, void * dst, int64_t nrow,
                             int64_t n_per_row, const float * quant_weights);
extern float ggml_fp16_to_fp32(uint16_t x);

int main(int argc, char **argv) {
    if (argc == 2 && strcmp(argv[1], "--requires-imatrix") == 0) {
        for (int type = 0; type < GGML_TYPE_COUNT; ++type) {
            printf("%d\t%d\n", type,
                   ggml_quantize_requires_imatrix((enum ggml_type)type) ? 1 : 0);
        }
        return 0;
    }
    if (argc == 2 && strcmp(argv[1], "--types") == 0) {
        for (int type = 0; type < GGML_TYPE_COUNT; ++type) {
            const struct ggml_type_traits *traits = ggml_get_type_traits((enum ggml_type)type);
            if (traits && traits->type_name && strcmp(traits->type_name, "REMOVED") != 0 &&
                traits->blck_size > 0 && traits->type_size > 0) {
                printf("%d\t%s\t%lld\t%zu\n", type, traits->type_name,
                       (long long)traits->blck_size, traits->type_size);
            }
        }
        return 0;
    }
    int encode = argc == 4 && strcmp(argv[1], "--encode") == 0;
    int encode_imatrix = argc == 4 && strcmp(argv[1], "--encode-imatrix") == 0;
    if ((!encode && !encode_imatrix && argc != 3) || ((encode || encode_imatrix) && argc != 4)) return 2;
    enum ggml_type type = (enum ggml_type)strtol(argv[(encode || encode_imatrix) ? 2 : 1], NULL, 10);
    int64_t n = strtoll(argv[(encode || encode_imatrix) ? 3 : 2], NULL, 10);
    const struct ggml_type_traits *traits = ggml_get_type_traits(type);
    int q8k_decode = !encode && type == GGML_TYPE_Q8_K;
    int q8_1_decode = !encode && type == GGML_TYPE_Q8_1;
    int q8k_encode = encode && type == GGML_TYPE_Q8_K;
    int q8k_encode_imatrix = encode_imatrix && type == GGML_TYPE_Q8_K;
    int iq1m_encode = encode && type == GGML_TYPE_IQ1_M;
    int iq4nl_encode = encode && type == GGML_TYPE_IQ4_NL;
    int iq1m_encode_imatrix = encode_imatrix && type == GGML_TYPE_IQ1_M;
    int iq4nl_encode_imatrix = encode_imatrix && type == GGML_TYPE_IQ4_NL;
    int iq4xs_encode_imatrix = encode_imatrix && type == GGML_TYPE_IQ4_XS;
    int iq3s_encode_imatrix = encode_imatrix && type == GGML_TYPE_IQ3_S;
    int iq3xxs_encode_imatrix = encode_imatrix && type == GGML_TYPE_IQ3_XXS;
    int iq2xxs_encode_imatrix = encode_imatrix && type == GGML_TYPE_IQ2_XXS;
    int iq2xs_encode_imatrix = encode_imatrix && type == GGML_TYPE_IQ2_XS;
    int iq1s_encode_imatrix = encode_imatrix && type == GGML_TYPE_IQ1_S;
    int iq2s_encode_imatrix = encode_imatrix && type == GGML_TYPE_IQ2_S;
    int q2k_encode_imatrix = encode_imatrix && type == GGML_TYPE_Q2_K;
    int q4_0_encode_imatrix = encode_imatrix && type == GGML_TYPE_Q4_0;
    int q4_1_encode_imatrix = encode_imatrix && type == GGML_TYPE_Q4_1;
    int q5_0_encode_imatrix = encode_imatrix && type == GGML_TYPE_Q5_0;
    int q5_1_encode_imatrix = encode_imatrix && type == GGML_TYPE_Q5_1;
    int q3k_encode_imatrix = encode_imatrix && type == GGML_TYPE_Q3_K;
    int q4k_encode_imatrix = encode_imatrix && type == GGML_TYPE_Q4_K;
    int q5k_encode_imatrix = encode_imatrix && type == GGML_TYPE_Q5_K;
    int q6k_encode_imatrix = encode_imatrix && type == GGML_TYPE_Q6_K;
    if (!traits || ((encode || encode_imatrix) ? (!traits->from_float_ref && !q8k_encode && !iq1m_encode && !iq1m_encode_imatrix && !q8k_encode_imatrix && !iq4nl_encode_imatrix && !iq4xs_encode_imatrix && !iq3s_encode_imatrix && !iq3xxs_encode_imatrix && !iq2xxs_encode_imatrix && !iq2xs_encode_imatrix && !iq1s_encode_imatrix && !iq2s_encode_imatrix && !q2k_encode_imatrix && !q4_0_encode_imatrix && !q4_1_encode_imatrix && !q5_0_encode_imatrix && !q5_1_encode_imatrix && !q3k_encode_imatrix && !q4k_encode_imatrix && !q5k_encode_imatrix && !q6k_encode_imatrix) : (!traits->to_float && !q8k_decode && !q8_1_decode)) || n < 0 || n % traits->blck_size) return 3;
    size_t bytes = (size_t)(n / traits->blck_size) * traits->type_size;
    if (encode || encode_imatrix) {
        ggml_quantize_init(type);
        float *src = malloc((size_t)n * sizeof(float));
        void *dst = malloc(bytes ? bytes : 1);
        if (!src || !dst || fread(src, sizeof(float), (size_t)n, stdin) != (size_t)n) return 4;
            if (q8k_encode_imatrix || iq1m_encode_imatrix || iq4nl_encode_imatrix || iq4xs_encode_imatrix || iq3s_encode_imatrix || iq3xxs_encode_imatrix || iq2xxs_encode_imatrix || iq2xs_encode_imatrix || iq1s_encode_imatrix || iq2s_encode_imatrix || q2k_encode_imatrix || q4_0_encode_imatrix || q4_1_encode_imatrix || q5_0_encode_imatrix || q5_1_encode_imatrix || q3k_encode_imatrix || q4k_encode_imatrix || q5k_encode_imatrix || q6k_encode_imatrix) {
            float *weights = malloc((size_t)n * sizeof(float));
            if (!weights || fread(weights, sizeof(float), (size_t)n, stdin) != (size_t)n) return 4;
            if (q8k_encode_imatrix) quantize_row_q8_K_ref(src, dst, n);
            else if (iq1m_encode_imatrix) quantize_iq1_m(src, dst, 1, n, weights);
            else if (iq4nl_encode_imatrix) quantize_iq4_nl(src, dst, 1, n, weights);
            else if (iq4xs_encode_imatrix) quantize_iq4_xs(src, dst, 1, n, weights);
            else if (iq3s_encode_imatrix) quantize_iq3_s(src, dst, 1, n, weights);
            else if (iq3xxs_encode_imatrix) quantize_iq3_xxs(src, dst, 1, n, weights);
            else if (iq2xxs_encode_imatrix) quantize_iq2_xxs(src, dst, 1, n, weights);
            else if (iq2xs_encode_imatrix) quantize_iq2_xs(src, dst, 1, n, weights);
            else if (iq1s_encode_imatrix) quantize_iq1_s(src, dst, 1, n, weights);
            else if (iq2s_encode_imatrix) quantize_iq2_s(src, dst, 1, n, weights);
            else if (q2k_encode_imatrix) quantize_q2_K(src, dst, 1, n, weights);
            else if (q4_0_encode_imatrix) quantize_q4_0(src, dst, 1, n, weights);
            else if (q4_1_encode_imatrix) quantize_q4_1(src, dst, 1, n, weights);
            else if (q5_0_encode_imatrix) quantize_q5_0(src, dst, 1, n, weights);
            else if (q5_1_encode_imatrix) quantize_q5_1(src, dst, 1, n, weights);
            else if (q3k_encode_imatrix) quantize_q3_K(src, dst, 1, n, weights);
            else if (q4k_encode_imatrix) quantize_q4_K(src, dst, 1, n, weights);
            else if (q5k_encode_imatrix) quantize_q5_K(src, dst, 1, n, weights);
            else quantize_q6_K(src, dst, 1, n, weights);
            free(weights);
        }
        else if (iq1m_encode) quantize_iq1_m(src, dst, 1, n, NULL);
        else if (iq4nl_encode) quantize_iq4_nl(src, dst, 1, n, NULL);
        else if (q8k_encode) quantize_row_q8_K_ref(src, dst, n);
        else traits->from_float_ref(src, dst, n);
        if (fwrite(dst, 1, bytes, stdout) != bytes) return 5;
        free(src); free(dst);
        return 0;
    }
    void *src = malloc(bytes ? bytes : 1);
    float *dst = malloc((size_t)n * sizeof(float));
    if (!src || !dst || fread(src, 1, bytes, stdin) != bytes) return 4;
    if (q8k_decode) dequantize_row_q8_K(src, dst, n);
    else if (q8_1_decode) {
        const unsigned char *block = src;
        for (int64_t base = 0; base < n; base += 32, block += 36) {
            uint16_t d_bits = (uint16_t)block[0] | ((uint16_t)block[1] << 8);
            float d = ggml_fp16_to_fp32(d_bits);
            for (int j = 0; j < 32; ++j) dst[base + j] = d * (int8_t)block[4 + j];
        }
    } else traits->to_float(src, dst, n);
    if (fwrite(dst, sizeof(float), (size_t)n, stdout) != (size_t)n) return 5;
    free(src);
    free(dst);
    return 0;
}
