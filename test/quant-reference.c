/* Test-only adapter to the llama.cpp b13726 ggml reference library. */
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include "ggml.h"

/* Q8_K has a public dequantizer but no ggml_type_traits to_float callback. */
extern void dequantize_row_q8_K(const void * x, float * y, int64_t k);
extern void quantize_row_q8_K_ref(const float * x, void * y, int64_t k);
extern float ggml_fp16_to_fp32(uint16_t x);

int main(int argc, char **argv) {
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
    if ((!encode && argc != 3) || (encode && argc != 4)) return 2;
    enum ggml_type type = (enum ggml_type)strtol(argv[encode ? 2 : 1], NULL, 10);
    int64_t n = strtoll(argv[encode ? 3 : 2], NULL, 10);
    const struct ggml_type_traits *traits = ggml_get_type_traits(type);
    int q8k_decode = !encode && type == GGML_TYPE_Q8_K;
    int q8_1_decode = !encode && type == GGML_TYPE_Q8_1;
    int q8k_encode = encode && type == GGML_TYPE_Q8_K;
    if (!traits || (encode ? (!traits->from_float_ref && !q8k_encode) : (!traits->to_float && !q8k_decode && !q8_1_decode)) || n < 0 || n % traits->blck_size) return 3;
    size_t bytes = (size_t)(n / traits->blck_size) * traits->type_size;
    if (encode) {
        float *src = malloc((size_t)n * sizeof(float));
        void *dst = malloc(bytes ? bytes : 1);
        if (!src || !dst || fread(src, sizeof(float), (size_t)n, stdin) != (size_t)n) return 4;
        if (q8k_encode) quantize_row_q8_K_ref(src, dst, n);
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
