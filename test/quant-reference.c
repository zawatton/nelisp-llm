/* Test-only adapter to the llama.cpp b13726 ggml reference library. */
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include "ggml.h"

int main(int argc, char **argv) {
    if (argc != 3) return 2;
    enum ggml_type type = (enum ggml_type)strtol(argv[1], NULL, 10);
    int64_t n = strtoll(argv[2], NULL, 10);
    const struct ggml_type_traits *traits = ggml_get_type_traits(type);
    if (!traits || !traits->to_float || n < 0 || n % traits->blck_size) return 3;
    size_t bytes = (size_t)(n / traits->blck_size) * traits->type_size;
    void *src = malloc(bytes ? bytes : 1);
    float *dst = malloc((size_t)n * sizeof(float));
    if (!src || !dst || fread(src, 1, bytes, stdin) != bytes) return 4;
    traits->to_float(src, dst, n);
    if (fwrite(dst, sizeof(float), (size_t)n, stdout) != (size_t)n) return 5;
    free(src);
    free(dst);
    return 0;
}
