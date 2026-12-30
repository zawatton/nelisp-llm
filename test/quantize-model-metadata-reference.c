#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "ggml.h"
#include "gguf.h"

int main(int argc, char **argv) {
    if (argc != 2) return 2;
    const char *dir = argv[1];
    for (int i = 0; i < 24; ++i) {
        struct gguf_context *gguf = gguf_init_empty();
        struct ggml_init_params params = { 1u << 20, NULL, false };
        struct ggml_context *ctx = ggml_init(params);
        if (!gguf || !ctx) return 3;
        char key[80], value[128], tensor_name[128], file_path[512], meta_path[512];
        snprintf(key, sizeof(key), "custom.key.%02d", i);
        snprintf(value, sizeof(value), "model %d/α", i);
        snprintf(tensor_name, sizeof(tensor_name), "blk.%d.weight", i);
        gguf_set_val_str(gguf, "general.architecture", "llama");
        gguf_set_val_str(gguf, "general.name", value);
        gguf_set_val_u32(gguf, "custom.integer", (uint32_t)(i * 17));
        gguf_set_val_str(gguf, key, "metadata payload with spaces");
        const char *array[] = { "alpha", "βeta", value };
        gguf_set_arr_str(gguf, "custom.array", array, (size_t)(i % 3 + 1));
        const int64_t cols = 16 + (i % 4) * 16;
        const int64_t rows = 4 + (i % 5);
        struct ggml_tensor *tensor = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, cols, rows);
        ggml_set_name(tensor, tensor_name);
        gguf_add_tensor(gguf, tensor);
        float *data = (float *)tensor->data;
        for (int64_t j = 0; j < cols * rows; ++j) data[j] = (float)(i * 100 + j) / 17.0f;
        gguf_set_tensor_data(gguf, tensor_name, data);
        snprintf(file_path, sizeof(file_path), "%s/model-%02d.gguf", dir, i);
        snprintf(meta_path, sizeof(meta_path), "%s/model-%02d.meta", dir, i);
        if (!gguf_write_to_file(gguf, file_path, false)) return 4;
        const size_t meta_size = gguf_get_meta_size(gguf);
        void *meta = malloc(meta_size);
        if (!meta) return 5;
        gguf_get_meta_data(gguf, meta);
        FILE *f = fopen(meta_path, "wb");
        if (!f || fwrite(meta, 1, meta_size, f) != meta_size || fclose(f) != 0) return 6;
        free(meta);
        ggml_free(ctx);
        gguf_free(gguf);
    }
    return 0;
}
