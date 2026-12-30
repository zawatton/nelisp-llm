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
        char key[80], value[128], tensor_name[128], tensor_name_2[128];
        char file_path[512], meta_path[512], dims_path[512];
        snprintf(key, sizeof(key), "custom.key.%02d", i);
        snprintf(value, sizeof(value), "model %d/α", i);
        snprintf(tensor_name, sizeof(tensor_name), "blk.%d.weight", i);
        snprintf(tensor_name_2, sizeof(tensor_name_2), "blk.%d.ffn_up.weight", i);
        gguf_set_val_str(gguf, "general.architecture", "llama");
        gguf_set_val_str(gguf, "general.name", value);
        gguf_set_val_u32(gguf, "custom.integer", (uint32_t)(i * 17));
        gguf_set_val_str(gguf, key, "metadata payload with spaces");
        const char *array[] = { "alpha", "βeta", value };
        gguf_set_arr_str(gguf, "custom.array", array, (size_t)(i % 3 + 1));
        const int64_t cols = 16 + (i % 4) * 16;
        const int64_t rows = 4 + (i % 5);
        struct ggml_tensor *tensor = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, cols, rows);
        struct ggml_tensor *tensor_2 = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, cols, rows);
        ggml_set_name(tensor, tensor_name);
        ggml_set_name(tensor_2, tensor_name_2);
        gguf_add_tensor(gguf, tensor);
        gguf_add_tensor(gguf, tensor_2);
        float *data = (float *)tensor->data;
        float *data_2 = (float *)tensor_2->data;
        for (int64_t j = 0; j < cols * rows; ++j) {
            data[j] = (float)(i * 100 + j) / 17.0f;
            data_2[j] = (float)(i * 200 + j) / 31.0f;
        }
        gguf_set_tensor_data(gguf, tensor_name, data);
        gguf_set_tensor_data(gguf, tensor_name_2, data_2);
        snprintf(file_path, sizeof(file_path), "%s/model-%02d.gguf", dir, i);
        snprintf(meta_path, sizeof(meta_path), "%s/model-%02d.meta", dir, i);
        snprintf(dims_path, sizeof(dims_path), "%s/model-%02d.ndims", dir, i);
        if (!gguf_write_to_file(gguf, file_path, false)) return 4;
        FILE *dims_file = fopen(dims_path, "wb");
        if (!dims_file || fprintf(dims_file, "%d\n", ggml_n_dims(tensor)) < 0 ||
            fclose(dims_file) != 0) return 7;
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
