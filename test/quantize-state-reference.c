#include <stdint.h>
#include <stdio.h>
#include <string.h>

#include "ggml.h"

static int write_bytes(FILE * file, const void * data, size_t size) {
    return fwrite(data, 1, size, file) == size;
}

static int write_u32(FILE * file, uint32_t value) {
    return write_bytes(file, &value, sizeof(value));
}

static int write_u64(FILE * file, uint64_t value) {
    return write_bytes(file, &value, sizeof(value));
}

static int write_tensor(FILE * file, const char * name, int32_t choice,
                        float min_bpw, float max_bpw, uint64_t elements,
                        size_t count, const int32_t * types, const float * bpw,
                        const uint64_t * bytes, const double * error) {
    const uint32_t length = (uint32_t) strlen(name);
    if (!write_u32(file, length) || !write_bytes(file, name, length) ||
        !write_u64(file, count) || !write_bytes(file, &choice, sizeof(choice)) ||
        !write_bytes(file, &min_bpw, sizeof(min_bpw)) ||
        !write_bytes(file, &max_bpw, sizeof(max_bpw)) ||
        !write_u64(file, elements)) {
        return 0;
    }
    for (size_t i = 0; i < count; ++i) {
        if (!write_bytes(file, &types[i], sizeof(types[i])) ||
            !write_bytes(file, &bpw[i], sizeof(bpw[i])) ||
            !write_u64(file, bytes[i]) ||
            !write_bytes(file, &error[i], sizeof(error[i]))) {
            return 0;
        }
    }
    return 1;
}

int main(int argc, char ** argv) {
    if (argc != 3) return 2;
    FILE * file = fopen(argv[1], "wb");
    if (!file) return 3;
    const uint64_t magic = strcmp(argv[2], "probed") == 0
        ? UINT64_C(0x444b4c2d5631) : UINT64_C(0x4250572d5632);
    const uint64_t model_id = UINT64_C(0x1020304050607080);
    const uint64_t records = 2;
    const int32_t types0[] = { GGML_TYPE_Q4_0, GGML_TYPE_F16 };
    const float bpw0[] = { 4.5f, 8.0f };
    const uint64_t bytes0[] = { 1152, 4096 };
    const double error0[] = { 0.125, 0.0 };
    const int32_t types1[] = { GGML_TYPE_IQ1_S };
    const float bpw1[] = { 1.5f };
    const uint64_t bytes1[] = { 12 };
    const double error1[] = { 0.03125 };
    int ok = write_u64(file, magic) && write_u64(file, model_id) &&
        write_u64(file, records) &&
        write_tensor(file, "blk.α.attn_q.weight", 1, 4.5f, 8.0f, 2048,
                     2, types0, bpw0, bytes0, error0) &&
        write_tensor(file, "token_embd.weight", -1, 1.5f, 8.0f, 64,
                     1, types1, bpw1, bytes1, error1);
    if (fclose(file) != 0) ok = 0;
    return ok ? 0 : 4;
}
