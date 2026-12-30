#include <stdint.h>
#include <stdio.h>

#define HASH_MAGIC UINT64_C(0xeabada55cafed00d)

static uint64_t djb2(const uint8_t * data, size_t size, uint64_t hash) {
    for (size_t i = 0; i < size; ++i) hash = (hash << 5) + hash + data[i];
    return hash ? hash : HASH_MAGIC;
}

static int read_u32(FILE * file, uint32_t * value) {
    return fread(value, sizeof(*value), 1, file) == 1;
}

static int read_u64(FILE * file, uint64_t * value) {
    return fread(value, sizeof(*value), 1, file) == 1;
}

int main(int argc, char ** argv) {
    if (argc != 2) return 2;
    FILE * file = fopen(argv[1], "rb");
    if (!file) return 3;
    uint32_t count;
    if (!read_u32(file, &count)) return 4;
    for (uint32_t i = 0; i < count; ++i) {
        uint64_t seed;
        uint32_t size;
        if (!read_u64(file, &seed) || !read_u32(file, &size)) return 5;
        uint8_t bytes[4096];
        if (size > sizeof(bytes) || fread(bytes, 1, size, file) != size) return 6;
        printf("%016llx\n", (unsigned long long)djb2(bytes, size, seed));
    }
    int extra = fgetc(file);
    fclose(file);
    return extra == EOF ? 0 : 7;
}
