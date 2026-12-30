#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#define HASH_MAGIC UINT64_C(0xeabada55cafed00d)

typedef struct { char *name; uint64_t size; uint8_t *values; } map_item;
typedef struct { int32_t block; char *name; } mapped_item;
typedef struct { char *name; char *type; uint32_t type_id; double dkl; } probe_item;

static uint64_t hash_bytes(const uint8_t * data, size_t size, uint64_t hash) {
    for (size_t i = 0; i < size; ++i) hash = (hash << 5) + hash + data[i];
    return hash ? hash : HASH_MAGIC;
}
static uint64_t hash_size(uint64_t size, uint64_t hash) {
    return hash_bytes((const uint8_t *)&size, sizeof(size), hash);
}
static uint8_t *read_buf(FILE *f, uint32_t size) {
    uint8_t *out = malloc(size ? size : 1);
    if (!out || fread(out, 1, size, f) != size) exit(20);
    return out;
}
static char *read_string(FILE *f) {
    uint32_t size;
    if (fread(&size, sizeof(size), 1, f) != 1) exit(21);
    char *out = malloc((size_t)size + 1);
    if (!out || fread(out, 1, size, f) != size) exit(22);
    out[size] = '\0';
    return out;
}
static int compare_map(const void *aa, const void *bb) {
    const map_item *a = aa, *b = bb;
    return strcmp(a->name, b->name);
}
static int compare_mapped(const void *aa, const void *bb) {
    const mapped_item *a = aa, *b = bb;
    return (a->block > b->block) - (a->block < b->block);
}
static int compare_probe(const void *aa, const void *bb) {
    const probe_item *a = aa, *b = bb;
    const int name = strcmp(a->name, b->name);
    return name ? name : (a->type_id > b->type_id) - (a->type_id < b->type_id);
}
static uint64_t read_map(FILE *f, uint64_t hash) {
    uint8_t present;
    if (fread(&present, sizeof(present), 1, f) != 1) exit(23);
    hash = hash_bytes(&present, 1, hash);
    uint64_t count;
    if (fread(&count, sizeof(count), 1, f) != 1 || count > 100000) exit(24);
    map_item *items = calloc((size_t)count, sizeof(*items));
    if (count && !items) exit(25);
    for (uint64_t i = 0; i < count; ++i) {
        items[i].name = read_string(f);
        if (fread(&items[i].size, sizeof(items[i].size), 1, f) != 1 || items[i].size > 1000000) exit(26);
        items[i].values = read_buf(f, (uint32_t)(items[i].size * 4));
    }
    qsort(items, (size_t)count, sizeof(*items), compare_map);
    if (present) {
        hash = hash_size(count, hash);
        for (uint64_t i = 0; i < count; ++i) {
            const uint64_t name_size = strlen(items[i].name);
            hash = hash_size(name_size, hash);
            hash = hash_bytes((const uint8_t *)items[i].name, name_size, hash);
            hash = hash_size(items[i].size, hash);
            hash = hash_bytes(items[i].values, (size_t)items[i].size * 4, hash);
            free(items[i].name);
            free(items[i].values);
        }
    }
    free(items);
    return hash;
}
int main(int argc, char **argv) {
    if (argc != 2) return 2;
    FILE *f = fopen(argv[1], "rb");
    if (!f) return 3;
    uint32_t count;
    if (fread(&count, sizeof(count), 1, f) != 1) return 4;
    for (uint32_t case_no = 0; case_no < count; ++case_no) {
        uint32_t meta_size;
        if (fread(&meta_size, sizeof(meta_size), 1, f) != 1) return 5;
        uint8_t *meta = read_buf(f, meta_size);
        uint64_t hash = hash_bytes(meta, meta_size, 5381);
        free(meta);
        for (int i = 0; i < 3; ++i) hash = read_map(f, hash);
        uint8_t has_schema;
        if (fread(&has_schema, sizeof(has_schema), 1, f) != 1) return 6;
        hash = hash_bytes(&has_schema, 1, hash);
        uint64_t schema_count;
        if (fread(&schema_count, sizeof(schema_count), 1, f) != 1 || schema_count > 100000) return 7;
        if (has_schema) {
            hash = hash_size(schema_count, hash);
            for (uint64_t i = 0; i < schema_count; ++i) {
                char *name = read_string(f);
                const uint64_t n = strlen(name);
                hash = hash_size(n, hash);
                hash = hash_bytes((const uint8_t *)name, n, hash);
                free(name);
            }
        } else {
            for (uint64_t i = 0; i < schema_count; ++i) free(read_string(f));
        }
        uint64_t mapped_count;
        if (fread(&mapped_count, sizeof(mapped_count), 1, f) != 1 || mapped_count > 100000) return 8;
        mapped_item *mapped = calloc((size_t)mapped_count, sizeof(*mapped));
        if (mapped_count && !mapped) return 9;
        for (uint64_t i = 0; i < mapped_count; ++i) {
            if (fread(&mapped[i].block, sizeof(mapped[i].block), 1, f) != 1) return 10;
            mapped[i].name = read_string(f);
        }
        qsort(mapped, (size_t)mapped_count, sizeof(*mapped), compare_mapped);
        for (uint64_t i = 0; i < mapped_count; ++i) {
            hash = hash_bytes((const uint8_t *)&mapped[i].block, sizeof(mapped[i].block), hash);
            const uint64_t n = strlen(mapped[i].name);
            hash = hash_size(n, hash);
            hash = hash_bytes((const uint8_t *)mapped[i].name, n, hash);
            free(mapped[i].name);
        }
        free(mapped);
        uint64_t probes_count;
        if (fread(&probes_count, sizeof(probes_count), 1, f) != 1 || probes_count > 100000) return 11;
        probe_item *probes = calloc((size_t)probes_count, sizeof(*probes));
        if (probes_count && !probes) return 12;
        for (uint64_t i = 0; i < probes_count; ++i) {
            probes[i].name = read_string(f);
            probes[i].type = read_string(f);
            if (fread(&probes[i].type_id, sizeof(probes[i].type_id), 1, f) != 1 ||
                fread(&probes[i].dkl, sizeof(probes[i].dkl), 1, f) != 1) return 13;
        }
        qsort(probes, (size_t)probes_count, sizeof(*probes), compare_probe);
        for (uint64_t i = 0; i < probes_count; ++i) {
            const uint64_t name_size = strlen(probes[i].name);
            const uint64_t type_size = strlen(probes[i].type);
            hash = hash_size(name_size, hash);
            hash = hash_bytes((const uint8_t *)probes[i].name, name_size, hash);
            hash = hash_size(type_size, hash);
            hash = hash_bytes((const uint8_t *)probes[i].type, type_size, hash);
            hash = hash_bytes((const uint8_t *)&probes[i].dkl, sizeof(probes[i].dkl), hash);
            free(probes[i].name);
            free(probes[i].type);
        }
        free(probes);
        printf("%016llx\n", (unsigned long long)hash);
    }
    int extra = fgetc(f);
    fclose(f);
    return extra == EOF ? 0 : 14;
}
