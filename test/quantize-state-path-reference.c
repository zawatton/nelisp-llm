#include <inttypes.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

static char *read_string(FILE *f) {
    uint32_t size;
    if (fread(&size, sizeof(size), 1, f) != 1) exit(20);
    char *value = malloc((size_t)size + 1);
    if (!value || fread(value, 1, size, f) != size) exit(21);
    value[size] = '\0';
    return value;
}

int main(int argc, char **argv) {
    if (argc != 2) return 2;
    FILE *f = fopen(argv[1], "rb");
    if (!f) return 3;
    uint32_t count;
    if (fread(&count, sizeof(count), 1, f) != 1) return 4;
    for (uint32_t i = 0; i < count; ++i) {
        uint64_t model_id;
        if (fread(&model_id, sizeof(model_id), 1, f) != 1) return 5;
        char *general = read_string(f);
        char *arch = read_string(f);
        char *explicit_path = read_string(f);
        char path[4096];
        if (explicit_path[0]) {
            snprintf(path, sizeof(path), "%s", explicit_path);
        } else {
            char *slash = strrchr(general, '/');
            char *base = slash ? slash + 1 : general;
            for (char *p = base; *p; ++p) if (*p == ' ') *p = '_';
            snprintf(path, sizeof(path), "%s-%016" PRIx64 ".bpw_state",
                     base[0] ? base : arch, model_id);
        }
        printf("%s\n", path);
        free(general);
        free(arch);
        free(explicit_path);
    }
    fclose(f);
    return 0;
}
