// Standalone CPU oracle for the mainnet Kepler screen fixture.
#include <inttypes.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "blake3_min.h"
#include "nebhash2.h"

enum {
    sample_count = 13404, input_bytes = 784, sample_bytes = 785,
    weights = 26000, conv_weights = 1360, factors = 834, anchor_count = 64,
    nonce_count = 1 << 22
};

typedef struct {
    uint32_t sample;
    uint32_t compatible;
} Anchor;

static int dataset_sample(void *context, uint32_t i, uint8_t *input) {
    const uint8_t *row = (const uint8_t *)context + (size_t)i * sample_bytes;
    memcpy(input, row, input_bytes);
    return row[input_bytes];
}

static void read_exact(FILE *file, void *data, size_t n) {
    if (file == NULL || fread(data, 1, n, file) != n) {
        fputs("could not read oracle input\n", stderr);
        exit(2);
    }
}

static void read_file(const char *path, void *data, size_t n) {
    FILE *file = fopen(path, "rb");
    read_exact(file, data, n);
    fclose(file);
}

static void write_le32(uint8_t bytes[4], uint32_t word) {
    for (unsigned j = 0; j < 4; j++) bytes[j] = (uint8_t)(word >> (8 * j));
}

static int by_compatibility(const void *left, const void *right) {
    const Anchor *a = left, *b = right;
    if (a->compatible != b->compatible) return a->compatible > b->compatible ? -1 : 1;
    return a->sample > b->sample ? 1 : a->sample < b->sample ? -1 : 0;
}

int main(int argc, char **argv) {
    if (argc != 4) {
        fputs("usage: kepler-anchor-oracle DATASET WEIGHTS HEADER\n", stderr);
        return 1;
    }

    uint8_t data_header[20], packed[weights / 2], header[80];
    FILE *file = fopen(argv[1], "rb");
    read_exact(file, data_header, sizeof data_header);
    if (memcmp(data_header, "NMDS\x02\0\0\0NMD2\x01\0\0\0", 16)) return 2;
    uint32_t n = 0;
    for (unsigned j = 0; j < 4; j++) n |= (uint32_t)data_header[16 + j] << (8 * j);
    if (n != sample_count) return 2;

    uint8_t *records = malloc((size_t)n * sample_bytes);
    neb2_model *model = calloc(1, sizeof(*model));
    int32_t *gradient = malloc(weights * sizeof(*gradient));
    uint8_t *live = calloc(n, 1), *selected = calloc(n, 1);
    uint32_t *output_mask = calloc(n, sizeof(*output_mask));
    Anchor *anchors = malloc(n * sizeof(*anchors));
    if (!records || !model || !gradient || !live || !selected || !output_mask || !anchors) return 2;
    read_exact(file, records, (size_t)n * sample_bytes);
    fclose(file);
    neb2_dataset dataset = {n, dataset_sample, records};

    read_file(argv[2], packed, sizeof packed);
    read_file(argv[3], header, sizeof header);
    model->arch = NEB2_KEP1;
    for (unsigned j = 0; j < weights; j++) {
        int nibble = (packed[j / 2] >> (4 * (j % 2))) & 15;
        model->w[j] = (nibble ^ 8) - 8;
    }

    unsigned live_count = 0, candidate_count = 0, tail_only_count = 0;
    for (uint32_t r = 0; r < n; r++) {
        int8_t factor[factors];
        const uint8_t *row = records + (size_t)r * sample_bytes;
        if (neb2_sample_grad(model, row, row[input_bytes], gradient, factor)) return 3;
        for (unsigned j = 0; j < weights; j++) live[r] |= gradient[j] != 0;
        if (!live[r]) continue;
        ++live_count;
        int dense_input_nonzero = 0;
        for (unsigned j = 32; j < 800; j++) dense_input_nonzero |= factor[j] != 0;
        if (dense_input_nonzero) {
            for (unsigned o = 0; o < 32; o++) output_mask[r] |= (uint32_t)(factor[o] != 0) << o;
        }

        int conv_nonzero = 0;
        for (unsigned j = 0; j < conv_weights; j++) conv_nonzero |= gradient[j] != 0;
        if (!conv_nonzero) {
            anchors[candidate_count++] = (Anchor){r, 0};
            tail_only_count += output_mask[r] == 0;
        }
    }

    for (unsigned j = 0; j < candidate_count; j++) {
        const uint32_t mask = output_mask[anchors[j].sample];
        for (uint32_t r = 0; r < n; r++) anchors[j].compatible += live[r] && !(mask & output_mask[r]);
    }
    qsort(anchors, candidate_count, sizeof(*anchors), by_compatibility);
    if (candidate_count < anchor_count) return 2;
    for (unsigned j = 0; j < anchor_count; j++) selected[anchors[j].sample] = 1;
    fprintf(stderr, "live=%u zero_conv=%u tail_only=%u selected=%u\n",
            live_count, candidate_count, tail_only_count, anchor_count);

    // The 64-bit cursor also visits UINT32_MAX.
    for (uint64_t j = UINT32_MAX - (nonce_count - 1); j <= UINT32_MAX; j++) {
        uint32_t nonce = (uint32_t)j;
        uint8_t key[32], digest[32], ticket[32];
        uint32_t samples[16], intersection = UINT32_MAX;
        unsigned live_rows = 0, selected_rows = 0;
        write_le32(header + 76, nonce);
        blake3_hash(header, sizeof header, key);
        neb_share_indices(key, n, samples);
        for (unsigned k = 0; k < 16; k++) {
            const uint32_t r = samples[k];
            if (!live[r]) continue;
            ++live_rows;
            selected_rows += selected[r];
            intersection &= output_mask[r];
        }
        if (live_rows <= 2 || (live_rows == 3 && selected_rows == 1 && intersection == 0)) {
            if (neb2_share_eval(model, &dataset, key, gradient, digest, ticket, NULL, NULL)) return 3;
            printf("%" PRIu32 " %u ", nonce, live_rows);
            for (unsigned k = 0; k < 32; k++) printf("%02x", ticket[k]);
            putchar('\n');
        }
    }
    free(anchors);
    free(output_mask);
    free(selected);
    free(live);
    free(gradient);
    free(model);
    free(records);
    return 0;
}
