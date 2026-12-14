kernel void combined_indices(constant const uint *args [[buffer(0)]],
                             device Hash *keys [[buffer(1)]],
                             device const uchar *live_rows [[buffer(2)]],
                             device uint *indices [[buffer(3)]],
                             uint i [[thread_position_in_grid]]) {
    if (i >= args[12]) return;
    Hash key;
    if (args[15]) {
        key = keys[i];
    } else {
        key = nonce_key(args, args[11] + i);
        keys[i] = key;
    }
    uint4 samples[4];
    slot_samples(key, args[14], args[13], samples);
    device uint *out = indices + 16 * i;
    if (args[16]) {
        uint n = 0;
        out[0] = 0;
        #pragma clang loop unroll(full)
        for (uint j = 0; j < 16; ++j) {
            uint sample = samples[j/4][j%4];
            if (live_rows[sample]) out[n++] = sample;
        }
        out[0] |= n << 24;
    } else {
        #pragma clang loop unroll(full)
        for (uint j = 0; j < 16; ++j) out[j] = samples[j/4][j%4];
    }
}
