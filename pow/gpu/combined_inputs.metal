// Four lanes are the four independent ChaCha quarter rounds in each half round.
inline void quarter(thread uint4 &a, thread uint4 &b, thread uint4 &c, thread uint4 &d) {
    a += b; d = rot(d ^ a, 16); c += d; b = rot(b ^ c, 12);
    a += b; d = rot(d ^ a, 8);  c += d; b = rot(b ^ c, 7);
}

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
    uint4 init = uint4(0x61707865, 0x3320646e, 0x79622d32, 0x6b206574);
    uint4 counter = uint4(args[14], 0, 0, 0);
    uint4 a = init, b = key.lo, c = key.hi, d = counter;
    #pragma clang loop unroll(full)
    for (uint r = 0; r < 4; ++r) {
        quarter(a,b,c,d); b = b.yzwx; c = c.zwxy; d = d.wxyz;
        quarter(a,b,c,d); b = b.wxyz; c = c.zwxy; d = d.yzwx;
    }
    uint4 size = uint4(args[13]);
    uint4 samples[4] = {mulhi(a + init, size), mulhi(b + key.lo, size),
                        mulhi(c + key.hi, size), mulhi(d + counter, size)};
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
