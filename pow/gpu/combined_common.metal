constant uint chunk_start = 1u;
constant uint chunk_end_root = 2u | 8u;
static_assert(sizeof(Hash) == 32, "slot digest stride");

inline Hash combined_hash(Hash first, Hash second, Hash key, constant const uint *args) {
    uint ordered_digests[16] = {
        first.lo.x, first.lo.y, first.lo.z, first.lo.w, first.hi.x, first.hi.y, first.hi.z, first.hi.w,
        second.lo.x, second.lo.y, second.lo.z, second.lo.w, second.hi.x, second.hi.y, second.hi.z, second.hi.w
    };
    Hash cv = compress({iv_lo, iv_hi}, ordered_digests, 64, chunk_start, args);
    uint final_block[16] = {key.lo.x, key.lo.y, key.lo.z, key.lo.w, key.hi.x, key.hi.y, key.hi.z, key.hi.w};
    return compress(cv, final_block, 32, chunk_end_root, args);
}

inline bool combined_admits(Hash ticket, constant const uint *target) {
    uint words[8] = {
        ticket.lo.x, ticket.lo.y, ticket.lo.z, ticket.lo.w, ticket.hi.x, ticket.hi.y, ticket.hi.z, ticket.hi.w
    };
    // The highest differing word decides the little-endian comparison. Equality is a hit.
    #pragma clang loop unroll(full)
    for (int word = 7; word >= 0; word--) {
        if (words[word] > target[word]) return false;
        if (words[word] < target[word]) break;
    }
    return true;
}

// Four lanes are the four independent ChaCha quarter rounds in each half round.
inline void quarter(thread uint4 &a, thread uint4 &b, thread uint4 &c, thread uint4 &d) {
    a += b; d = rot(d ^ a, 16); c += d; b = rot(b ^ c, 12);
    a += b; d = rot(d ^ a, 8);  c += d; b = rot(b ^ c, 7);
}

// Both combined scanners draw the same 16 samples in slot order.
inline void slot_samples(Hash key, uint slot, uint rows, thread uint4 *samples) {
    uint4 init = uint4(0x61707865, 0x3320646e, 0x79622d32, 0x6b206574);
    uint4 counter = uint4(slot, 0, 0, 0);
    uint4 a = init, b = key.lo, c = key.hi, d = counter;
    #pragma clang loop unroll(full)
    for (uint r = 0; r < 4; ++r) {
        quarter(a,b,c,d); b = b.yzwx; c = c.zwxy; d = d.wxyz;
        quarter(a,b,c,d); b = b.wxyz; c = c.zwxy; d = d.yzwx;
    }
    uint4 size = uint4(rows);
    samples[0] = mulhi(a + init, size);
    samples[1] = mulhi(b + key.lo, size);
    samples[2] = mulhi(c + key.hi, size);
    samples[3] = mulhi(d + counter, size);
}
