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

// args: header prefix chaining value [8], header tail [3], start, count, target [8].
kernel void finish_combined(constant const uint *args [[buffer(0)]],
                            device const Hash *slot0 [[buffer(1)]],
                            device const Hash *slot1 [[buffer(2)]],
                            device atomic_uint &hit_count [[buffer(3)]],
                            device uint *hits [[buffer(4)]],
                            #if PREPARED_KEYS
                            device const Hash *keys [[buffer(5)]],
                            #endif
                            uint i [[thread_position_in_grid]]) {
    if (i >= args[12]) return;

    uint nonce = args[11] + i;
    #if PREPARED_KEYS
    Hash key = keys[i];
    #else
    Hash key = nonce_key(args, nonce);
    #endif

    Hash first = slot0[i], second = slot1[i];
    if (!combined_admits(combined_hash(first, second, key, args), args + 13)) return;
    uint at = atomic_fetch_add_explicit(&hit_count, 1u, memory_order_relaxed);
    hits[at] = nonce;
}
