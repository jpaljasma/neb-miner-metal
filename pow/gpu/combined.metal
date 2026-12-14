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
