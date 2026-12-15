#include <metal_stdlib>
#if DENSE_MATRIX
#include <metal_simdgroup_matrix>
#endif
using namespace metal;

#if TWO_ROW && (COMBO_BUILD != 2 || !SALT_BASE)
#error The two-row builder requires a pair table and precomputed zero-gradient salts.
#endif
#if DIRECT_FACTORS && !TWO_ROW || DIRECT_FACTORS == 2 && !PAIR_OUTPUT_MASK
#error Direct factors require a two-row builder; the input-first variant also requires its output mask.
#endif

#if DENSE_HALF && (!COMPACT_ROWS || !SHORT_DOT || !SHORT_MAC || GROUP_WIDTH != 256 || COMBO_BUILD || COMBO_READ || SINGLE_CACHE)
#error FP16 hidden accumulation requires the compact 256-thread exhaustive pipeline.
#endif
#if DENSE_MATRIX && (!COMPACT_ROWS || !SALT_BASE || GROUP_WIDTH != 128 || DENSE_HALF || COMBO_BUILD || COMBO_READ || SINGLE_CACHE)
#error Matrix tiling requires the compact 128-thread exhaustive pipeline and zero-gradient salts.
#endif

// KEP1 rows from neb_engines::table, padded to a four-byte boundary by the host.
// Conv layers have 40 int, 640 short, 40 short and 640 short entries.
// The two dense layers store (32+768) and (2+32) signed byte factors.
constant uint factor_offset = 2800;
constant uint factor_count = 834;
constant uint row_bytes = KEP1_ROW_BYTES;
struct Factors { char4 v[4]; };

#if DENSE_MATRIX
inline char4 load_dense4(device const uchar *p) {
    #if WIDE_LOAD
    return *((device const char4 *)p);
    #else
    return char4(as_type<char>(p[0]),as_type<char>(p[1]),as_type<char>(p[2]),as_type<char>(p[3]));
    #endif
}
#endif

// Dense factors are signed four-bit values. A product is at most 64 in
// magnitude, and the sum of sixteen fits exactly in a signed short.
#if SHORT_MAC
using Mac4 = short4;
#else
using Mac4 = int4;
#endif

inline uint fold(int grad, uint layer, uint weight) {
    return uint(clamp(grad, -256, 256)) ^ (7919u * layer + weight);
}

#if TWO_ROW
// Signed four-bit dense factors bound each product to [-56,64]. Two products
// always fit within the consensus clip, so their sum can be folded directly.
inline uint dense_pair_delta(short2 products, uint weight) {
    uint salt = 7919u*5+weight;
    return (uint(int(products.x)+products.y) ^ salt)-salt;
}
#endif

inline uint triangular(uint n) { return n*(n+1)/2; }
// Triple-prefix domains are bounded by the host before this multiplication.
inline uint tetrahedral(uint n) { return n*(n+1)*(n+2)/6; }

// A group shares the 16 samples selected by one nonce. Neighboring threads
// read consecutive weights of a sample. Each thread owns one digest lane.
kernel void kep1_digest(device const uchar *rows [[buffer(0)]],
                        device const uint *indices [[buffer(1)]],
                        device uint *digests [[buffer(2)]],
                        #if SINGLE_CACHE
                        device const uint *singles [[buffer(3)]],
                        #endif
                        #if COMBO_READ
                        device const uint *ranks [[buffer(4)]],
                        device const uint *combo_digests [[buffer(5)]],
                        #endif
                        #if COMBO_READ || COMBO_BUILD
                        constant uint *lookup_args [[buffer(6)]],
                        #endif
                        #if REUSE_PAIRS
                        device const uint *old_ranks [[buffer(7)]],
                        device const uint *old_values [[buffer(8)]],
                        constant uint &old_ready [[buffer(9)]],
                        #endif
                        #if PAIR_OUTPUT_MASK
                        device const uint *active_outputs [[buffer(10)]],
                        #endif
                        uint tid [[thread_index_in_threadgroup]],
                        uint group [[threadgroup_position_in_grid]],
                        uint dispatched_width [[threads_per_threadgroup]]) {
    #if DENSE_MATRIX
    constexpr uint width = GROUP_WIDTH;
    #else
    const uint width = (TWO_ROW || WIDE_LOAD) ? GROUP_WIDTH : dispatched_width;
    #endif
    #if TWO_ROW && DIRECT_FACTORS
    #define PAIR(e) char2(as_type<char>(rows[OFFSET(0)+factor_offset+(e)]),as_type<char>(rows[OFFSET(1)+factor_offset+(e)]))
    #elif TWO_ROW
    threadgroup char2 pair_factors[factor_count];
    #define PAIR(e) pair_factors[e]
    #elif DENSE_MATRIX
    // Output errors are shared. Each SIMD group loads its own input columns.
    threadgroup half dense_errors[32*16];
    #elif PLANAR
    threadgroup char4 planes[4][factor_count];
    #define FACTOR(e,w) planes[w][e]
    #else
    threadgroup Factors factors[factor_count];
    #define FACTOR(e,w) factors[e].v[w]
    #endif
    #if COMBO_BUILD
    uint combo = lookup_args[0] + group;
    uint component[3];
    #if COMBO_BUILD == 3
    uint lo = 0, hi = lookup_args[1];
    while (hi-lo > 1) {
        uint mid = (lo+hi)/2;
        if (tetrahedral(mid) <= combo) lo = mid; else hi = mid;
    }
    component[2] = indices[lo];
    combo -= tetrahedral(lo);
    #endif
    uint b = uint((sqrt(float(8u*combo+1u))-1.0f)*0.5f);
    while (triangular(b) > combo) --b;
    while (triangular(b+1) <= combo) ++b;
    #if REUSE_PAIRS
    uint old_a=old_ranks[combo-triangular(b)], old_b=old_ranks[b];
    if (old_a!=0xffffffffu && old_b!=0xffffffffu) {
        uint old_index=triangular(max(old_a,old_b))+min(old_a,old_b);
        if (old_index<old_ready) {
            if(tid<8) digests[group*8+tid]=old_values[old_index*8+tid];
            return;
        }
    }
    #endif
    component[0] = indices[combo-triangular(b)];
    component[1] = indices[b];
    constexpr uint samples = COMBO_BUILD;
    #define ROW(b) component[b]
    #elif COMPACT_ROWS
    device const uint *idx = indices + group * 16;
    uint samples = idx[0] >> 24;
    #define ROW(b) (idx[b] & 0x00ffffffu)
    #else
    device const uint *idx = indices + group * 16;
    constexpr uint samples = 16;
    #define ROW(b) idx[b]
    #endif
    #if COMBO_READ
    if (samples <= 1) {
        uint entry = samples == 0 ? 0 : ROW(0)+1;
        if (tid < 8) digests[group*8+tid] = singles[9*entry+1+tid];
        return;
    }
    if (samples == 2 || (COMBO_READ == 3 && samples == 3)) {
        uint a = ranks[ROW(0)], b = ranks[ROW(1)];
        uint c = samples == 2 ? 0 : ranks[ROW(2)];
        if (samples == 2 || max(max(a,b),c) < lookup_args[1]) {
            uint result;
            if (samples == 2) result = triangular(max(a,b)) + min(a,b);
            else {
                uint high = max(max(a,b),c), low = min(min(a,b),c);
                result = lookup_args[2] + tetrahedral(high) + triangular(a+b+c-high-low) + low;
            }
            if (tid < 8) digests[group*8+tid] = combo_digests[8*result+tid];
            return;
        }
    }
    #endif
    #if SINGLE_CACHE && !COMBO_READ
    // Every SIMD group classifies the same 16 rows. With at most one nonzero
    // gradient, clipping and folding have already been done for this exact sum.
    uint lane = tid % 32;
    uint entry = lane < samples ? ROW(lane)+1 : 0;
    uint live = singles[9*entry];
    uint count_live = simd_sum(live);
    if (count_live <= 1) {
        uint selected = simd_sum(live * entry);
        if (tid < 8) digests[group*8+tid] = singles[9*selected+1+tid];
        return;
    }
    #endif
    #if ROW_CACHE
    threadgroup uint offsets[16];
    if (tid < samples) offsets[tid] = ROW(tid) * row_bytes;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    #define OFFSET(b) offsets[b]
    #else
    #define OFFSET(b) (ROW(b) * row_bytes)
    #endif
    #if TWO_ROW && !DIRECT_FACTORS
    for (uint e = tid; e < factor_count; e += width)
        pair_factors[e]=char2(as_type<char>(rows[OFFSET(0)+factor_offset+e]),
                              as_type<char>(rows[OFFSET(1)+factor_offset+e]));
    #elif DENSE_MATRIX
    if (tid<16*8) {
        uint b=tid/8, e=4*(tid%8);
        char4 v=b<samples ? load_dense4(rows+OFFSET(b)+factor_offset+e) : char4(0);
        for (uint j=0;j<4;j++) dense_errors[(e+j)*16+b]=half(v[j]);
    }
    #elif WIDE_LOAD
    // Each padded row has 836 readable factor bytes, including two padding bytes.
    // Load four adjacent bytes per sample and transpose them into the dot-product lanes.
    constexpr uint words = (factor_count + 3) / 4;
    for (uint task=tid; task<4*words; task+=width) {
        uint w=task/words, e=4*(task%words);
        char4 v[4];
        for (uint b=0;b<4;b++) {
            uint sample=4*w+b;
            v[b]=sample<samples ? *((device const char4 *)(rows+OFFSET(sample)+factor_offset+e)) : char4(0);
        }
        for(uint j=0;j<4;j++) if(e+j<factor_count)
            FACTOR(e+j,w)=char4(v[0][j],v[1][j],v[2][j],v[3][j]);
    }
    #elif !TWO_ROW
    for (uint e = tid; e < factor_count; e += width) {
        for (uint w = 0; w < 4; w++) {
            char4 v;
            for (uint b = 0; b < 4; b++)
                v[b] = 4*w+b < samples ? as_type<char>(rows[OFFSET(4*w+b) + factor_offset + e]) : 0;
            FACTOR(e,w) = v;
        }
    }
    #endif
    #if !DIRECT_FACTORS
    threadgroup_barrier(mem_flags::mem_threadgroup);
    #endif
    uint sum = 0;
    #if DENSE_MATRIX
    if (tid < 40) {
        int grad = 0;
        for (uint b=0; b<samples; b++)
            grad += ((device const int *)(rows + OFFSET(b)))[tid];
        sum += fold(grad,1,tid);
    }
    // The remaining 1320 convolution weights are four-byte aligned pairs.
    // Widen before accumulating to preserve the full sum of 16 signed shorts.
    uint2 conv = 0;
    for (uint p=tid; p<660; p+=width) {
        int2 grad = 0;
        for (uint b=0; b<samples; b++)
            grad += int2(((device const short2 *)(rows + OFFSET(b) + 160))[p]);
        uint layer = p<320 ? 2 : (p<340 ? 3 : 4);
        uint weight = 2*(p - (p<320 ? 0 : (p<340 ? 320 : 340)));
        conv += uint2(fold(grad.x,layer,weight), fold(grad.y,layer,weight+1));
    }
    // Lane k owns digest words 2k and 2k+1 modulo eight. Combine pairs of
    // source lanes so each destination owns its ordinary digest word again.
    uint source = (tid%32)/2;
    uint2 words = simd_shuffle(conv,source) + simd_shuffle(conv,source+16);
    sum += words[tid&1];
    #else
    for (uint f = tid; f < 1360; f += width) {
        int grad = 0;
        for (uint b = 0; b < samples; b++) {
            device const uchar *row = rows + OFFSET(b);
            grad += f < 40 ? ((device const int *)row)[f] : ((device const short *)(row+160))[f-40];
        }
        if (f < 40) sum += fold(grad, 1, f);
        else if (f < 680) sum += fold(grad, 2, f-40);
        else if (f < 720) sum += fold(grad, 3, f-680);
        else sum += fold(grad, 4, f-720);
    }
    #endif
    #if SALT_BASE
    // K2-style zero-gradient digest, summed once for every dense weight
    // assigned to this thread. Active outputs below add their exact delta.
    uint terms = 24576 / width;
    sum += terms*(7919u*5 + tid) + width*terms*(terms-1)/2;
    #endif
    #if TWO_ROW
    #if DIRECT_FACTORS == 2
    uint mask=active_outputs[component[0]] | active_outputs[component[1]];
    for (uint q=tid;q<768;q+=width) {
        short2 input=short2(PAIR(32+q));
        for(uint active=mask;active;active &= active-1){
            uint o=ctz(active), weight=o*768+q;
            short2 p=input*short2(PAIR(o));
            sum+=dense_pair_delta(p,weight);
        }
    }
    #else
    #if PAIR_OUTPUT_MASK
    uint active=active_outputs[component[0]] | active_outputs[component[1]];
    while (active) {
        uint o=ctz(active);
        active &= active-1;
    #else
    for (uint o=0;o<32;o++) {
        if (!any(PAIR(o)!=0)) continue;
    #endif
        for (uint q=tid;q<768;q+=width) {
            short2 p=short2(PAIR(o))*short2(PAIR(32+q));
            uint weight=o*768+q;
            sum+=dense_pair_delta(p,weight);
        }
    }
    #endif
    for (uint i=tid;i<64;i+=width) {
        short2 p=short2(PAIR(800+i/32))*short2(PAIR(802+i%32));
        sum+=fold(int(p.x)+p.y,6,i);
    }
    #else
    #if DENSE_MATRIX
    uint simd=tid/32, lane=tid%32;
    // On Apple7 each lane owns two adjacent columns of an 8x8 matrix.
    // Each 16-lane half covers four rows, split into left and right 4x4 blocks.
    uint row = (lane/16)*4 + (lane/2)%4;
    uint column = ((lane/8)%2)*4 + (lane%2)*2;
    uint2 dense_sum = 0;
    uint active=0;
    for (uint o=0;o<32;o+=8) {
        threadgroup const half *errors=dense_errors+o*16;
        if (simd_any(errors[lane]!=0 || errors[lane+32]!=0 || errors[lane+64]!=0 || errors[lane+96]!=0))
            active |= 1u << (o/8);
    }
    // The same lane coordinates address a pair of input columns in each 8-row half.
    // Rows past the compact sample count contribute zero, including an empty upper half.
    if (active) {
        for (uint q=8*simd; q<768; q+=8*(GROUP_WIDTH/32)) {
            simdgroup_half8x8 b_low, b_high;
            uint offset = factor_offset + 32 + q + column;
            char2 low = row < samples ? *((device const char2 *)(rows + OFFSET(row) + offset)) : char2(0);
            char2 high = row+8 < samples ? *((device const char2 *)(rows + OFFSET(row+8) + offset)) : char2(0);
            for (uint j=0; j<2; j++) {
                b_low.thread_elements()[j] = half(low[j]);
                b_high.thread_elements()[j] = half(high[j]);
            }
            for (uint outputs=active; outputs; outputs&=outputs-1) {
                uint o=8*ctz(outputs);
                simdgroup_half8x8 a_low,a_high;
                simdgroup_load(a_low,dense_errors+o*16,16);
                simdgroup_load(a_high,dense_errors+o*16+8,16);
                // All partial sums are integers with magnitude at most 1024, exact in half.
                simdgroup_half8x8 product=make_filled_simdgroup_matrix<half,8,8>(half(0));
                simdgroup_multiply_accumulate(product,a_low,b_low,product);
                simdgroup_multiply_accumulate(product,a_high,b_high,product);
                uint weight=(o+row)*768+q+column;
                for (uint j=0;j<2;j++) {
                    int grad = int(product.thread_elements()[j]);
                    dense_sum[j] += fold(grad,5,weight+j) - (7919u*5+weight+j);
                }
            }
        }
    }
    // Restore digest lane = weight % 8 before the common XOR-shuffle reduction.
    // Each lane takes one column from two rows four apart.
    uint src = 2*(lane/8) + 2*(lane&4) + ((lane/2)&1);
    uint2 pair_sum = simd_shuffle(dense_sum, src) + simd_shuffle(dense_sum, src+16);
    sum += pair_sum[lane&1];
    #else
    for (uint o = 0; o < 32; o++) {
        Factors err;
        for (uint w = 0; w < 4; w++) err.v[w] = FACTOR(o,w);
        // An output with zero error in all samples has zero gradient.
        // Its digest entries still contribute their weight-dependent salts.
        if (!any((err.v[0] | err.v[1] | err.v[2] | err.v[3]) != 0)) {
            #if !SALT_BASE
            uint steps = 768 / width;
            sum += steps * (7919u*5 + o*768 + tid) + width*steps*(steps-1)/2;
            #endif
        } else {
            for (uint q = tid; q < 768; q += width) {
                #if DENSE_HALF
                // The signed 4-bit factors give at most sixteen integer products
                // of magnitude 64. Every partial sum is exact in binary16.
                half4 products = 0;
                for (uint w = 0; w < 4; w++) {
                    if (4*w >= samples) continue;
                    char4 input = FACTOR(32+q,w);
                    products = fma(half4(err.v[w]), half4(input), products);
                }
                #else
                Mac4 products = 0;
                for (uint w = 0; w < 4; w++)
                    #if SHORT_DOT
                    if (4*w < samples)
                    #endif
                    products += Mac4(err.v[w]) * Mac4(FACTOR(32+q,w));
                #endif
                sum += fold(products.x + products.y + products.z + products.w, 5, o*768+q);
                #if SALT_BASE
                sum -= 7919u*5 + o*768 + q;
                #endif
            }
        }
    }
    #endif
    #if DENSE_MATRIX
    // The final two outputs share the same 32 inputs. Each lane folds both
    // weights into the same digest word because their indices differ by 32.
    if (tid < 32) {
        short2 grad = 0;
        for (uint b=0; b<samples; b++) {
            device const uchar *tail = rows + OFFSET(b) + factor_offset + 800;
            short2 errors = short2(*((device const char2 *)tail));
            grad += errors * short(as_type<char>(tail[2+tid]));
        }
        sum += fold(grad.x,6,tid) + fold(grad.y,6,tid+32);
    }
    #else
    for (uint f=tid; f<64; f+=GROUP_WIDTH) {
        Mac4 products = 0;
        for (uint w = 0; w < 4; w++)
            products += Mac4(FACTOR(800+f/32,w)) * Mac4(FACTOR(802+f%32,w));
        sum += fold(products.x + products.y + products.z + products.w, 6, f);
    }
    #endif
    #endif
    // The M1 Max has 32 lanes per SIMD group. Fold the four copies of each
    // digest lane, then combine the SIMD groups in the threadgroup.
    sum += simd_shuffle_xor(sum, 8);
    sum += simd_shuffle_xor(sum, 16);
    #if GROUP_WIDTH == 32
    if (tid < 8) digests[8*group+tid] = sum;
    #else
    threadgroup uint partial[GROUP_WIDTH/32][8];
    if ((tid % 32) < 8) partial[tid/32][tid%8] = sum;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid < 8) {
        uint total = 0;
        for (uint i = 0; i < width/32; i++) total += partial[i][tid];
        digests[8*group+tid] = total;
    }
    #endif
}
