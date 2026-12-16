// One 32-lane SIMD group builds one exact unordered pair or triple. Repeated
// ranks are valid. The host caps triple ranks at 1024, so these products fit in uint.
static_assert(KEP1_ROW_BYTES % 16 == 0, "uint4 row alignment");
static_assert(KEP1_HIDDEN_MASK % 4 == 0 && KEP1_HIDDEN_MASK + 4 <= KEP1_ROW_BYTES, "hidden mask alignment");
inline uint pair_base(uint b) { return b*(b+1)/2; }
inline uint triple_base(uint c) { return c*(c+1)*(c+2)/6; }
inline uint triple_fold(int grad, uint layer, uint weight) {
    return uint(clamp(grad,-256,256)) ^ (7919u*layer+weight);
}
inline short3 triple_factors(device const char *a, device const char *b, device const char *c, uint i) {
    return short3(a[i],b[i],c[i]);
}
inline int triple_product(short3 error, short3 input) {
    // Signed four-bit factors. Three products sum to at most 192 in magnitude.
    short3 p=error*input;
    return int(p.x)+p.y+p.z;
}

// Each hidden output has 768 inputs. Each lane owns six aligned groups
// of four consecutive weights. Collapse the 32 lanes into 8 digest words.
inline uint hidden_word(uint4 v, uint lane) {
    v+=simd_shuffle_xor(v,2);
    v+=simd_shuffle_xor(v,4);
    v+=simd_shuffle_xor(v,8);
    v+=simd_shuffle_xor(v,16);
    v=simd_shuffle(v,(lane>>2)&1u);
    return v[lane&3u];
}
inline uint4 fold_hidden(short4 g, uint o, uint q) {
    // Three signed four-bit products sum to [-192,192], inside the clip.
    return uint4(int4(g)) ^ (uint4(0,1,2,3)+(7919u*5+768*o+q));
}
inline short4 hidden_product(device const char *row, uint o, uint q) {
    // Row stride, byte 2832 and q all have four-byte alignment.
    return short4(*((device const char4 *)(row+32+q))) * short(row[o]);
}

// Cache the independently folded outputs, not a clipped sum of whole digests.
// A zero error makes the third row contribute exactly zero to that output.
kernel void tess_hidden_pairs(device const uchar *rows [[buffer(0)]],
                              device const uint *ids [[buffer(1)]],
                              device uint *hidden [[buffer(2)]],
                              constant const uint &single [[buffer(3)]],
                              uint pair [[threadgroup_position_in_grid]],
                              uint lane [[thread_index_in_simdgroup]]) {
    uint hi=uint((sqrt(float(8*pair+1))-1.0f)*0.5f);
    while (pair_base(hi)>pair) --hi;
    while (pair_base(hi+1)<=pair) ++hi;
    uint lo=pair-pair_base(hi);
    if (single) lo=hi=pair;
    device const char *a=(device const char *)(rows+KEP1_ROW_BYTES*ids[lo]+2800);
    device const char *b=(device const char *)(rows+KEP1_ROW_BYTES*ids[hi]+2800);
    for (uint o=0;o<32;o++) {
        uint4 sum=0;
        for (uint q=4*lane;q<768;q+=128)
            sum+=fold_hidden(hidden_product(a,o,q)+(single ? short4(0) : hidden_product(b,o,q)),o,q);
        uint word=hidden_word(sum,lane);
        if (lane<8) hidden[256*pair+8*o+lane]=word;
    }
}

inline uint3 decode_tess(uint index, uint limit) {
    // (hi+1)^3 - (hi+1) = 6*triple_base(hi). Only the integer
    // comparisons decide the rank, including at a repeated-row boundary.
    uint hi=min(limit-1,uint(powr(float(6*index+1),1.0f/3.0f)));
    while (triple_base(hi)>index) --hi;
    while (hi+1<limit && triple_base(hi+1)<=index) ++hi;
    uint pair=index-triple_base(hi);
    uint mid=uint((sqrt(float(8*pair+1))-1.0f)*0.5f);
    while (pair_base(mid)>pair) --mid;
    while (pair_base(mid+1)<=pair) ++mid;
    return uint3(pair-pair_base(mid),mid,hi);
}

// Host puts surviving ranks first, in increasing old-rank order. One thread
// copies one entire digest. This kernel is restricted to a proven ready prefix.
kernel void tess_remap(constant const uint *params [[buffer(0)]],
                       device const uint *ranks [[buffer(1)]],
                       device const Hash *previous [[buffer(2)]],
                       device Hash *current [[buffer(3)]],
                       uint i [[thread_position_in_grid]]) {
    uint idx=params[0]+i;
    if (idx>=params[1]) return;
    uint3 r=decode_tess(idx,params[2]);
    uint src=triple_base(ranks[r.z])+pair_base(ranks[r.y])+ranks[r.x];
    current[idx]=previous[src];
}

// Widen before addition. After clipping, the largest salt is
// 4*7919+639 = 32315. XOR preserves the sign bit, so sign-extending
// the 16-bit result reproduces the original 32-bit digest word.
inline uint4 fold_conv(int4 g, uint4 salt) {
    return uint4(int4(short4(clamp(g,int4(-256),int4(256)))^short4(salt)));
}

template<bool triple>
inline uint convolution(device const uchar *a, device const uchar *b, device const uchar *c, uint lane) {
    uint sum=0;
    for (uint w=lane;w<40;w+=32) {
        int grad=((device const int *)a)[w]+((device const int *)b)[w]+(triple ? ((device const int *)c)[w] : 0);
        sum+=triple_fold(grad,1,w);
    }
    if (triple) {
        // Eight signed shorts per aligned load. Layer boundaries at 80
        // and 85 groups preserve weight modulo eight in every layer.
        uint4 lower=0,upper=0;
        #pragma clang loop unroll(full)
        for (uint q=lane;q<165;q+=32) {
            uint4 aa=((device const uint4 *)(a+160))[q];
            uint4 bb=((device const uint4 *)(b+160))[q];
            int4 l=int4(as_type<short4>(aa.xy))+int4(as_type<short4>(bb.xy));
            int4 h=int4(as_type<short4>(aa.zw))+int4(as_type<short4>(bb.zw));
            uint4 cc=((device const uint4 *)(c+160))[q];
            l+=int4(as_type<short4>(cc.xy));
            h+=int4(as_type<short4>(cc.zw));
            uint layer=q<80 ? 2 : (q<85 ? 3 : 4);
            uint w=8*(q-(q<80 ? 0 : (q<85 ? 80 : 85)));
            uint4 salt=uint4(0,1,2,3)+w+7919u*layer;
            lower+=fold_conv(l,salt);
            upper+=fold_conv(h,salt+4u);
        }
        lower+=simd_shuffle_xor(lower,4);
        upper+=simd_shuffle_xor(upper,4);
        uint4 v=(lane&4)?upper:lower;
        v+=simd_shuffle_xor(v,2);
        uint2 halves=(lane&2)?v.zw:v.xy;
        halves+=simd_shuffle_xor(halves,1);
        sum+=(lane&1)?halves.y:halves.x;
        return sum;
    }
    // Pairs keep the four-weight path.
    uint4 conv4=0;
    #pragma clang loop unroll(full)
    for (uint q=lane;q<330;q+=32) {
        int4 g=int4(((device const short4 *)(a+160))[q])+int4(((device const short4 *)(b+160))[q]);
        uint layer=q<160 ? 2 : (q<170 ? 3 : 4);
        uint w=4*(q-(q<160 ? 0 : (q<170 ? 160 : 170)));
        conv4+=uint4(clamp(g,int4(-256),int4(256)))^(uint4(0,1,2,3)+w+7919u*layer);
    }
    // Fold groups with equal weight mod 8. Select a component using
    // lane bits 1 and 2, then move parity into bit 2 of the digest index.
    conv4+=simd_shuffle_xor(conv4,2);
    uint2 halves=(lane&2)?conv4.zw:conv4.xy;
    halves+=simd_shuffle_xor(halves,4);
    uint word=(lane&4)?halves.y:halves.x;
    sum+=simd_shuffle(word,(lane&26u)|((lane&1u)<<2)|((lane>>2)&1u));
    return sum;
}

template<bool triple>
inline uint final_layer(device const char *fa, device const char *fb, device const char *fc, uint lane) {
    uint sum=0;
    short3 final_input=triple_factors(fa,fb,fc,802+lane);
    if (!triple) final_input.z=0;
    for (uint o=0;o<2;o++) {
        int g=triple_product(triple_factors(fa,fb,fc,800+o),final_input);
        sum+=triple_fold(g,6,32*o+lane);
    }
    return sum;
}

inline uint outer_layers(device const uchar *a, device const uchar *b, device const uchar *c, uint lane) {
    return convolution<true>(a,b,c,lane) +
        final_layer<true>((device const char *)(a+2800),(device const char *)(b+2800),
                          (device const char *)(c+2800),lane);
}

inline uint refresh_word(device const uchar *row, uint word) {
    return ((device const uint *)(row+2800))[word];
}

// The hidden factors match. A weight cancels if all three terms are
// unchanged. For every other weight, clip and salt each full sum separately.
inline uint sparse_delta(device const uchar *a, device const uchar *b, device const uchar *c,
                         device const uchar *na, device const uchar *nb, device const uchar *nc, uint lane) {
    uint flags=refresh_word(a,8)|refresh_word(b,8)|refresh_word(c,8);
    uint delta=0;
    if (flags&1u) {
        for (uint w=lane;w<40;w+=32) {
            int before=((device const int *)a)[w]+((device const int *)b)[w]+((device const int *)c)[w];
            int after=((device const int *)na)[w]+((device const int *)nb)[w]+((device const int *)nc)[w];
            delta+=triple_fold(after,1,w)-triple_fold(before,1,w);
        }
    }
    // Each group of eight lanes covers one digest word per lane.
    uint group=lane/8;
    for (uint bank=0;bank<2;bank++) {
        uint j=2*group+bank;
        uint changed=refresh_word(a,j)|refresh_word(b,j)|refresh_word(c,j);
        for (;changed;changed&=changed-1) {
            uint q=128*bank+4*ctz(changed)+group;
            uint i=8*q+(lane&7);
            uint layer=q<80 ? 2 : (q<85 ? 3 : 4);
            uint w=i-(q<80 ? 0 : (q<85 ? 640 : 680));
            int before=int(((device const short *)(a+160))[i])+int(((device const short *)(b+160))[i])
                      +int(((device const short *)(c+160))[i]);
            int after=int(((device const short *)(na+160))[i])+int(((device const short *)(nb+160))[i])
                     +int(((device const short *)(nc+160))[i]);
            delta+=triple_fold(after,layer,w)-triple_fold(before,layer,w);
        }
    }
    if (flags&2u) {
        delta+=final_layer<true>((device const char *)(na+2800),(device const char *)(nb+2800),
                                 (device const char *)(nc+2800),lane)
              -final_layer<true>((device const char *)(a+2800),(device const char *)(b+2800),
                                 (device const char *)(c+2800),lane);
    }
    return delta;
}

template<bool sparse>
kernel void refresh_triples(constant const uint *params [[buffer(0)]],
                         device const uchar *rows [[buffer(1)]],
                         device const uint *ids [[buffer(2)]],
                         device uint *dest [[buffer(3)]],
                         device const uchar *prior [[buffer(4)]],
                         device const uint *old [[buffer(5)]],
                         uint tid [[thread_position_in_grid]],
                         uint lane [[thread_index_in_simdgroup]]) {
    uint index=params[0]+tid/32;
    uint3 r=decode_tess(index,params[1]);
    device const uchar *a=prior+KEP1_ROW_BYTES*r.x;
    device const uchar *b=prior+KEP1_ROW_BYTES*r.y;
    device const uchar *c=prior+KEP1_ROW_BYTES*r.z;
    device const uchar *na=rows+KEP1_ROW_BYTES*ids[r.x];
    device const uchar *nb=rows+KEP1_ROW_BYTES*ids[r.y];
    device const uchar *nc=rows+KEP1_ROW_BYTES*ids[r.z];
    uint delta=sparse ? sparse_delta(a,b,c,na,nb,nc,lane)
                      : outer_layers(na,nb,nc,lane)-outer_layers(a,b,c,lane);
    delta+=simd_shuffle_xor(delta,8);
    delta+=simd_shuffle_xor(delta,16);
    if (lane<8) {
        uint x=*((device const uint *)(a+KEP1_HIDDEN_MASK));
        uint y=*((device const uint *)(b+KEP1_HIDDEN_MASK));
        uint z=*((device const uint *)(c+KEP1_HIDDEN_MASK));
        uint hi=max(x,max(y,z)),lo=min(x,min(y,z));
        uint src=triple_base(hi)+pair_base(x+y+z-hi-lo)+lo;
        dest[8*index+lane]=old[8*src+lane]+delta;
    }
}

template [[host_name("tess_refresh")]]
kernel void refresh_triples<false>(constant const uint *, device const uchar *, device const uint *,
    device uint *, device const uchar *, device const uint *, uint, uint);
template [[host_name("tess_sparse_refresh")]]
kernel void refresh_triples<true>(constant const uint *, device const uchar *, device const uint *,
    device uint *, device const uchar *, device const uint *, uint, uint);

// Both the pair and triple paths reuse an output only if the omitted
// error is zero. The other outputs must sum the original signed factors.
template<bool triple>
kernel void build_combinations(
    constant const uint *params [[buffer(0)]],
    device const uchar *rows [[buffer(1)]],
    device const uint *ids [[buffer(2)]],
    device uint *dest [[buffer(3)]],
    device const uint *remap [[buffer(4)]],
    device const uint *old [[buffer(5)]],
    device const uint *hidden [[buffer(6)]],
    uint tid [[thread_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]]) {
    uint index=params[0]+tid/32;
    uint lo,mid,hi;
    if (triple) {
        uint3 ranks=decode_tess(index,params[1]);
        lo=ranks.x; mid=ranks.y; hi=ranks.z;
    } else {
        mid=uint((sqrt(float(8*index+1))-1.0f)*0.5f);
        while (pair_base(mid)>index) --mid;
        while (pair_base(mid+1)<=index) ++mid;
        lo=index-pair_base(mid);
        hi=mid;
    }
    if (params[2]) {
        uint3 prior=uint3(remap[lo],remap[mid],remap[hi]);
        uint largest=max(max(prior.x,prior.y),prior.z);
        if (largest<params[3]) {
            uint smallest=min(min(prior.x,prior.y),prior.z);
            uint middle=prior.x+prior.y+prior.z-largest-smallest;
            uint src=triple ? triple_base(largest)+pair_base(middle)+smallest : pair_base(largest)+smallest;
            if (src<params[2]) {
                if (lane<8) dest[8*index+lane]=old[8*src+lane];
                return;
            }
        }
    }
    device const uchar *a=rows+KEP1_ROW_BYTES*ids[lo];
    device const uchar *b=rows+KEP1_ROW_BYTES*ids[mid];
    device const uchar *c=rows+KEP1_ROW_BYTES*ids[hi];
    uint sum=convolution<triple>(a,b,c,lane);
    device const char *fa=(device const char *)(a+2800);
    device const char *fb=(device const char *)(b+2800);
    device const char *fc=(device const char *)(c+2800);
    // Eight lanes read one folded pair output. Pick any row with zero
    // error to omit. Outputs with three nonzero errors are handled below.
    uint ab=pair_base(mid)+lo, ac=pair_base(hi)+lo, bc=pair_base(hi)+mid;
    // Each row stores its exact nonzero hidden error mask in the padding.
    uint ma=*((device const uint *)(a+KEP1_HIDDEN_MASK));
    uint mb=*((device const uint *)(b+KEP1_HIDDEN_MASK));
    uint mc=triple ? *((device const uint *)(c+KEP1_HIDDEN_MASK)) : 0xffffffffu;
    uint common=ma&mb&mc;
    #pragma clang loop unroll(full)
    for (uint o=lane/8;o<32;o+=4) {
        uint bit=1u<<o;
        if (!(common&bit)) {
            uint pair=!(ma&bit) ? bc : (!(mb&bit) ? ac : ab);
            uint record=triple ? pair : ((ma&bit) ? lo : mid);
            sum+=hidden[256*record+8*o+(lane&7)];
        }
    }
    if (common) {
        // Each lane's 24 inputs are identical for every common output.
        // Keep the signed bytes in registers and widen before multiplication.
        char4 ax[6], bx[6], cx[6];
        #pragma clang loop unroll(full)
        for (uint k=0;k<6;k++) {
            uint i=32+4*lane+128*k;
            ax[k]=*((device const char4 *)(fa+i));
            bx[k]=*((device const char4 *)(fb+i));
            if (triple) cx[k]=*((device const char4 *)(fc+i));
        }
        uint4 dense=0;
        for (uint outputs=common;outputs;outputs&=outputs-1) {
            uint o=ctz(outputs);
            #pragma clang loop unroll(full)
            for (uint k=0;k<6;k++) {
                short4 g=short4(ax[k])*short(fa[o])+short4(bx[k])*short(fb[o]);
                if (triple) g+=short4(cx[k])*short(fc[o]);
                dense+=fold_hidden(g,o,4*lane+128*k);
            }
        }
        // Even and odd lanes start with columns 0..3 and 4..7. Reduce
        // within each group of eight, discarding half the components at
        // each step. Swap lane bits 0 and 2 to restore weight modulo 8
        // before sharing the final two reductions with the other layers.
        dense+=simd_shuffle_xor(dense,2);
        uint2 pair=(lane&2) ? dense.zw : dense.xy;
        pair+=simd_shuffle_xor(pair,4);
        uint term=(lane&4) ? pair.y : pair.x;
        uint source=(lane&26u)|((lane&1u)<<2)|((lane>>2)&1u);
        sum+=simd_shuffle(term,source);
    }
    sum+=final_layer<triple>(fa,fb,fc,lane);
    sum+=simd_shuffle_xor(sum,8);
    sum+=simd_shuffle_xor(sum,16);
    if (lane<8) dest[8*index+lane]=sum;
}

// Specialize the common pair path so a third row consumes no registers.
template [[host_name("build_cached_pairs")]]
kernel void build_combinations<false>(constant const uint *, device const uchar *,
    device const uint *, device uint *, device const uint *, device const uint *,
    device const uint *, uint, uint);
template [[host_name("build_tess_triples")]]
kernel void build_combinations<true>(constant const uint *, device const uchar *,
    device const uint *, device uint *, device const uint *, device const uint *,
    device const uint *, uint, uint);
