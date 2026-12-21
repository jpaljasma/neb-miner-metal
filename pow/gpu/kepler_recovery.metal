// Appended to combined_pairs.metal only for completed Kepler and TESS pairs.
// Tags distinguish rows with no convolution contributions (anchors).
constant uint recovered_bit = 1u << 30;
inline uint recovery_pair(uint a, uint b) {
    uint hi=max(a,b);
    return hi*(hi+1)/2+min(a,b);
}

#if !DIRECT_RECOVERY
// A digest lane folds every eighth weight. Three signed four-bit products
// have magnitude at most 192, so the final layer needs no saturation.
inline uint4 final_words(device const char4 *tail, uint a, uint b, uint c, uint offset) {
    uint4 sum=0;
    #pragma clang loop unroll(full)
    for (uint w=offset; w<16; w+=2) {
        int4 g=int4(tail[16*a+w])+int4(tail[16*b+w])+int4(tail[16*c+w]);
        sum+=uint4(g)^(7919u*6+4*w+uint4(0,1,2,3));
    }
    return sum;
}

kernel void build_residual(device const Hash *pairs [[buffer(0)]],
                           device const uint *singles [[buffer(1)]],
                           device const uint *ids [[buffer(2)]],
                           device const char4 *tail [[buffer(3)]],
                           device Hash *out [[buffer(4)]],
                           constant const uint *args [[buffer(5)]],
                           uint i [[thread_position_in_grid]]) {
    uint count=args[0], empty=args[1];
    if (i>=count+empty+1) return;
    uint a=empty,b=empty;
    Hash h;
    if (i<count) {
        b=uint((sqrt(float(8*i+1))-1.0f)*0.5f);
        while (b*(b+1)/2>i) --b;
        while ((b+1)*(b+2)/2<=i) ++b;
        a=i-b*(b+1)/2;
        h=pairs[i];
    } else {
        if (i>count) a=i-count-1;
        h=read_digest(single_tag|(a==empty?0u:1+ids[a]),singles,pairs);
    }
    out[i]={h.lo-final_words(tail,a,b,empty,0),h.hi-final_words(tail,a,b,empty,1)};
}
#endif

inline uint recovery_lookup(Hash key, uint n, device const ushort *tags, device const uint *ids,
                            device const uint *masks, thread uint &extra) {
    uint4 samples[4];
    slot_samples(key,0,n,samples);
    uint sum=0;
    ushort peak=0;
    short bottom=0;
    #pragma clang loop unroll(full)
    for (uint k=0;k<8;k++) {
        uint4 group=samples[k/2];
        uint2 p=(k&1)?group.zw:group.xy;
        ushort x=tags[p.x],y=tags[p.y];
        sum+=uint(x)+uint(y);
        // Largest useful sum is one anchor plus two ordinary rows, ranks < 6000.
        if ((k==1 || k>=3) && sum>=32768u+2u*49152u+3u*6000u) return missing;
        peak=max(peak,max(x,y));
        // Live tags are negative as shorts. This skips idle zeros.
        bottom=min(bottom,min(as_type<short>(x),as_type<short>(y)));
    }
    if (!sum) return single_tag;
    uint b=peak&16383u;
    if (sum<65536) return single_tag | (1+ids[b]);
    uint low=uint(int(bottom)+65536);
    uint c=low&16383u;
    uint middle=sum-peak-low;
    if (!middle) return recovery_pair(b,c);
    // Two remaining tags imply four or more draws. Triples need an anchor
    // and no hidden output with three contributing rows.
    if (middle>=65536 || low>=49152) return missing;
    uint a=middle&16383u;
    if (masks[a]&masks[b]&masks[c]) return missing;
    // Three 13-bit ranks and a 24-bit dispatch offset fit alongside bit 30.
    extra=c&255u;
    return recovered_bit|((c&3840u)<<18)|((c&4096u)<<19)|(b<<13)|a;
}

#if SEPARATE
// Live tags are negative when interpreted as shorts. A triple that
// survives the sum bound has at least one anchor, always the smallest tag.
inline uint anchor_lookup(Hash key, uint n, device const ushort *tags, device const uint *ids,
                          device const uint *masks, thread uint &extra) {
    uint4 samples[4];
    slot_samples(key,0,n,samples);
    constexpr uint anchor=45312u, ordinary=60416u;
    uint sum=0;
    ushort peak=0;
    short mins[8];
    #pragma clang loop unroll(full)
    for (uint k=0;k<8;k++) {
        uint4 group=samples[k/2];
        uint2 p=(k&1)?group.zw:group.xy;
        ushort x=tags[p.x],y=tags[p.y];
        sum+=uint(x)+uint(y);
        if ((k==1 || k>=3) && sum>=3*ordinary) return missing;
        peak=max(peak,max(x,y));
        mins[k]=min(as_type<short>(x),as_type<short>(y));
    }
    if (!sum) return single_tag;
    uint b=uint(peak)-(peak>=ordinary ? ordinary : anchor);
    if (sum<2*anchor) return single_tag | (1+ids[b]);
    if (sum<3*anchor) {
        uint other=sum-peak;
        return recovery_pair(b,other-(other>=ordinary ? ordinary : anchor));
    }
    short low=min(min(min(mins[0],mins[1]),min(mins[2],mins[3])),
                  min(min(mins[4],mins[5]),min(mins[6],mins[7])));
    uint bottom=uint(as_type<ushort>(low));
    uint c=bottom-anchor;
    uint middle=sum-peak-bottom;
    uint a=middle-(middle>=ordinary ? ordinary : anchor);
    if (masks[a]&masks[b]&masks[c]) return missing;
    extra=c&255u;
    return recovered_bit|((c&3840u)<<18)|((c&4096u)<<19)|(b<<13)|a;
}
#endif

// Lane i owns the i-th unordered pair. A full SIMD group writes one word.
// Out-of-range lanes in the last word stay active for the reduction.
kernel void build_disjoint(device const uint *support [[buffer(0)]],
                           device uint *out [[buffer(1)]],
                           constant uint &count [[buffer(2)]],
                           uint i [[thread_position_in_grid]],
                           uint lane [[thread_index_in_simdgroup]]) {
    if ((i & ~31u) >= count) return;
    uint flag = 0;
    if (i < count) {
        uint b = uint((sqrt(float(8*i+1))-1.0f)*0.5f);
        while (b*(b+1)/2 > i) --b;
        while ((b+1)*(b+2)/2 <= i) ++b;
        uint a = i - b*(b+1)/2;
        uint common = 0;
        for (uint j=0; j<43 && !common; ++j)
            common = support[a*43+j] & support[b*43+j];
        if (!common) flag=1u<<lane;
    }
    uint bits=simd_sum(flag);
    if (simd_is_first()) out[i>>5]=bits;
}

inline bool disjoint_pair(uint a,uint b,device const uint *bitmap) {
    uint p=recovery_pair(a,b);
    return (bitmap[p>>5] & (1u<<(p&31))) != 0;
}

inline uint bitmap_lookup(Hash key, uint n, device const ushort *tags, device const uint *ids,
                          device const uint *masks, device const uint *bitmap, thread uint &extra) {
    uint4 samples[4];
    slot_samples(key,0,n,samples);
    constexpr uint tag=32768u;
    // Even 4*6499 < tag. Four live draws always reject, including repeats.
    uint sum=0;
    ushort peak=0;
    short low=0;
    #pragma clang loop unroll(full)
    for (uint k=0;k<8;k++) {
        uint4 group=samples[k/2];
        uint2 p=(k&1)?group.zw:group.xy;
        ushort x=tags[p.x],y=tags[p.y];
        sum+=uint(x)+uint(y);
        peak=max(peak,max(x,y));
        low=min(low,min(as_type<short>(x),as_type<short>(y)));
        if ((k==1 || k>=3) && sum>=4*tag) return missing;
    }
    if (!sum) return single_tag;
    uint b=uint(peak)-tag;
    uint c=uint(as_type<ushort>(low))-tag;
    if (sum<2*tag) return single_tag | (1+ids[b]);
    if (sum<3*tag) return recovery_pair(b,c);
    uint a=sum-3*tag-b-c;
    if (masks[a]&masks[b]&masks[c]) return missing;
    if (!(disjoint_pair(a,b,bitmap) || disjoint_pair(a,c,bitmap) || disjoint_pair(b,c,bitmap))) return missing;
    extra=c&255u;
    return recovered_bit|((c&3840u)<<18)|((c&4096u)<<19)|(b<<13)|a;
}

kernel void screen_recovery(constant const uint *args [[buffer(0)]],
                            device const uint *ids [[buffer(2)]],
                            device atomic_uint *counts [[buffer(9)]],
                            device Pending *pending [[buffer(11)]],
                            device const ushort *tags [[buffer(13)]],
                            device const uint *masks [[buffer(14)]],
                            #if TRIPLES && !SEPARATE
                            device const uint *bitmap [[buffer(17)]],
                            #endif
                            uint i [[thread_position_in_grid]]) {
    uint nonce=args[11]+i;
    Hash key=nonce_key<true>(args,nonce);
    uint extra=0;
    #if SEPARATE
    uint first=anchor_lookup(key,args[12],tags,ids,masks,extra);
    #elif TRIPLES
    uint first=bitmap_lookup(key,args[12],tags,ids,masks,bitmap,extra);
    #else
    uint first=recovery_lookup(key,args[12],tags,ids,masks,extra);
    #endif
    if (first==missing || i>=args[41]) return;
    uint queue=(first>>30)&1u;
    if (queue) nonce=i|(extra<<24);
    uint at=atomic_fetch_add_explicit(counts+2+queue,1u,memory_order_relaxed);
    if (at<args[43])
        pending[at+args[43]*queue]={packed_uint4(key.lo),packed_uint4(key.hi),nonce,first};
}

kernel void recovery_groups(device atomic_uint *counts [[buffer(0)]],
                            device uint *groups [[buffer(1)]]) {
    uint n=atomic_load_explicit(counts+2,memory_order_relaxed);
    uint extra=atomic_load_explicit(counts+3,memory_order_relaxed);
    #if SEPARATE
    groups[3]=max(1u,(extra+127u)/128u);
    groups[4]=1; groups[5]=1;
    #else
    n+=extra;
    #endif
    groups[0]=max(1u,(n+127u)/128u);
    groups[1]=1; groups[2]=1;
}

#if !DIRECT_RECOVERY
// For layers 1-5 each weight depends on at most two draws. Inclusion-exclusion
// therefore works even after clipping and salting. Recompute layer 6 exactly.
inline Hash recover(uint entry, uint c, device const char4 *tail, device const Hash *r, uint count) {
    uint a=entry&8191u,b=(entry>>13)&8191u;
    Hash ab=r[recovery_pair(a,b)],ac=r[recovery_pair(a,c)],bc=r[recovery_pair(b,c)];
    Hash zero=r[count],x=r[count+1+a],y=r[count+1+b],z=r[count+1+c];
    return {ab.lo+ac.lo+bc.lo+zero.lo-x.lo-y.lo-z.lo+final_words(tail,a,b,c,0),
            ab.hi+ac.hi+bc.hi+zero.hi-x.hi-y.hi-z.hi+final_words(tail,a,b,c,1)};
}

#else
// Pair inclusion-exclusion is exact for layers 1-5. Undo its layer-6
// contribution in registers, then add the true three-row salted products.
inline uint4 tail_correction(device const char4 *tail, uint a, uint b, uint c, uint offset) {
    uint4 delta=0;
    #pragma clang loop unroll(full)
    for (uint w=offset; w<16; w+=2) {
        int4 x=int4(tail[16*a+w]), y=int4(tail[16*b+w]), z=int4(tail[16*c+w]);
        uint4 salt=7919u*6+4*w+uint4(0,1,2,3);
        delta+=(uint4(x+y+z)^salt)+(uint4(x)^salt)+(uint4(y)^salt)+(uint4(z)^salt)
              -(uint4(x+y)^salt)-(uint4(x+z)^salt)-(uint4(y+z)^salt)-salt;
    }
    return delta;
}

inline Hash direct_recover(uint entry, uint c, device const char4 *tail, device const Hash *pairs,
                           device const uint *singles, device const uint *ids) {
    uint a=entry&8191u,b=(entry>>13)&8191u;
    Hash ab=pairs[recovery_pair(a,b)],ac=pairs[recovery_pair(a,c)],bc=pairs[recovery_pair(b,c)];
    Hash zero=read_digest(single_tag,singles,pairs);
    Hash x=read_digest(single_tag|(1+ids[a]),singles,pairs);
    Hash y=read_digest(single_tag|(1+ids[b]),singles,pairs);
    Hash z=read_digest(single_tag|(1+ids[c]),singles,pairs);
    return {ab.lo+ac.lo+bc.lo+zero.lo-x.lo-y.lo-z.lo+tail_correction(tail,a,b,c,0),
            ab.hi+ac.hi+bc.hi+zero.hi-x.hi-y.hi-z.hi+tail_correction(tail,a,b,c,1)};
}
#endif

kernel void finish_recovery(constant const uint *args [[buffer(0)]],
                            #if DIRECT_RECOVERY
                            device const uint *ids0 [[buffer(2)]],
                            #endif
                            device const uint *singles0 [[buffer(3)]],
                            device const Hash *pairs0 [[buffer(4)]],
                            device const Rank *ranks1 [[buffer(5)]],
                            device const uint *ids1 [[buffer(6)]],
                            device const uint *singles1 [[buffer(7)]],
                            device const Hash *pairs1 [[buffer(8)]],
                            device atomic_uint *counts [[buffer(9)]],
                            device uint *hits [[buffer(10)]],
                            device const Pending *pending [[buffer(11)]],
                            device const char4 *tail [[buffer(15)]],
                            #if !DIRECT_RECOVERY
                            device const Hash *residual [[buffer(16)]],
                            #endif
                            device const Hash *triples [[buffer(12)]],
                            uint i [[thread_position_in_grid]]) {
    uint normal=atomic_load_explicit(counts+2,memory_order_relaxed);
    uint total=normal+atomic_load_explicit(counts+3,memory_order_relaxed);
    #if SEPARATE
    if (total>args[43] || i>=total-normal) return;
    Pending p=pending[args[43]+i];
    #else
    if (total>args[43] || i>=total) return;
    Pending p=pending[i<normal?i:i-normal+args[43]];
    #endif
    Hash key={p.lo,p.hi};
    uint second=lookup(key,1,args[14],args[15],args[42],ranks1,ids1);
    uint completed=simd_sum(uint(second!=missing));
    if (simd_is_first() && completed) atomic_fetch_add_explicit(counts,completed,memory_order_relaxed);
    if (second==missing) return;
    Hash tess=(TRIPLES && (second & (1u<<30))) ? triples[second^(1u<<30)] : read_digest(second,singles1,pairs1);
    uint nonce=p.nonce;
    Hash kepler;
    #if !SEPARATE
    if (!(p.index&recovered_bit)) {
        kepler=read_digest(p.index,singles0,pairs0);
    } else
    #endif
    {
        uint c=(nonce>>24)|(((p.index>>26)&15u)<<8)|((p.index>>31)<<12);
        nonce=args[11]+(nonce&0xffffffu);
        #if DIRECT_RECOVERY
        kepler=direct_recover(p.index,c,tail,pairs0,singles0,ids0);
        #else
        kepler=recover(p.index,c,tail,residual,args[13]);
        #endif
    }
    if (combined_admits(combined_hash(kepler,tess,key,args),args+16))
        hits[atomic_fetch_add_explicit(counts+1,1u,memory_order_relaxed)]=nonce;
}
