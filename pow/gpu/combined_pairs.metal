// Only nonces with both exact digests enter the 96-byte ticket hash.
// Ranks use bit 15 (dedicated) or bit 27 as the live-sample tag.
constant uint single_tag = 1u << 31;
constant uint missing = 0xffffffffu;

#if DEDICATED
typedef ushort Rank;
#else
typedef uint Rank;
#endif
template<bool light = false>
inline uint lookup(Hash key, uint slot, uint n, uint ready, uint triple_count,
                   device const Rank *ranks, device const uint *ids) {
    uint4 samples[4];
    slot_samples(key, slot, n, samples);
    constexpr uint tag = 1u<<(DEDICATED ? 15 : 27);
    uint sum=0, high=0;
    #if DEDICATED && TRIPLES
    // A live rank carries bit 15. Signed min ignores idle zero draws.
    short minima[4];
    #else
    uint low=0xffffffffu;
    #endif
    #if DEDICATED
    if (slot==0) {
        // Rank tags fit in 16 bits. Widen before summing to preserve repeats.
        // The sets of early checks differ, but the final bound applies to all draws.
        #if OPTIMIZED_KEPLER
        // Keep the maximum off the running sum's rejection chain. Reduce
        // independent pair maxima as a tree only for surviving nonces.
        ushort peaks[8];
        #else
        ushort peak=0;
        #endif
        #pragma clang loop unroll(full)
        for (uint k=0;k<8;k++) {
            uint4 group=samples[k/2];
            uint2 p=(k&1)?group.zw:group.xy;
            ushort x=ranks[p.x], y=ranks[p.y];
            sum+=uint(x)+uint(y);
            // Light Kepler models also test after draw six.
            bool check=TRIPLES ? (k==1 || (light && k==2) || k>=3) : (k==2 || k==4 || k==6);
            if (check && sum>=3u*tag) return missing;
            #if OPTIMIZED_KEPLER
            peaks[k]=max(x,y);
            #else
            peak=max(peak,max(x,y));
            #endif
        }
        #if OPTIMIZED_KEPLER
        ushort left=max(max(peaks[0],peaks[1]),max(peaks[2],peaks[3]));
        ushort right=max(max(peaks[4],peaks[5]),max(peaks[6],peaks[7]));
        high=max(left,right);
        #else
        high=peak;
        #endif
    } else
    #endif
    {
        #pragma clang loop unroll(full)
        for (uint j=0;j<4;j++) {
            uint4 p=samples[j];
            #if DEDICATED && TRIPLES
            ushort4 codes=ushort4(ranks[p.x],ranks[p.y],ranks[p.z],ranks[p.w]);
            uint4 t=uint4(codes);
            #else
            uint4 t=uint4(ranks[p.x],ranks[p.y],ranks[p.z],ranks[p.w]);
            #endif
            sum += t.x+t.y+t.z+t.w;
            #if EARLY
            // Sparse TESS rows rarely reject early. Let their rank loads overlap.
            if ((slot==0 || !DEDICATED) && sum>=3u*tag) return missing;
            #endif
            if (TRIPLES && slot==1) {
                #if DEDICATED && TRIPLES
                short4 signed_codes=as_type<short4>(codes);
                minima[j]=min(min(signed_codes.x,signed_codes.y),min(signed_codes.z,signed_codes.w));
                #else
                uint4 v=t-1u; // idle zero wraps to UINT_MAX
                low=min(low,min(min(v.x,v.y),min(v.z,v.w)));
                #endif
            }
            high=max(high,max(max(t.x,t.y),max(t.z,t.w)));
        }
    }
    if (sum>=(slot==1 && TRIPLES ? 4u : 3u)*tag) return missing;
    if (!sum) return single_tag;
    uint b_rank=high-tag;
    if (sum<2*tag) return single_tag | (1+ids[b_rank]);
    if (TRIPLES && slot==1 && sum>=3*tag) {
        if (b_rank>=1024) return missing;
        #if DEDICATED && TRIPLES
        short live_min=min(min(minima[0],minima[1]),min(minima[2],minima[3]));
        uint l=uint(as_type<ushort>(live_min))-tag;
        #else
        uint l=low+1u-tag;
        #endif
        uint m=sum-3*tag-b_rank-l;
        uint address=b_rank*(b_rank+1)*(b_rank+2)/6+m*(m+1)/2+l;
        return address<triple_count ? (1u<<30)|address : missing;
    }
    uint index=b_rank*(b_rank+1)/2+(sum-2*tag-b_rank);
    return index<ready ? index : missing;
}

inline Hash read_digest(uint index, device const uint *singles, device const Hash *pairs) {
    if (!(index & single_tag)) return pairs[index];
    device const uint *p=singles+9*(index^single_tag)+1;
    return {uint4(p[0],p[1],p[2],p[3]),uint4(p[4],p[5],p[6],p[7])};
}

struct Pending { packed_uint4 lo,hi; uint nonce,index; };
static_assert(sizeof(Pending)==40,"pending stride");

#if INDIRECT && SPLIT
// The second pass dispatches only the compacted groups. Round an empty
// dispatch up to one guarded group for drivers that require nonzero sizes.
kernel void survivor_groups(device atomic_uint *counts [[buffer(0)]],
                            device uint *groups [[buffer(1)]]) {
    uint n=atomic_load_explicit(counts+2,memory_order_relaxed);
    groups[0]=max(1u,(n+127u)/128u);
    groups[1]=1; groups[2]=1;
}
#endif

#if DEDICATED
template<bool light>
kernel void screen_rows(constant const uint *args [[buffer(0)]],
                           device const Rank *ranks0 [[buffer(1)]],
                           device const uint *ids0 [[buffer(2)]],
                           device atomic_uint *counts [[buffer(9)]],
                           device Pending *pending [[buffer(11)]],
                           uint i [[thread_position_in_grid]]) {
    uint nonce=args[11]+i;
    Hash key=nonce_key<true>(args,nonce);
    uint first=lookup<light>(key,0,args[12],args[13],0,ranks0,ids0);
    // Sparse Kepler survivors reserve directly. Count past capacity so the
    // host can replay the entire range without publishing a partial result.
    if (first!=missing && i<args[41]) {
        uint at=atomic_fetch_add_explicit(counts+2,1u,memory_order_relaxed);
        if (at<args[43]) pending[at]={packed_uint4(key.lo),packed_uint4(key.hi),nonce,first};
    }
}

template [[host_name("screen_kepler")]]
kernel void screen_rows<false>(constant const uint *, device const Rank *, device const uint *,
    device atomic_uint *, device Pending *, uint);
#if OPTIMIZED_KEPLER
template [[host_name("screen_kepler_light")]]
kernel void screen_rows<true>(constant const uint *, device const Rank *, device const uint *,
    device atomic_uint *, device Pending *, uint);
#endif
#endif

kernel void combined_pairs(constant const uint *args [[buffer(0)]],
                           device const Rank *ranks0 [[buffer(1)]],
                           device const uint *ids0 [[buffer(2)]],
                           device const uint *singles0 [[buffer(3)]],
                           device const Hash *pairs0 [[buffer(4)]],
                           device const Rank *ranks1 [[buffer(5)]],
                           device const uint *ids1 [[buffer(6)]],
                           device const uint *singles1 [[buffer(7)]],
                           device const Hash *pairs1 [[buffer(8)]],
                           device atomic_uint *counts [[buffer(9)]],
                           device uint *hits [[buffer(10)]],
                           device Pending *pending [[buffer(11)]],
                           device const Hash *triples [[buffer(12)]],
                           uint i [[thread_position_in_grid]],
                           uint lane [[thread_index_in_simdgroup]]) {
    uint nonce;
    Hash key;
    uint first;
    #if DEDICATED
    uint survivors=atomic_load_explicit(counts+2,memory_order_relaxed);
    if (survivors>args[43] || i>=survivors) return;
    Pending p=pending[i];
    nonce=p.nonce; key={p.lo,p.hi}; first=p.index;
#else
    #if SPLIT
    if (args[40]) {
        if (i>=atomic_load_explicit(counts+2,memory_order_relaxed)) return;
        Pending p=pending[i];
        nonce=p.nonce; key={p.lo,p.hi}; first=p.index;
    } else
    #endif
    {
        nonce=args[11]+i;
        key=nonce_key<true>(args,nonce);
        first=lookup(key,0,args[12],args[13],0,ranks0,ids0);
        #if SPLIT
        uint keep=uint(first!=missing && i<args[41]);
        uint total=simd_sum(keep), pos=simd_prefix_exclusive_sum(keep);
        uint base=0;
        if (lane==0 && total) base=atomic_fetch_add_explicit(counts+2,total,memory_order_relaxed);
        base=simd_broadcast_first(base);
        if (keep) pending[base+pos]={packed_uint4(key.lo),packed_uint4(key.hi),nonce,first};
        return;
        #else
        if (first==missing || i>=args[41]) return;
        #endif
    }
    #endif
    uint second=lookup(key,1,args[14],args[15],args[42],ranks1,ids1);
    #if INDIRECT
    // Some lanes have returned already. Elect the first remaining lane.
    uint completed=simd_sum(uint(second!=missing));
    if (simd_is_first() && completed) atomic_fetch_add_explicit(counts,completed,memory_order_relaxed);
    if (second==missing) return;
    #else
    if (second==missing) return;
    atomic_fetch_add_explicit(counts,1u,memory_order_relaxed);
    #endif
    #if OPTIMIZED_KEPLER
    // Singles have nine-word strides: packed loads require only word alignment.
    device const packed_uint4 *kepler = (first & single_tag)
        ? reinterpret_cast<device const packed_uint4 *>(singles0 + 9*(first^single_tag)+1)
        : reinterpret_cast<device const packed_uint4 *>(pairs0 + first);
    device const packed_uint4 *tess = (second & single_tag)
        ? reinterpret_cast<device const packed_uint4 *>(singles1 + 9*(second^single_tag)+1)
        : reinterpret_cast<device const packed_uint4 *>((second & (1u<<30))
            ? triples + (second^(1u<<30)) : pairs1 + second);
    uint4 k0=kepler[0], t0=tess[0];
    uint4 k1=kepler[1], t1=tess[1];
    Hash ticket=combined_hash({k0,k1},{t0,t1},key,args);
    #else
    Hash tess=(TRIPLES && (second & (1u<<30))) ?
        triples[second^(1u<<30)] : read_digest(second,singles1,pairs1);
    Hash ticket=combined_hash(read_digest(first,singles0,pairs0),tess,key,args);
    #endif
    if (!combined_admits(ticket,args+16)) return;
    uint at=atomic_fetch_add_explicit(counts+1,1u,memory_order_relaxed);
    hits[at]=nonce;
}
