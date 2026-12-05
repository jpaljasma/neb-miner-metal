#if COMPACT_TICKETS
struct PendingTicket { Hash key; uint nonce, digest_word; };
#endif
#if GLOBAL_TICKETS
struct GlobalTicket { packed_uint4 key_lo, key_hi; uint nonce, digest_word; };
static_assert(sizeof(GlobalTicket) == 40, "global ticket stride");
#endif
inline void qr(thread uint4 &a, thread uint4 &b, thread uint4 &c, thread uint4 &d) {
    a+=b;d=rot(d^a,16);c+=d;b=rot(b^c,12);
    a+=b;d=rot(d^a,8);c+=d;b=rot(b^c,7);
}
#if SCALAR_CHACHA
inline void qr_word(thread uint &a, thread uint &b, thread uint &c, thread uint &d) {
    a+=b; d=rotate(d^a,16u); c+=d; b=rotate(b^c,12u);
    a+=b; d=rotate(d^a,8u); c+=d; b=rotate(b^c,7u);
}
#endif
inline uint triangular_index(uint b) { return b*(b+1)/2; }
inline uint triple_index(uint c) { return c*(c+1)*(c+2)/6; }

// The reference and three-row paths need the complete ChaCha block in its original order.
#define DEFER_PAIR (DEFER_DIAGONALS && RANK_LAYOUT && PAIRS_ONLY && SCALAR_CHACHA && !CHECK_RECORDS && !RECOVER_THREE)

#if ANCHOR_THREE
#if !DEFER_PAIR || !GLOBAL_TICKETS || RANK_LAYOUT != 1
#error Anchor triples require deferred global tickets with 32-bit rank tags.
#endif
constant uint anchor_rank_mask = 0xffffu;
constant uint anchor_ordinal_mask = 63u;
constant uint anchor_entry_mask = 0xffffffu;
#endif

#if RANK_LAYOUT == 2
typedef ushort RankWord;
constant uint live_tag = 1u << 15;
#else
typedef uint RankWord;
constant uint live_tag = 1u << 27;
#endif

// Count every hit even if this first pass fills the bounded result buffer.
// The host replays the same immutable range with enough space on overflow.
inline void record_hit(device atomic_uint *counts, device uint *hits, uint capacity, uint nonce) {
    uint index=atomic_fetch_add_explicit(counts+1,1u,memory_order_relaxed);
    if(index<capacity) hits[index]=nonce;
}

// args: first header chaining value [8], header tail [3], starting nonce,
// dataset size, ready pairs, triple prefix, complete pair count, target [8],
// and the four cached BLAKE3 column vectors [16] when HEADER_COLUMNS is enabled.
// ranks: zero-gradient rows use UINT_MAX; live rows use contiguous ranks.
kernel void lookup_screen(constant const uint *input_args [[buffer(0)]],
                          device const RankWord *ranks [[buffer(1)]],
                          device const uint *single [[buffer(2)]],
                          device const uint *combos [[buffer(3)]],
                          device atomic_uint *counts [[buffer(4)]],
                          device uint *hits [[buffer(5)]],
                          device uint *records [[buffer(6)]],
                          #if RANK_LAYOUT && PAIRS_ONLY
                          device const uint *live_rows [[buffer(7)]],
                          #endif
                          #if RECOVER_THREE
                          device const uint *support [[buffer(8)]],
                          #endif
                          #if GLOBAL_TICKETS
                          device GlobalTicket *tickets [[buffer(9)]],
                          constant uint &ticket_capacity [[buffer(10)]],
                          #endif
                          #if ANCHOR_THREE
                          device const uint *anchors [[buffer(11)]],
                          device const uint *masks [[buffer(13)]],
                          constant uint &pair_capacity [[buffer(14)]],
                          #endif
                          uint i [[thread_position_in_grid]],
                          uint lane [[thread_index_in_simdgroup]],
                          uint tid [[thread_index_in_threadgroup]],
                          uint group_size [[threads_per_threadgroup]]) {
    #if GROUP_ARGS
    constexpr uint words_per_group = HEADER_COLUMNS ? 40u : 24u;
    threadgroup uint args[words_per_group];
    for(uint j=tid;j<words_per_group;j+=group_size) args[j]=input_args[j];
    threadgroup_barrier(mem_flags::mem_threadgroup);
    #else
    constant const uint *args=input_args;
    #endif
    uint block[16]={};
    for(uint j=0;j<3;j++) block[j]=args[8+j];
    uint nonce=args[11]+i;
    block[3]=nonce;
    Hash cv={uint4(args[0],args[1],args[2],args[3]),uint4(args[4],args[5],args[6],args[7])};
    Hash key=compress<HEADER_COLUMNS>(cv,block,16,10,args);
    uint4 init=uint4(0x61707865,0x3320646e,0x79622d32,0x6b206574);
    #if DEFER_PAIR
    uint4 a=init, b=key.lo, c=key.hi, d=0;
    #pragma clang loop unroll(full)
    for(uint r=0;r<3;r++) {
        qr(a,b,c,d); b=b.yzwx;c=c.zwxy;d=d.wxyz;
        qr(a,b,c,d); b=b.wxyz;c=c.zwxy;d=d.yzwx;
    }
    qr(a,b,c,d);
    #elif SCALAR_CHACHA
    uint x[16]={init.x,init.y,init.z,init.w,key.lo.x,key.lo.y,key.lo.z,key.lo.w,
                key.hi.x,key.hi.y,key.hi.z,key.hi.w,0,0,0,0};
    #pragma clang loop unroll(full)
    for(uint r=0;r<4;r++){
        qr_word(x[0],x[4],x[8],x[12]); qr_word(x[1],x[5],x[9],x[13]);
        qr_word(x[2],x[6],x[10],x[14]); qr_word(x[3],x[7],x[11],x[15]);
        qr_word(x[0],x[5],x[10],x[15]); qr_word(x[1],x[6],x[11],x[12]);
        qr_word(x[2],x[7],x[8],x[13]); qr_word(x[3],x[4],x[9],x[14]);
    }
    uint4 words[4]={uint4(x[0],x[1],x[2],x[3])+init,uint4(x[4],x[5],x[6],x[7])+key.lo,
                    uint4(x[8],x[9],x[10],x[11])+key.hi,uint4(x[12],x[13],x[14],x[15])};
    #else
    uint4 a=init,b=key.lo,c=key.hi,d=0;
    #pragma clang loop unroll(full)
    for(uint r=0;r<4;r++){
        qr(a,b,c,d); b=b.yzwx;c=c.zwxy;d=d.wxyz;
        qr(a,b,c,d); b=b.wxyz;c=c.zwxy;d=d.yzwx;
    }
    uint4 words[4]={a+init,b+key.lo,c+key.hi,d};
    #endif
    uint live=0, row=0, ids[3]={};
    #if RANK_LAYOUT && PAIRS_ONLY
    // Idle rows contribute zero. The low bits sum the ranks of eligible rows.
    // Subtracting the largest tag's rank also handles repeated rows.
    uint rank_sum=0, largest=0;
    #pragma clang loop unroll(full)
    for(uint j=0;j<4;j++) {
        #if DEFER_PAIR
        // The last four diagonal quarter-rounds are independent. Consume all four
        // output words from one diagonal before doing work on the next.
        uint bi=(j+1)&3u, ci=(j+2)&3u, di=(j+3)&3u;
        uint x=a[j], y=b[bi], z=c[ci], w=d[di];
        #if SPLIT_LAST
        // The first two final outputs already determine their sample indices.
        x += y; w = rotate(w ^ x, 16u); z += w; y = rotate(y ^ z, 12u);
        x += y; w = rotate(w ^ x, 8u);
        uint p = ranks[mulhi(x + init[j], args[12])], q = ranks[mulhi(w, args[12])];
        rank_sum += p + q;
        if (rank_sum >= 3u * live_tag) break;
        largest = max(largest, max(p, q));
        z += w; y = rotate(y ^ z, 7u);
        p = ranks[mulhi(z + key.hi[ci], args[12])]; q = ranks[mulhi(y + key.lo[bi], args[12])];
        rank_sum += p + q;
        if (rank_sum >= 3u * live_tag) break;
        largest = max(largest, max(p, q));
        #else
        qr_word(x,y,z,w);
        uint4 words_j=uint4(x+init[j],y+key.lo[bi],z+key.hi[ci],w);
        #endif
        #else
        uint4 words_j=words[j];
        #endif
        #if !SPLIT_LAST
        uint4 sample=mulhi(words_j,uint4(args[12]));
        uint4 tagged=uint4(ranks[sample.x],ranks[sample.y],ranks[sample.z],ranks[sample.w]);
        rank_sum+=tagged.x+tagged.y+tagged.z+tagged.w;
        if(rank_sum>=3u*live_tag) break;
        largest=max(largest,max(max(tagged.x,tagged.y),max(tagged.z,tagged.w)));
        #endif
    }
    #if ANCHOR_THREE
    // Regular rows contribute four units and anchors contribute three. The
    // rank and ordinal sums of up to three tags fit below one unit. Only a
    // triple with one anchor has eleven units. The two regular tags are larger
    // than the anchor tag, so the largest gives the pair's higher rank.
    uint units = rank_sum / (live_tag / 4u);
    uint high = largest & anchor_rank_mask;
    uint rank_total = rank_sum & anchor_rank_mask;
    uint triple_address = 0;
    if (units == 11u) {
        uint ordinal = (rank_sum >> 16) & anchor_ordinal_mask;
        uint anchor = anchors[ordinal];
        uint low = rank_total - high - anchor;
        live = (masks[high] & masks[low] & masks[anchor]) == 0u ? 3u : 4u;
        triple_address = (ordinal << 24) | (triangular_index(high) + low);
    } else if (units >= 9u) {
        live = 4u;
    } else {
        live = (units + 3u) / 4u;
        if (live == 1u) row = live_rows[high];
        if (live == 2u) {
            ids[1] = high;
            ids[0] = rank_total - high;
        }
    }
    #else
    live=rank_sum/live_tag;
    if(live==1) row=live_rows[largest-live_tag];
    if(live==2) {
        ids[1]=largest-live_tag;
        ids[0]=(rank_sum & (live_tag-1u))-ids[1];
    }
    #endif
    #elif RANK_QUADS && PAIRS_ONLY
    ids[0]=0xffffffffu;
    #pragma clang loop unroll(full)
    for(uint j=0;j<4;j++) {
        uint4 sample=mulhi(words[j],uint4(args[12]));
        uint4 rank=uint4(ranks[sample.x],ranks[sample.y],ranks[sample.z],ranks[sample.w]);
        bool4 active=rank!=0xffffffffu;
        uint4 used=select(uint4(0),uint4(1),active);
        live+=used.x+used.y+used.z+used.w;
        if(live>2) break;
        ids[0]=min(ids[0],min(min(rank.x,rank.y),min(rank.z,rank.w)));
        uint4 valid=select(uint4(0),rank,active);
        ids[1]=max(ids[1],max(max(valid.x,valid.y),max(valid.z,valid.w)));
        sample=select(uint4(0),sample,active);
        row=max(row,max(max(sample.x,sample.y),max(sample.z,sample.w)));
    }
    #else
    for(uint j=0;j<16;j++) {
        uint id=mulhi(words[j/4][j%4],args[12]);
        uint rank=ranks[id];
        #if RANK_LAYOUT
        rank=rank ? rank-live_tag : 0xffffffffu;
        #endif
        if(rank!=0xffffffffu) {
            #if PAIRS_ONLY
            if(live==2){ live=3; break; }
            #endif
            if(live<3) ids[live]=rank;
            live++; row=id;
            if(live>3) break;
        }
    }
    #endif
    device const uint *digest=single+1;
    bool eligible=live<=1;
    if(live==1) digest=single+9*(row+1)+1;
    if(live==2) {
        uint entry=triangular_index(max(ids[0],ids[1]))+min(ids[0],ids[1]);
        eligible=entry<args[13];
        if(eligible) digest=combos+8*entry;
    }
    #if !PAIRS_ONLY
    else if(live==3) {
        uint high=max(max(ids[0],ids[1]),ids[2]);
        eligible=high<args[14];
        if(eligible) {
            uint low=min(min(ids[0],ids[1]),ids[2]);
            uint middle=ids[0]+ids[1]+ids[2]-low-high;
            digest=combos+8*(args[15]+triple_index(high)+triangular_index(middle)+low);
        }
    }
    #endif
    #if RECOVER_THREE
    if(live==3) {
        uint r[3]={}, samples_found=0;
        for(uint k=0;k<16;k++) {
            uint tag=ranks[mulhi(words[k/4][k%4],args[12])];
            if(tag) {
                if(samples_found<3) r[samples_found]=tag-live_tag;
                if(++samples_found>3) break;
            }
        }
        if(samples_found==3) {
            uint p01=triangular_index(max(r[0],r[1]))+min(r[0],r[1]);
            uint p02=triangular_index(max(r[0],r[2]))+min(r[0],r[2]);
            uint p12=triangular_index(max(r[1],r[2]))+min(r[1],r[2]);
            bool valid=max(p01,max(p02,p12))<args[13];
            for(uint w=0;valid && w<SUPPORT_WORDS;w++)
                valid=(support[SUPPORT_WORDS*r[0]+w]&support[SUPPORT_WORDS*r[1]+w]&support[SUPPORT_WORDS*r[2]+w])==0;
            if(valid) {
                for(uint j=0;j<8;j++) block[j]=combos[8*p01+j]+combos[8*p02+j]+combos[8*p12+j]+single[1+j]
                    -single[9*(live_rows[r[0]]+1)+1+j]-single[9*(live_rows[r[1]]+1)+1+j]-single[9*(live_rows[r[2]]+1)+1+j];
                for(uint j=0;j<4;j++){block[8+j]=key.lo[j];block[12+j]=key.hi[j];}
                Hash third=compress({iv_lo,iv_hi},block,64,11,args);
                bool hit=true;
                for(int j=7;j>=0;j--) {
                    uint v=j>=4 ? third.hi[j-4] : third.lo[j];
                    if(v!=args[16+j]) {hit=v<args[16+j];break;}
                }
                atomic_fetch_add_explicit(counts,1u,memory_order_relaxed);
                if(hit) record_hit(counts,hits,input_args[40],nonce);
            }
        }
    }
    #endif
    #if ANCHOR_THREE
    // Each queue is bounded by its physical region even when its counter
    // exceeds capacity. The primary queue grows from the start, the triple
    // queue from the end.
    uint triple_vote = uint(static_cast<simd_vote::vote_t>(simd_ballot(live == 3u)));
    if (triple_vote) {
        uint first = 0;
        if (lane == 0) {
            first = atomic_fetch_add_explicit(counts + 2, popcount(triple_vote), memory_order_relaxed);
        }
        first = simd_broadcast_first(first);
        uint offset = first + popcount(triple_vote & ((1u << lane) - 1u));
        if (live == 3u && offset < ticket_capacity - pair_capacity) {
            tickets[ticket_capacity - offset - 1u] = {
                packed_uint4(key.lo), packed_uint4(key.hi), nonce, triple_address
            };
        }
    }
    #endif
    #if DEFER_PAIR
    uint vote=uint(static_cast<simd_vote::vote_t>(simd_ballot(eligible)));
    uint evaluated=popcount(vote);
    #else
    uint evaluated=simd_sum(uint(eligible));
    #endif
    #if GLOBAL_TICKETS
    if(!evaluated) return;
    uint base=0;
    if(lane==0) base=atomic_fetch_add_explicit(counts,evaluated,memory_order_relaxed);
    base=simd_broadcast_first(base);
    uint index=base+popcount(vote & ((1u<<lane)-1u));
    #if ANCHOR_THREE
    uint capacity = pair_capacity;
    #else
    uint capacity = ticket_capacity;
    #endif
    if(eligible && index<capacity) {
        uint address=live<2 ? uint(digest-single) : (uint(digest-combos)|0x80000000u);
        tickets[index]={packed_uint4(key.lo),packed_uint4(key.hi),nonce,address};
    }
    #else
    #if COMPACT_TICKETS && !CHECK_RECORDS
    // The host dispatches 32-lane SIMD groups. Pack eligible tickets
    // together so the final hash runs on occupied lanes.
    threadgroup PendingTicket pending[SCREEN_GROUP_THREADS];
    threadgroup uint group_counts[(SCREEN_GROUP_THREADS+31)/32];
    uint group=tid/32;
    #if DEFER_PAIR
    uint rank_in_group=popcount(vote & ((1u<<lane)-1u));
    #else
    uint rank_in_group=simd_prefix_exclusive_sum(uint(eligible));
    #endif
    if(lane==0) group_counts[group]=evaluated;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    uint before=0,total=0;
    for(uint g=0;g<(group_size+31)/32;g++) {
        uint n=group_counts[g];
        if(g<group) before+=n;
        total+=n;
    }
    if(tid==0 && total) atomic_fetch_add_explicit(counts,total,memory_order_relaxed);
    if(eligible) {
        uint address=live<2 ? uint(digest-single) : (uint(digest-combos)|0x80000000u);
        pending[before+rank_in_group]={key,nonce,address};
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if(tid>=total) return;
    PendingTicket item=pending[tid];
    key=item.key;
    nonce=item.nonce;
    digest=(item.digest_word>>31 ? combos : single)+(item.digest_word&0x7fffffffu);
    #else
    if(lane==0 && evaluated) atomic_fetch_add_explicit(counts,evaluated,memory_order_relaxed);
    #if CHECK_RECORDS
    records[9*i]=uint(eligible);
    if(!eligible) for(uint j=0;j<8;j++) records[9*i+1+j]=0;
    #endif
    if(!eligible) return;
    #endif
    for(uint j=0;j<8;j++) block[j]=digest[j];
    for(uint j=0;j<4;j++) {block[8+j]=key.lo[j];block[12+j]=key.hi[j];}
    #if HIGH_WORD && !CHECK_RECORDS
    // Only the high word is live on the common path. A tie requires the remaining 224 bits.
    uint high_word=compress({iv_lo,iv_hi},block,64,11,args).hi.w;
    if(high_word!=args[23]) {
        if(high_word<args[23]) record_hit(counts,hits,input_args[40],nonce);
        return;
    }
    #endif
    Hash ticket=compress({iv_lo,iv_hi},block,64,11,args);
    bool hit=true;
    for(int j=7;j>=0;j--) {
        uint v=j>=4 ? ticket.hi[j-4] : ticket.lo[j];
        #if CHECK_RECORDS
        records[9*i+1+j]=v;
        #endif
        if(v!=args[16+j]) {hit=v<args[16+j];
        #if !CHECK_RECORDS
        break;
        #else
        // The target verdict must use the first differing high word.
        for(int k=j-1;k>=0;k--) records[9*i+1+k]=k>=4 ? ticket.hi[k-4] : ticket.lo[k];
        break;
        #endif
        }
    }
    if(hit) record_hit(counts,hits,input_args[40],nonce);
    #endif
}

#if GLOBAL_TICKETS
kernel void finish_tickets(constant const uint *args [[buffer(0)]],
                           device const uint *single [[buffer(2)]],
                           device const uint *combos [[buffer(3)]],
                           device atomic_uint *counts [[buffer(4)]],
                           device uint *hits [[buffer(5)]],
                           device const GlobalTicket *tickets [[buffer(9)]],
                           #if ANCHOR_THREE
                           device const uint *live_rows [[buffer(7)]],
                           constant uint &ticket_capacity [[buffer(10)]],
                           device const uint *anchors [[buffer(11)]],
                           device const char *tail [[buffer(12)]],
                           constant uint &pair_capacity [[buffer(14)]],
                           #endif
                           uint i [[thread_position_in_grid]]) {
    #if ANCHOR_THREE
    if (i >= ticket_capacity) return;
    bool triple = i >= pair_capacity;
    if (triple) {
        if (ticket_capacity - i > atomic_load_explicit(counts + 2, memory_order_relaxed)) return;
    } else if (i >= atomic_load_explicit(counts, memory_order_relaxed)) {
        return;
    }
    #else
    if(i>=atomic_load_explicit(counts,memory_order_relaxed)) return;
    #endif
    GlobalTicket item=tickets[i];
    uint block[16];
    #if ANCHOR_THREE
    if (triple) {
        uint entry = item.digest_word & anchor_entry_mask;
        uint b = uint((sqrt(float(8u * entry + 1u)) - 1.0f) * 0.5f);
        while (triangular_index(b) > entry) --b;
        while (triangular_index(b + 1u) <= entry) ++b;
        uint a = entry - triangular_index(b);
        uint c = anchors[(item.digest_word >> 24) & anchor_ordinal_mask];
        uint ac = triangular_index(max(a, c)) + min(a, c);
        uint bc = triangular_index(max(b, c)) + min(b, c);
        uint sa = 9u * (live_rows[a] + 1u) + 1u;
        uint sb = 9u * (live_rows[b] + 1u) + 1u;
        uint sc = 9u * (live_rows[c] + 1u) + 1u;
        for (uint j = 0; j < 8; ++j) {
            // Layers 1-4 have zero anchor gradients. In layer 5 no output
            // is active in all three rows, so each weight has at most two
            // contributions. The pair/single inclusion-exclusion is exact.
            uint v = combos[8u * entry + j] + combos[8u * ac + j] + combos[8u * bc + j]
                + single[1u + j] - single[sa + j] - single[sb + j] - single[sc + j];
            for (uint f = j; f < 64; f += 8) {
                // Layer 6 products are signed four-bit factors multiplied
                // together. The three products fit within the gradient clip.
                // Correct the inclusion-exclusion to fold all three at once.
                int ga = tail[64u * a + f];
                int gb = tail[64u * b + f];
                int gc = tail[64u * c + f];
                uint salt = 7919u * 6u + f;
                v += (uint(ga + gb + gc) ^ salt) - (uint(ga + gb) ^ salt);
                v += (uint(ga) ^ salt) + (uint(gb) ^ salt) + (uint(gc) ^ salt)
                    - (uint(ga + gc) ^ salt) - (uint(gb + gc) ^ salt) - salt;
            }
            block[j] = v;
        }
    } else
    #endif
    {
        device const uint *digest=(item.digest_word>>31 ? combos : single)+(item.digest_word&0x7fffffffu);
        for(uint j=0;j<8;j++) block[j]=digest[j];
    }
    for(uint j=0;j<4;j++) {block[8+j]=item.key_lo[j];block[12+j]=item.key_hi[j];}
    Hash ticket=compress({iv_lo,iv_hi},block,64,11,args);
    for(int j=7;j>=0;j--) {
        uint v=j>=4 ? ticket.hi[j-4] : ticket.lo[j];
        if(v>args[16+j]) return;
        if(v<args[16+j]) break;
    }
    record_hit(counts,hits,args[40],item.nonce);
}
#endif
