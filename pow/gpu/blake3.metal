#include <metal_stdlib>
using namespace metal;

// BLAKE3 compression in four parallel columns. Message
// words and all digest/target words are little endian on Apple silicon.
constant uint4 iv_lo = uint4(0x6a09e667,0xbb67ae85,0x3c6ef372,0xa54ff53a);
constant uint4 iv_hi = uint4(0x510e527f,0x9b05688c,0x1f83d9ab,0x5be0cd19);
constant uchar schedule[7][16] = {{0,1,2,3,4,5,6,7,8,9,10,11,12,13,14,15},
{2,6,3,10,7,0,4,13,1,11,12,5,9,14,15,8},
{3,4,10,12,13,2,7,14,6,5,9,0,11,15,8,1},
{10,7,12,9,14,3,13,15,4,0,11,2,5,8,1,6},
{12,13,9,11,15,10,14,8,7,2,5,3,0,1,6,4},
{9,14,11,5,8,12,15,1,13,3,0,10,2,6,4,7},
{11,15,5,0,1,9,8,6,14,10,2,12,3,4,7,13}};
struct Hash { uint4 lo, hi; };
#if DEDICATED
inline uint4 rot(uint4 x, uint k) { return rotate(x,uint4(k)); }
#else
inline uint4 rot(uint4 x, uint k) { return (x<<k) | (x>>(32-k)); }
#endif
inline void mix(thread uint4 &a, thread uint4 &b, thread uint4 &c, thread uint4 &d, uint4 x, uint4 y) {
    a+=b+x; d=rot(d^a,16); c+=d; b=rot(b^c,20);
    a+=b+y; d=rot(d^a,24); c+=d; b=rot(b^c,25);
}
template<bool cached_header = false, typename Params>
inline Hash compress(Hash cv, thread const uint *m, uint len, uint flags, Params args) {
    uint4 a=cv.lo,b=cv.hi,c=iv_lo,d=uint4(0,0,len,flags);
    #pragma clang loop unroll(full)
    for(uint r=0;r<7;r++) {
        constant const uchar *s=schedule[r];
        if(cached_header && r==0) {
            a=uint4(args[24],args[25],args[26],args[27]);
            b=uint4(args[28],args[29],args[30],args[31]);
            c=uint4(args[32],args[33],args[34],args[35]);
            d=uint4(args[36],args[37],args[38],args[39]);
            a.y+=b.y+m[3]; d.y=rotate(d.y^a.y,24u); c.y+=d.y; b.y=rotate(b.y^c.y,25u);
        } else {
            mix(a,b,c,d,uint4(m[s[0]],m[s[2]],m[s[4]],m[s[6]]),uint4(m[s[1]],m[s[3]],m[s[5]],m[s[7]]));
        }
        b=b.yzwx;c=c.zwxy;d=d.wxyz;
        mix(a,b,c,d,uint4(m[s[8]],m[s[10]],m[s[12]],m[s[14]]),uint4(m[s[9]],m[s[11]],m[s[13]],m[s[15]]));
        b=b.wxyz;c=c.zwxy;d=d.yzwx;
    }
    return {a^c,b^d};
}

template<bool cached_header = false>
inline Hash nonce_key(constant const uint *args, uint nonce) {
    uint tail[16] = {args[8], args[9], args[10], nonce};
    Hash cv = {uint4(args[0], args[1], args[2], args[3]), uint4(args[4], args[5], args[6], args[7])};
    return compress<cached_header>(cv, tail, 16, (2u | 8u), args);
}
