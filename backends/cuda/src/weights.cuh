#pragma once

__device__ float scale16(const unsigned char *p) {
    unsigned short h = p[0] | (p[1]<<8);
    float v;
    asm("cvt.f32.f16 %0,%1;" : "=f"(v) : "h"(h));
    return v;
}
__device__ float weight(const unsigned char *w, unsigned i, unsigned kind) {
    unsigned j=i%256, g=j/32;
    if (kind==6) {
        auto b=w+(i/32)*22;
        unsigned p=i%32;
        unsigned q=((b[6+p%16]>>(4*(p/16)))&15)|(((b[2+p/8]>>(p%8))&1)<<4);
        return scale16(b)*(int(q)-16);
    }
    if (kind==8) {
        auto b=w+(i/32)*34;
        return scale16(b)*float((signed char)b[2+j%32]);
    }
    if (kind==14) {
        auto b=w+(i/256)*210;
        unsigned lo=b[(j/128)*64+j%64]>>(4*((j/64)%2));
        unsigned hi=b[128+(j/128)*32+j%32]>>(2*(g%4));
        return scale16(b+208)*float((signed char)b[192+j/16])*(int((lo&15)|((hi&3)<<4))-32);
    }
    auto b=w+(i/256)*144;
    auto s=b+4;
    unsigned a=g<4?s[g]&63:(s[4+g]&15)|((s[g-4]>>6)<<4);
    unsigned z=g<4?s[g+4]&63:(s[4+g]>>4)|((s[g]>>6)<<4);
    unsigned q=(b[16+(g/2)*32+j%32]>>(4*(g%2)))&15;
    return scale16(b)*a*q-scale16(b+2)*z;
}
