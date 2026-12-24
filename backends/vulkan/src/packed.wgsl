@group(0) @binding(0) var<storage,read> x: array<f32>;
@group(0) @binding(1) var<storage,read> w: array<u32>;
@group(0) @binding(2) var<storage,read_write> y: array<f32>;
@group(0) @binding(3) var<uniform> shape: vec4<u32>;

fn byte_at(p:u32)->u32 {return (w[p/4u] >> (8u*(p%4u))) & 255u;}
fn signed_at(p:u32)->f32 {return f32(i32(byte_at(p)^128u)-128);}
fn scale16(p:u32)->f32 {return unpack2x16float(w[p/4u])[(p%4u)/2u];}
fn weight(i:u32)->f32 {
    let j=i%256u;
    let g=j/32u;
    if shape.w==6u {
        let b=(i/32u)*22u;
        let p=i%32u;
        let q=((byte_at(b+6u+p%16u)>>(4u*(p/16u)))&15u)|(((byte_at(b+2u+p/8u)>>(p%8u))&1u)<<4u);
        return scale16(b)*f32(i32(q)-16);
    }
    if shape.w==8u {
        let b=(i/32u)*34u;
        return scale16(b)*signed_at(b+2u+j%32u);
    }
    if shape.w==14u {
        let b=(i/256u)*210u;
        let lo=byte_at(b+(j/128u)*64u+j%64u)>>(4u*((j/64u)%2u));
        let hi=byte_at(b+128u+(j/128u)*32u+j%32u)>>(2u*(g%4u));
        return scale16(b+208u)*signed_at(b+192u+j/16u)*f32(i32((lo&15u)|((hi&3u)<<4u))-32);
    }
    let b=(i/256u)*144u;
    let s=b+4u;
    var a=byte_at(s+g)&63u;
    var z=byte_at(s+4u+g)&63u;
    if g>=4u {
        a=(byte_at(s+4u+g)&15u)|((byte_at(s+g-4u)>>6u)<<4u);
        z=(byte_at(s+4u+g)>>4u)|((byte_at(s+g)>>6u)<<4u);
    }
    let q=(byte_at(b+16u+(g/2u)*32u+j%32u)>>(4u*(g%2u)))&15u;
    return scale16(b)*f32(a)*f32(q)-scale16(b+2u)*f32(z);
}
var<workgroup> sums: array<vec2<f32>,64>;
@compute @workgroup_size(64)
fn packed_rows(@builtin(workgroup_id) group:vec3<u32>, @builtin(local_invocation_index) lane:u32) {
    let row=group.x;
    let k=shape.z;
    var total=vec2<f32>(0.);
    for(var i=lane;i<k;i+=64u) {
        total.x+=x[i]*weight(row*k+i);
        if shape.y!=0u {total.y+=x[i]*weight((row+shape.x)*k+i);}
    }
    sums[lane]=total;
    for(var d=32u;d>0u;d/=2u) {
        workgroupBarrier();
        if lane<d {sums[lane]+=sums[lane+d];}
    }
    if lane==0u {
        let v=sums[0];
        y[row]=select(v.x,v.x/(1.+exp(-v.x))*v.y,shape.y!=0u);
    }
}
