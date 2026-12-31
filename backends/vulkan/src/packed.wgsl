@group(0) @binding(0) var<storage,read> x: array<f32>;
@group(0) @binding(1) var<storage,read> w: array<u32>;
@group(0) @binding(2) var<storage,read_write> y: array<f32>;
@group(0) @binding(3) var<uniform> shape: vec4<u32>;

fn byte_at(p:u32)->u32 {return (w[p/4u] >> (8u*(p%4u))) & 255u;}
fn signed_at(p:u32)->f32 {return f32(i32(byte_at(p)^128u)-128);}
fn scale16(p:u32)->f32 {return unpack2x16float(w[p/4u])[(p%4u)/2u];}
fn weight(i:u32)->f32 {
    if shape.w==0u {return bitcast<f32>(w[i]);}
    let j=i%256u;

    if shape.w==6u {
        let b=(i/32u)*22u;
        let p=i%32u;
        let q=((byte_at(b+6u+p%16u)>>(4u*(p/16u)))&15u)|(((byte_at(b+2u+p/8u)>>(p%8u))&1u)<<4u);
        return scale16(b)*f32(i32(q)-16);
    }

    return scale16((i/32u)*34u)*signed_at((i/32u)*34u+2u+j%32u);
}

// Four consecutive contributions of a lane belong to one K block.
// Load the scale words once, preserving the original 64-lane summation order.
fn kblock(block:u32,lane:u32)->vec4<f32> {
    let col=lane&31u;
    let half_id=lane>>5u;
    if shape.w==14u {
        let b=block*208u;
        let l0=byte_at(b+lane);
        let l1=byte_at(b+64u+lane);
        let h0=byte_at(b+128u+col)>>(2u*half_id);
        let h1=byte_at(b+160u+col)>>(2u*half_id);
        let q=(vec4<u32>(l0,l0>>4u,l1,l1>>4u)&vec4<u32>(15u)) |
            ((vec4<u32>(h0,h0>>4u,h1,h1>>4u)&vec4<u32>(3u))<<vec4<u32>(4u));
        let t=b+192u+(lane>>4u);
        let factors=vec4<f32>(signed_at(t),signed_at(t+4u),signed_at(t+8u),signed_at(t+12u));
        return (block_scale(block)*factors)*vec4<f32>(vec4<i32>(q)-vec4<i32>(32));
    }
    let b=block*36u;
    let dm=unpack2x16float(w[b]);
    let shift=8u*half_id;
    let scales=w[b+1u]>>shift;
    let mins=w[b+2u]>>shift;
    let extra=w[b+3u]>>shift;
    let a=vec4<u32>(scales&63u,(scales>>16u)&63u,
        (extra&15u)|((scales>>2u)&48u),((extra>>16u)&15u)|((scales>>18u)&48u));
    let z=vec4<u32>(mins&63u,(mins>>16u)&63u,
        ((extra>>4u)&15u)|((mins>>2u)&48u),((extra>>20u)&15u)|((mins>>18u)&48u));
    let t=b+4u+(col>>2u);
    let q=(vec4<u32>(w[t],w[t+8u],w[t+16u],w[t+24u])>>
        vec4<u32>((col&3u)*8u+half_id*4u))&vec4<u32>(15u);
    return (dm.x*vec4<f32>(a))*vec4<f32>(q)-dm.y*vec4<f32>(z);
}

fn accumulate(v:f32,inputs:vec4<f32>,weights:vec4<f32>)->f32 {
    let p=inputs*weights;
    return (((v+p.x)+p.y)+p.z)+p.w;
}
var<workgroup> sums: array<vec2<f32>,64>;
fn publish_sum(batch:u32,row:u32,lane:u32,total:vec2<f32>) {
    sums[lane]=total;
    for(var d=32u;d>0u;d/=2u) {
        workgroupBarrier();
        if lane<d {sums[lane]+=sums[lane+d];}
    }
    if lane==0u {store_pair(batch,row,sums[0]);}
}

@compute @workgroup_size(64)
fn packed_rows(@builtin(workgroup_id) group:vec3<u32>, @builtin(local_invocation_index) lane:u32) {
    let row=group.x;
    let k=shape.z;
    let input_start=group.y*k;
    var total=vec2<f32>(0.);
    if shape.w==12u || shape.w==14u {
        let blocks=k/256u;
        for(var j=0u;j<blocks;j++) {
            let i=input_start+j*256u+lane;
            let inputs=vec4<f32>(activation_at(i),activation_at(i+64u),activation_at(i+128u),activation_at(i+192u));
            total.x=accumulate(total.x,inputs,kblock(row*blocks+j,lane));
            if (shape.y&1u)!=0u {
                total.y=accumulate(total.y,inputs,kblock((row+shape.x)*blocks+j,lane));
            }
        }
    } else {
    for(var i=lane;i<k;i+=64u) {
        total.x+=activation_at(input_start+i)*weight(row*k+i);
        if (shape.y&1u)!=0u {total.y+=activation_at(input_start+i)*weight((row+shape.x)*k+i);}
    }
    }
    publish_sum(group.y,row,lane,total);
}

// The two rows share the same weights and retain independent accumulation
// trees. Pair adjacent output rows in the batch, never adjacent KV positions.
var<workgroup> paired: array<vec4<f32>,64>;
fn row_inputs(i:u32)->vec4<f32> {
    return vec4<f32>(activation_at(i),activation_at(i+64u),activation_at(i+128u),activation_at(i+192u));
}
fn store_pair(batch:u32,row:u32,v:vec2<f32>) {
    let gated=(shape.y&1u)!=0u;
    publish(batch*shape.x+row+(shape.y>>1u),select(v.x,v.x/(1.+exp(-v.x))*v.y,gated));
}
@compute @workgroup_size(64)
fn packed_pairs(@builtin(workgroup_id) group:vec3<u32>, @builtin(local_invocation_index) lane:u32) {
    let row=group.x;
    let batch=2u*group.y;
    let k=shape.z;
    let blocks=k/256u;
    var t=vec4<f32>(0.);
    for(var j=0u;j<blocks;j++) {
        let i=batch*k+j*256u+lane;
        let a=row_inputs(i);
        let b=row_inputs(i+k);
        let left=kblock(row*blocks+j,lane);
        t.x=accumulate(t.x,a,left);
        t.z=accumulate(t.z,b,left);
        if (shape.y&1u)!=0u {
            let right=kblock((row+shape.x)*blocks+j,lane);
            t.y=accumulate(t.y,a,right);
            t.w=accumulate(t.w,b,right);
        }
    }
    paired[lane]=t;
    for(var d=32u;d>0u;d/=2u) {
        workgroupBarrier();
        if lane<d { paired[lane]+=paired[lane+d]; }
    }
    if lane==0u {
        store_pair(batch,row,paired[0].xy);
        store_pair(batch+1u,row,paired[0].zw);
    }
}

// Four neighboring columns share a Q4_K scale and minimum.
// One lane unpacks one 32-bit word across four input channels.
fn q4_word(block:u32, lane:u32)->vec4<f32> {
    let base=36u*block;
    let scale_id=lane>>3u;
    let shift=8u*(scale_id&3u);
    let s=w[base+1u]>>shift;
    let m=w[base+2u]>>shift;
    let ext=w[base+3u]>>shift;
    let a=select(s&63u,(ext&15u)|((s>>2u)&48u),scale_id>=4u);
    let z=select(m&63u,((ext>>4u)&15u)|((m>>2u)&48u),scale_id>=4u);
    let dm=unpack2x16float(w[base]);
    let word=w[base+4u+(scale_id>>1u)*8u+(lane&7u)]>>((scale_id&1u)*4u);
    let q=(vec4<u32>(word)>>vec4<u32>(0u,8u,16u,24u))&vec4<u32>(15u);
    return (dm.x*f32(a))*vec4<f32>(q)-vec4<f32>(dm.y*f32(z));
}

@compute @workgroup_size(64)
fn packed_q4(@builtin(workgroup_id) group:vec3<u32>, @builtin(local_invocation_index) lane:u32) {
    let row=group.x;
    let blocks=shape.z/256u;
    var total=vec2<f32>(0.);
    for(var j=0u;j<blocks;j++) {
        let i=j*256u+lane*4u;
        let a=vec4<f32>(activation_at(i),activation_at(i+1u),activation_at(i+2u),activation_at(i+3u));
        total.x+=dot(a,q4_word(row*blocks+j,lane));
        if (shape.y&1u)!=0u {
            total.y+=dot(a,q4_word((row+shape.x)*blocks+j,lane));
        }
    }
    sums[lane]=total;
    for(var d=32u;d>0u;d/=2u) {
        workgroupBarrier();
        if lane<d { sums[lane]+=sums[lane+d]; }
    }
    if lane==0u { store_pair(0u,row,sums[0]); }
}

// The final word can contain two padding bytes for an odd number of blocks.
fn block_scale(block:u32)->f32 {
    let blocks=(arrayLength(&w)*4u)/210u;
    return scale16(blocks*208u+block*2u);
}

fn q6_word(block:u32,lane:u32)->vec4<f32> {
    let base=52u*block;
    let part=lane>>3u;
    let col=lane&7u;
    let lo=w[base+(part>>2u)*16u+(part&1u)*8u+col]>>((part&2u)*2u);
    let hi=w[base+32u+(part>>2u)*8u+col]>>((part&3u)*2u);
    let bits=(lo&0x0f0f0f0fu)|((hi&0x03030303u)<<4u);
    let q=vec4<i32>((vec4<u32>(bits)>>vec4<u32>(0u,8u,16u,24u))&vec4<u32>(63u));
    let scale=block_scale(block)*signed_at(base*4u+192u+(lane>>2u));
    return scale*vec4<f32>(q-vec4<i32>(32));
}

@compute @workgroup_size(64)
fn packed_q6(@builtin(workgroup_id) group:vec3<u32>, @builtin(local_invocation_index) lane:u32) {
    let row=group.x;
    let blocks=shape.z/256u;
    var total=vec2<f32>(0.);
    for(var j=0u;j<blocks;j++) {
        let i=j*256u+lane*4u;
        let a=vec4<f32>(activation_at(i),activation_at(i+1u),activation_at(i+2u),activation_at(i+3u));
        total.x+=dot(a,q6_word(row*blocks+j,lane));
        if (shape.y&1u)!=0u {
            total.y+=dot(a,q6_word((row+shape.x)*blocks+j,lane));
        }
    }
    sums[lane]=total;
    for(var d=32u;d>0u;d/=2u) {
        workgroupBarrier();
        if lane<d { sums[lane]+=sums[lane+d]; }
    }
    if lane==0u { store_pair(0u,row,sums[0]); }
}
