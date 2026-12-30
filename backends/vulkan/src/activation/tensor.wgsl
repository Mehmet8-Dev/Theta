// One workgroup per FFN vector. The packed payload and the GPU-local
// mirror are produced from the same bits, including ties and underflow.
struct Config { width: u32, mode: u32, tag: u32 }
@group(0) @binding(0) var<storage, read_write> part: array<f32>;
@group(0) @binding(1) var<storage, read_write> wire: array<u32>;
@group(0) @binding(2) var<uniform> cfg: Config;
@group(0) @binding(3) var<storage, read_write> residual: array<f32>;
@group(0) @binding(4) var<storage, read> local: array<f32>;
@group(0) @binding(5) var<storage, read> peer: array<u32>;

@compute @workgroup_size(128)
fn merge(@builtin(global_invocation_id) id: vec3<u32>) {
    if id.x < cfg.width {
        let i=id.x;
        var v=0.0;
        switch cfg.tag {
            case 7u: {
                let word=peer[1u+i/4u];
                let q=extractBits(bitcast<i32>(word), (i%4u)*8u, 8u);
                v=f32(q)*bitcast<f32>(peer[0]);
            }
            case 5u: { v=unpack2x16float(peer[i/2u])[i%2u]; }
            case 6u: { v=bitcast<f32>((peer[i/2u]>>((i%2u)*16u))<<16u); }
            default: { v=bitcast<f32>(peer[i]); }
        }
        residual[i] += (local[i] + v);
    }
}

var<workgroup> peaks: array<u32,128>;
var<workgroup> errors: array<vec4<f32>,128>;
fn bf(v:f32) -> u32 {
    let b = bitcast<u32>(v);
    return (b + 32767u + ((b >> 16u) & 1u)) >> 16u;
}
fn q8(v:f32, scale:f32) -> i32 {
    return i32(clamp(round(v / scale), -127.0, 127.0));
}
@compute @workgroup_size(128)
fn pack(@builtin(local_invocation_index) lane:u32) {
    var m = 0u;
    for(var i=lane; i<cfg.width; i+=128u) {
        m=max(m,bitcast<u32>(part[i]) & 0x7fffffffu);
    }
    peaks[lane]=m;
    for(var d=64u;d>0u;d/=2u) {
        workgroupBarrier();
        if lane<d { peaks[lane]=max(peaks[lane],peaks[lane+d]); }
    }
    workgroupBarrier();
    let bits=peaks[0];
    let peak=bitcast<f32>(bits);
    let unit=select(peak,1.0,bits<0x00800000u || bits>=0x7f800000u);
    let scale=select(unit/127.0,1.0,bits==0u);
    var sums=vec4<f32>(0.0);
    for(var i=lane;i<cfg.width;i+=128u) {
        let v=part[i];
        let hv=unpack2x16float(pack2x16float(vec2<f32>(v,0.0))).x;
        let bv=bitcast<f32>(bf(v)<<16u);
        let iv=f32(q8(v,scale))*scale;
        let e=vec4<f32>(v,v-iv,v-hv,v-bv)/unit;
        sums+=e*e;
    }
    errors[lane]=sums;
    for(var d=64u;d>0u;d/=2u) {
        workgroupBarrier();
        if lane<d { errors[lane]+=errors[lane+d]; }
    }
    workgroupBarrier();
    let err=errors[0];
    let limit=err.x*0.00002499;
    let auto_mode=cfg.mode==0u;
    var tag=2u;
    if bits>=0x7f800000u {
        tag=0u;
    } else if bits==0u || bits>=0x00800000u {
        if (bits==0u || scale>=1.1754944e-38) && bits<0x7f7fffffu &&
           (cfg.mode==7u || (auto_mode && err.y<=limit)) {
            tag=7u;
        } else if peak<=65504.0 && (cfg.mode==5u || (auto_mode && err.z<=limit)) {
            tag=5u;
        } else if bits<0x7f7f8000u && (cfg.mode==6u || (auto_mode && err.w<=limit)) {
            tag=6u;
        }
    }
    if lane==0u {
        wire[0]=tag;
        if tag==7u { wire[1]=bitcast<u32>(scale); }
    }
    // Binding 3 is the local rounded mirror during pack, the residual during merge.
    for(var j=lane*4u;j<cfg.width;j+=512u) {
        if tag==7u {
            var word=0u;
            for(var k=0u;k<4u;k++) {
                let v=q8(part[j+k],scale);
                word |= (u32(v)&255u)<<(k*8u);
                residual[j+k]=f32(v)*scale;
            }
            wire[2u+j/4u]=word;
        } else if tag==5u || tag==6u {
            for(var k=0u;k<4u;k+=2u) {
                let a=j+k;
                var word=pack2x16float(vec2<f32>(part[a],part[a+1u]));
                var decoded=unpack2x16float(word);
                if tag==6u {
                    word=bf(part[a]) | (bf(part[a+1u])<<16u);
                    decoded=vec2<f32>(bitcast<f32>(word<<16u),bitcast<f32>(word & 0xffff0000u));
                }
                wire[1u+a/2u]=word;
                residual[a]=decoded.x;
                residual[a+1u]=decoded.y;
            }
        } else {
            for(var k=0u;k<4u;k++) { residual[j+k]=part[j+k]; wire[1u+j+k]=bitcast<u32>(part[j+k]); }
        }
    }
}
