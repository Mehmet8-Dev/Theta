// One sequence and layer own the cache. The dispatch boundary after rotary
// makes this position's K and V visible to all query heads.
struct Params {
    heads:u32, kv:u32, dim:u32, pos:u32,
    base:f32, capacity:u32, pad0:u32, pad1:u32,
}
@group(0) @binding(0) var<storage,read_write> query: array<f32>;
@group(0) @binding(1) var<storage,read_write> projected: array<f32>;
@group(0) @binding(2) var<storage,read_write> cache: array<f32>;
@group(0) @binding(3) var<uniform> p: Params;

@compute @workgroup_size(64)
fn rotary(@builtin(global_invocation_id) id:vec3<u32>) {
    let i=id.x*2u;
    let n=p.heads*p.dim;
    let width=p.kv*p.dim;
    if i>=n+width { return; }
    let angle=f32(p.pos)*pow(p.base,-f32(i%p.dim)/f32(p.dim));
    let c=cos(angle);
    let s=sin(angle);
    let a=projected[i];
    let b=projected[i+1u];
    let u=a*c-b*s;
    let v=a*s+b*c;
    if i<n {
        query[i]=u;
        query[i+1u]=v;
    } else {
        let at=p.pos*width+i-n;
        cache[at]=u;
        cache[at+1u]=v;
        let value=at+p.capacity*width;
        cache[value]=projected[i+width];
        cache[value+1u]=projected[i+width+1u];
    }
}

var<workgroup> scores:array<f32,2048>;
var<workgroup> scratch:array<f32,64>;
@compute @workgroup_size(64)
fn attend(@builtin(workgroup_id) group:vec3<u32>, @builtin(local_invocation_index) lane:u32) {
    let q=group.x*p.dim;
    let offset=(group.x/(p.heads/p.kv))*p.dim;
    let width=p.kv*p.dim;
    var high=-3.402823e38;
    for(var t=lane;t<=p.pos;t+=64u) {
        var dot=0.0;
        for(var j=0u;j<p.dim;j++) {
            dot+=query[q+j]*cache[t*width+offset+j];
        }
        let score=dot*inverseSqrt(f32(p.dim));
        scores[t]=score;
        high=max(high,score);
    }
    scratch[lane]=high;
    for(var d=32u;d>0u;d/=2u) {
        workgroupBarrier();
        if lane<d { scratch[lane]=max(scratch[lane],scratch[lane+d]); }
    }
    workgroupBarrier();
    let peak=scratch[0];
    workgroupBarrier();
    var sum=0.0;
    for(var t=lane;t<=p.pos;t+=64u) {
        let w=exp(scores[t]-peak);
        scores[t]=w;
        sum+=w;
    }
    scratch[lane]=sum;
    for(var d=32u;d>0u;d/=2u) {
        workgroupBarrier();
        if lane<d {scratch[lane]+=scratch[lane+d];}
    }
    workgroupBarrier();
    for(var j=lane;j<p.dim;j+=64u) {
        var out=0.0;
        for(var t=0u;t<=p.pos;t++) {
            out+=(scores[t]/scratch[0])*cache[(p.capacity+t)*width+offset+j];
        }
        projected[q+j]=out;
    }
}
