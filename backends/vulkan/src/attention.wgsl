// One sequence and layer own the cache. The dispatch boundary after rotary
// makes this position's K and V visible to all query heads.
struct Params {
    heads:u32, kv:u32, dim:u32, pos:u32,
    base:f32, capacity:u32, pad0:u32, pad1:u32,
    pages:array<vec4<u32>,512>,
}
@group(0) @binding(0) var<storage,read_write> query: array<f32>;
@group(0) @binding(1) var<storage,read_write> projected: array<f32>;
@group(0) @binding(2) var<storage,read_write> cache: array<f32>;
@group(0) @binding(3) var<storage,read> params: array<Params>;

fn page(row:u32,t:u32)->u32 {return params[row].pages[t/4u][t%4u];}
@compute @workgroup_size(64)
fn rotary(@builtin(global_invocation_id) id:vec3<u32>) {
    let row=id.y;
    let i=id.x*2u;
    let n=params[row].heads*params[row].dim;
    let width=params[row].kv*params[row].dim;
    if i>=n+width { return; }
    let angle=f32(params[row].pos)*pow(params[row].base,-f32(i%params[row].dim)/f32(params[row].dim));
    let c=cos(angle);
    let s=sin(angle);
    let src=row*(n+2u*width)+i;
    let a=projected[src];
    let b=projected[src+1u];
    let u=a*c-b*s;
    let v=a*s+b*c;
    if i<n {
        query[row*n+i]=u;
        query[row*n+i+1u]=v;
    } else {
        let at=2u*page(row,params[row].pos)*width+i-n;
        cache[at]=u;
        cache[at+1u]=v;
        let value=at+width;
        cache[value]=projected[src+width];
        cache[value+1u]=projected[src+width+1u];
    }
}

var<workgroup> scores:array<f32,2048>;
var<workgroup> scratch:array<f32,64>;
@compute @workgroup_size(64)
fn attend(@builtin(workgroup_id) group:vec3<u32>, @builtin(local_invocation_index) lane:u32) {
    let row=group.y;
    let q=(row*params[row].heads+group.x)*params[row].dim;
    let offset=(group.x/(params[row].heads/params[row].kv))*params[row].dim;
    let width=params[row].kv*params[row].dim;
    var high=-3.402823e38;
    for(var t=lane;t<=params[row].pos;t+=64u) {
        var dot=0.0;
        for(var j=0u;j<params[row].dim;j++) {
            dot+=query[q+j]*cache[2u*page(row,t)*width+offset+j];
        }
        let score=dot*inverseSqrt(f32(params[row].dim));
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
    for(var t=lane;t<=params[row].pos;t+=64u) {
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
    for(var j=lane;j<params[row].dim;j+=64u) {
        var out=0.0;
        for(var t=0u;t<=params[row].pos;t++) {
            out+=(scores[t]/scratch[0])*cache[(2u*page(row,t)+1u)*width+offset+j];
        }
        projected[q+j]=out;
    }
}
