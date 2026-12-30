@group(0) @binding(0) var<storage,read> logits:array<f32>;
@group(0) @binding(1) var<storage,read_write> result:array<f32>;
@group(0) @binding(2) var<uniform> shape:vec4<u32>;

var<workgroup> ids:array<u32,64>;
var<workgroup> invalid:atomic<u32>;

fn best(a:u32,b:u32)->u32 {
    return select(a,b,logits[b]>logits[a] || (logits[b]==logits[a] && b<a));
}
@compute @workgroup_size(64)
fn greedy(@builtin(local_invocation_index) lane:u32, @builtin(workgroup_id) row:vec3<u32>) {
    let start=row.y*shape.x;
    var id=start;
    // Keep the running maximum in a register. Reloading logits[id] on
    // every iteration serializes the entire vocabulary scan.
    var score=logits[start];
    for(var i=start+lane;i<start+shape.x;i+=64u) {
        let value=logits[i];
        if (bitcast<u32>(value)&0x7f800000u)==0x7f800000u {atomicOr(&invalid,1u);}
        if value>score { score=value; id=i; }
    }
    ids[lane]=id;
    for(var d=32u;d>0u;d/=2u) {
        workgroupBarrier();
        if lane<d {ids[lane]=best(ids[lane],ids[lane+d]);}
    }
    if lane==0u {
        result[2u*row.y+1u]=logits[ids[0]];
        result[2u*row.y]=select(f32(ids[0]-start),-1.0,atomicLoad(&invalid)!=0u);
    }
}
