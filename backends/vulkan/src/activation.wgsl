// One workgroup owns a row. The residual stream stays separate from the
// projection scratch, which is overwritten by each attention/FFN pass.
struct Params { width: u32, eps: f32 }
@group(0) @binding(0) var<storage, read_write> activation: array<f32>;
@group(0) @binding(1) var<storage, read_write> scratch: array<f32>;
@group(0) @binding(2) var<storage, read> weight: array<f32>;
@group(0) @binding(3) var<uniform> params: Params;
var<workgroup> sums: array<f32, 128>;

@compute @workgroup_size(128)
fn rms(@builtin(workgroup_id) row: vec3<u32>, @builtin(local_invocation_index) lane: u32) {
    let start = row.x * params.width;
    var total = 0.0;
    for (var i = lane; i < params.width; i += 128u) {
        let v = activation[start + i];
        total += v * v;
    }
    sums[lane] = total;
    for (var d = 64u; d > 0u; d /= 2u) {
        workgroupBarrier();
        if lane < d { sums[lane] += sums[lane + d]; }
    }
    workgroupBarrier();
    let scale = inverseSqrt(sums[0] / f32(params.width) + params.eps);
    for (var i = lane; i < params.width; i += 128u) {
        scratch[start + i] = weight[i] * (activation[start + i] * scale);
    }
}

@compute @workgroup_size(128)
fn residual(@builtin(global_invocation_id) id: vec3<u32>) {
    if id.x < params.width {
        let i = id.y * params.width + id.x;
        activation[i] += scratch[i];
    }
}
