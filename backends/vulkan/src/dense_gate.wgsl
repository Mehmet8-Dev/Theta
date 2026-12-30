@group(0) @binding(4) var<storage,read> up: array<f32>;

@compute @workgroup_size(64)
fn dense_gate(@builtin(workgroup_id) group:vec3<u32>, @builtin(local_invocation_index) lane:u32) {
    let k = shape.z;
    let gate_start = (group.x + (shape.w & 65535u)) * k;
    let up_start = (group.x + (shape.w >> 16u)) * k;
    var total = vec2<f32>(0.);
    for (var i = lane; i < k; i += 64u) {
        let values = vec2<f32>(bitcast<f32>(w[gate_start + i]), up[up_start + i]);
        total += x[group.y * k + i] * values;
    }
    publish_sum(group.y, group.x, lane, total);
}
