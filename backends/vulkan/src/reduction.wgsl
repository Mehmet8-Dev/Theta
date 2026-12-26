// The incoming row becomes the result. Never fold the replicated residual
// into either partial before both projections have been summed.
@group(0) @binding(0) var<storage, read> local_part: array<f32>;
@group(0) @binding(1) var<storage, read_write> peer: array<f32>;
@group(0) @binding(2) var<storage, read> residual: array<f32>;

@compute @workgroup_size(128)
fn reduce(@builtin(global_invocation_id) id: vec3<u32>) {
    let i = id.x;
    if i < arrayLength(&peer) {
        let sum = local_part[i] + peer[i];
        peer[i] = residual[i] + sum;
    }
}
