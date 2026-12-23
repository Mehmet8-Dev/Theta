@group(0) @binding(0) var<storage,read> x: array<f32>;
@group(0) @binding(1) var<storage,read> w: array<f32>;
@group(0) @binding(2) var<storage,read_write> y: array<f32>;
@group(0) @binding(3) var<uniform> shape: vec4<u32>;

@compute @workgroup_size(64)
fn project(@builtin(global_invocation_id) id: vec3<u32>) {
    let n = shape.y;
    let k = shape.z;
    if id.x >= shape.x * n { return; }
    let a = (id.x / n) * k;
    let b = (id.x % n) * k;
    var sum = 0.0;
    for (var j = 0u; j < k; j++) {
        sum += x[a+j] * w[b+j];
    }
    y[id.x] = sum;
}
