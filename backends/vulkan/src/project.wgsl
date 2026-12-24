@group(0) @binding(0) var<storage,read> x: array<f32>;
@group(0) @binding(1) var<storage,read> w: array<f32>;
@group(0) @binding(2) var<storage,read_write> y: array<f32>;
@group(0) @binding(3) var<uniform> shape: vec4<u32>;

@compute @workgroup_size(64)
fn project(@builtin(global_invocation_id) id: vec3<u32>) {
    let i = id.x;
    let count = shape.x;
    let n = shape.y;
    let k = shape.z;
    if i >= count { return; }
    switch shape.w {
        case 0u: {
            var sum = 0.0;
            for (var j = 0u; j < k; j++) {
                sum += x[(i/n)*k+j] * w[(i%n)*k+j];
            }
            y[i] = sum;
        }
        case 1u: { y[i] = x[i] + w[i]; }
        case 2u: { y[i] = x[i] / (1.0 + exp(-x[i])) * w[i]; }
        case 3u: {
            if i >= count/64u { return; }
            let row = i*64u;
            var sum = 0.0;
            for (var j=0u; j<64u; j++) { sum += x[row+j]*x[row+j]; }
            let scale = 1.0/sqrt(sum/64.0 + 1e-5);
            for (var j=0u; j<64u; j++) { y[row+j] = x[row+j]*(scale*w[j]); }
        }
        case 4u: {
            if i >= count/2u { return; }
            let p = 2u*i;
            y[p] = x[p]*w[p+1u] - x[p+1u]*w[p];
            y[p+1u] = x[p]*w[p] + x[p+1u]*w[p+1u];
        }
        case 5u: {
            if i >= count/8u { return; }
            let end = k + i/n + 1u;
            let stride = 4u*n;
            let head = ((i%n)/2u)*8u;
            let values = k*stride + count/2u;
            var scores: array<f32,128>;
            var peak = -3.4028234e38;
            for (var t=0u; t<end; t++) {
                var dot = 0.0;
                for (var j=0u; j<8u; j++) { dot += x[i*8u+j]*w[t*stride+head+j]; }
                scores[t] = dot/sqrt(8.0);
                peak = max(peak,scores[t]);
            }
            var total = 0.0;
            for (var t=0u; t<end; t++) {
                scores[t] = exp(scores[t]-peak);
                total += scores[t];
            }
            for (var j=0u; j<8u; j++) {
                var acc = 0.0;
                for (var t=0u; t<end; t++) {
                    acc += (scores[t]/total)*w[values+t*stride+head+j];
                }
                y[i*8u+j] = acc;
            }
        }
        default: {}
    }
}
