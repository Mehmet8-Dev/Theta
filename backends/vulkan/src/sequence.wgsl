struct Range {
    start: u32,
    count: u32,
    tag: u32,
    width: u32,
}
@group(0) @binding(0) var<storage, read> row0: array<f32>;
@group(0) @binding(5) var<storage, read> row1: array<f32>;
@group(0) @binding(6) var<storage, read> row2: array<f32>;
@group(0) @binding(7) var<storage, read> row3: array<f32>;
@group(0) @binding(1) var<storage, read_write> wire: array<u32>;
@group(0) @binding(2) var<uniform> span: Range;
@group(0) @binding(3) var<storage, read> incoming: array<u32>;
@group(0) @binding(4) var<storage, read_write> residual: array<f32>;

var<workgroup> peaks: array<u32, 128>;

fn projected(index: u32) -> f32 {
    let offset = index % span.width;
    switch index / span.width {
        case 0u: { return row0[offset]; }
        case 1u: { return row1[offset]; }
        case 2u: { return row2[offset]; }
        default: { return row3[offset]; }
    }
}


@compute @workgroup_size(128)
fn pack(@builtin(local_invocation_index) lane: u32) {
    var peak = 0u;
    for (var i = lane; i < span.count; i += 128u) {
        peak = max(peak, bitcast<u32>(projected(span.start + i)) & 0x7fffffffu);
    }
    peaks[lane] = peak;
    for (var stride = 64u; stride > 0u; stride /= 2u) {
        workgroupBarrier();
        if lane < stride {
            peaks[lane] = max(peaks[lane], peaks[lane + stride]);
        }
    }
    workgroupBarrier();
    let bits = peaks[0];
    let scale = select(bitcast<f32>(bits) / 127.0, 1.0, bits == 0u);
    let compact = scale >= 1.1754944e-38 && bits < 0x7f7fffffu;
    if lane == 0u {
        wire[0] = select(select(0u, 2u, bits < 0x7f800000u), 7u, compact);
        if compact {
            wire[1] = bitcast<u32>(scale);
        }
    }
    for (var j = lane * 4u; j < span.count; j += 512u) {
        if compact {
            var word = 0u;
            for (var k = 0u; k < 4u; k += 1u) {
                let q = i32(clamp(round(projected(span.start + j + k) / scale), -127.0, 127.0));
                word |= (u32(q) & 255u) << (k * 8u);
            }
            wire[2u + j / 4u] = word;
        } else {
            for (var k = 0u; k < 4u; k += 1u) {
                wire[1u + j + k] = bitcast<u32>(projected(span.start + j + k));
            }
        }
    }
}

@compute @workgroup_size(128)
fn merge(@builtin(global_invocation_id) id: vec3<u32>) {
    let i = id.x;
    if i < span.count {
        var remote = bitcast<f32>(incoming[i]);
        if span.tag == 7u {
            let word = bitcast<i32>(incoming[1u + i / 4u]);
            remote = f32(extractBits(word, (i % 4u) * 8u, 8u)) * bitcast<f32>(incoming[0]);
        }
        residual[i] += projected(span.start + i) + remote;
    }
}

@group(0) @binding(8) var<storage, read> norm_weights: array<f32>;
var<workgroup> squares: array<f32, 128>;

@compute @workgroup_size(128)
fn normalize(@builtin(local_invocation_index) lane: u32,
             @builtin(workgroup_id) group: vec3<u32>) {
    let offset = group.x * span.width;
    var sum = 0.0;
    for (var i = lane; i < span.width; i += 128u) {
        let x = residual[offset + i];
        sum += x * x;
    }
    squares[lane] = sum;
    for (var stride = 64u; stride > 0u; stride /= 2u) {
        workgroupBarrier();
        if lane < stride {
            squares[lane] += squares[lane + stride];
        }
    }
    workgroupBarrier();
    let scale = inverseSqrt(squares[0] / f32(span.width) + bitcast<f32>(span.tag));
    for (var i = lane; i < span.width; i += 128u) {
        wire[offset + i] = bitcast<u32>(norm_weights[i] * (residual[offset + i] * scale));
    }
}
