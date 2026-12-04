struct Range {
    start: u32,
    count: u32,
    stride: u32,
    pad: u32,
    plane: vec4<f32>,
}

struct Summary {
    low: vec3<u32>,
    finite: u32,
    high: vec3<u32>,
    below: u32,
}

@group(0) @binding(0) var<storage, read> positions: array<f32>;
@group(0) @binding(1) var<uniform> region: Range;
@group(0) @binding(2) var<storage, read_write> result: array<atomic<u32>, 8>;
var<workgroup> data: array<Summary, 64>;

fn ordered(x: vec3<u32>) -> vec3<u32> {
    return x ^ select(vec3(0x80000000u), vec3(0xffffffffu), (x & vec3(0x80000000u)) != vec3(0u));
}

fn merge(a: Summary, b: Summary) -> Summary {
    return Summary(min(a.low, b.low), a.finite + b.finite, max(a.high, b.high), a.below + b.below);
}

@compute @workgroup_size(64)
fn reduce(
    @builtin(global_invocation_id) global_id: vec3<u32>,
    @builtin(local_invocation_index) lane: u32,
    @builtin(num_workgroups) grid: vec3<u32>,
) {
    var value = Summary(vec3(0xffffffffu), 0u, vec3(0u), 0u);
    for (var i = global_id.x; i < region.count; i += grid.x * 64u) {
        let start = (region.start + i) * region.stride;
        var point = vec3(positions[start], positions[start + 1u], 0.0);
        if region.stride == 4u {
            point.z = positions[start + 2u];
        }
        let bits = bitcast<vec3<u32>>(point);
        if all((bits & vec3(0x7f800000u)) != vec3(0x7f800000u)) {
            let rounded = ordered(bits);
            value = merge(value, Summary(rounded, 1u, rounded, select(0u, 1u, dot(region.plane.xyz, point) < region.plane.w)));
        }
    }
    data[lane] = value;
    workgroupBarrier();
    for (var width = 32u; width > 0u; width /= 2u) {
        if lane < width {
            data[lane] = merge(data[lane], data[lane + width]);
        }
        workgroupBarrier();
    }
    if lane == 0u {
        let total = data[lane];
        atomicMin(&result[0], total.low.x);
        atomicMin(&result[1], total.low.y);
        atomicMin(&result[2], total.low.z);
        atomicMax(&result[3], total.high.x);
        atomicMax(&result[4], total.high.y);
        atomicMax(&result[5], total.high.z);
        atomicAdd(&result[6], total.finite);
        atomicAdd(&result[7], total.below);
    }
}
