struct Pose {
    rotation: vec4<f32>,
    translation: vec4<f32>,
}

struct Bounds {
    minimum: array<atomic<u32>, 3>,
    maximum: array<atomic<u32>, 3>,
    invalid: atomic<u32>,
    count: u32,
}

@group(0) @binding(0) var<storage, read> poses: array<Pose>;
@group(0) @binding(1) var<storage, read_write> bounds: Bounds;

// Map finite IEEE floats into unsigned integers sorted by numerical value.
fn ordered(value: f32) -> u32 {
    let bits = bitcast<u32>(value);
    return bits ^ select(0x80000000u, 0xffffffffu, (bits & 0x80000000u) != 0u);
}

@compute @workgroup_size(64)
fn measure(@builtin(global_invocation_id) thread: vec3<u32>) {
    if (thread.x >= bounds.count) {
        return;
    }
    let pose = poses[thread.x];
    let p = pose.translation.xyz;
    let finite = vec4<u32>(0x7f800000u);
    if any((bitcast<vec4<u32>>(pose.translation) & finite) == finite)
        || any((bitcast<vec4<u32>>(pose.rotation) & finite) == finite) {
        atomicAdd(&bounds.invalid, 1u);
        return;
    }
    for (var axis = 0u; axis < 3u; axis++) {
        let value = ordered(p[axis]);
        atomicMin(&bounds.minimum[axis], value);
        atomicMax(&bounds.maximum[axis], value);
    }
}
