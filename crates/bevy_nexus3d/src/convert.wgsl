// glamx Pose3 stores quaternion xyzw, then xyz translation and one padding word.
struct Pose {
    rotation: vec4<f32>,
    translation: vec4<f32>,
}

struct Descriptor {
    slot: vec4<u32>,
    offset: vec4<f32>,
    rotation: vec4<f32>,
    size: vec4<f32>,
    color: vec4<f32>,
}

struct Instance {
    position: vec4<f32>,
    rotation: vec4<f32>,
    size: vec4<f32>,
    color: vec4<f32>,
}

@group(0) @binding(0) var<storage, read> poses: array<Pose>;
@group(0) @binding(1) var<storage, read> descriptors: array<Descriptor>;
@group(0) @binding(2) var<storage, read_write> instances: array<Instance>;

fn rotate(q: vec4<f32>, v: vec3<f32>) -> vec3<f32> {
    let t = 2.0 * cross(q.xyz, v);
    return v + q.w * t + cross(q.xyz, t);
}

fn multiply(a: vec4<f32>, b: vec4<f32>) -> vec4<f32> {
    return vec4(a.w * b.xyz + b.w * a.xyz + cross(a.xyz, b.xyz), a.w * b.w - dot(a.xyz, b.xyz));
}

@compute @workgroup_size(64)
fn convert(@builtin(global_invocation_id) id: vec3<u32>) {
    if (id.x >= arrayLength(&descriptors)) {
        return;
    }
    let item = descriptors[id.x];
    let pose = poses[item.slot.x];
    instances[id.x] = Instance(
        vec4(pose.translation.xyz + rotate(pose.rotation, item.offset.xyz), 1.0),
        multiply(pose.rotation, item.rotation),
        item.size,
        item.color,
    );
}
