struct Pose {
    rotation: vec4<f32>,
    translation: vec4<f32>,
}

struct Assignment {
    slots: vec4<u32>,
    offset: vec4<f32>,
    rotation: vec4<f32>,
    scale: vec4<f32>,
}

// MeshInputUniform in Bevy 0.20.1. Leave all non-pose words untouched.
struct MeshInput {
    model: array<vec4<f32>, 3>,
    data: array<u32, 16>,
}

@group(0) @binding(0) var<storage, read> poses: array<Pose>;
@group(0) @binding(1) var<storage, read> assignments: array<Assignment>;
@group(0) @binding(2) var<storage, read_write> meshes: array<MeshInput>;

fn rotate(q: vec4<f32>, v: vec3<f32>) -> vec3<f32> {
    let t = 2.0 * cross(q.xyz, v);
    return v + q.w * t + cross(q.xyz, t);
}

fn multiply(a: vec4<f32>, b: vec4<f32>) -> vec4<f32> {
    return vec4(a.w * b.xyz + b.w * a.xyz + cross(a.xyz, b.xyz), a.w * b.w - dot(a.xyz, b.xyz));
}

@compute @workgroup_size(64)
fn update_mesh_input(@builtin(global_invocation_id) thread: vec3<u32>) {
    if (thread.x >= arrayLength(&assignments)) {
        return;
    }
    let assignment = assignments[thread.x];
    let mesh = assignment.slots.y;
    if (assignment.slots.z == 0u || mesh >= arrayLength(&meshes)) {
        return;
    }
    let pose = poses[assignment.slots.x];
    let origin = pose.translation.xyz + rotate(pose.rotation, assignment.offset.xyz);
    let rotation = multiply(pose.rotation, assignment.rotation);
    let x = rotate(rotation, vec3(assignment.scale.x, 0.0, 0.0));
    let y = rotate(rotation, vec3(0.0, assignment.scale.y, 0.0));
    let z = rotate(rotation, vec3(0.0, 0.0, assignment.scale.z));
    meshes[mesh].model[0] = vec4(x.x, y.x, z.x, origin.x);
    meshes[mesh].model[1] = vec4(x.y, y.y, z.y, origin.y);
    meshes[mesh].model[2] = vec4(x.z, y.z, z.z, origin.z);
}
