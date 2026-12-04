struct Pose {
    rotation: vec4<f32>,
    translation: vec4<f32>,
}

struct Spring {
    local_point: vec3<f32>,
    body: u32,
    goal: vec3<f32>,
    stiffness: f32,
    damping: f32,
    max_force: f32,
    com: u32,
    velocity: u32,
    force: u32,
}

@group(0) @binding(0) var<storage, read> poses: array<Pose>;
@group(0) @binding(1) var<storage, read_write> workspace: array<vec4<f32>>;
@group(0) @binding(2) var<uniform> spring: Spring;

fn rotate(q: vec4<f32>, p: vec3<f32>) -> vec3<f32> {
    let t = 2.0 * cross(q.xyz, p);
    return p + q.w * t + cross(q.xyz, t);
}

@compute @workgroup_size(1)
fn apply_wrench() {
    let p = poses[spring.body];
    let point = p.translation.xyz + rotate(p.rotation, spring.local_point);
    let lever = point - workspace[spring.com].xyz;
    let v = workspace[spring.velocity].xyz + cross(workspace[spring.velocity + 1u].xyz, lever);
    let force = spring.stiffness * (spring.goal - point) - spring.damping * v;
    let magnitude = length(force);
    if !(magnitude <= 3.402823e38) { return; }
    let bounded = force * min(1.0, spring.max_force / max(magnitude, 1e-8));
    let applied_force = bounded + workspace[spring.force].xyz;
    let applied_torque = cross(lever, bounded) + workspace[spring.force + 1u].xyz;
    let limit = vec3(3.402823e38);
    if all(abs(applied_force) <= limit) && all(abs(applied_torque) <= limit) {
        workspace[spring.force] = vec4(applied_force, workspace[spring.force].w);
        workspace[spring.force + 1u] = vec4(applied_torque, workspace[spring.force + 1u].w);
    }
}
