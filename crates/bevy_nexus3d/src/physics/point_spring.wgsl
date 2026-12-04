struct Pose {
    rotation: vec4<f32>,
    translation: vec4<f32>,
}

struct Velocity {
    linear: vec3<f32>,
    pad_linear: u32,
    angular: vec3<f32>,
    pad_angular: u32,
}

struct Mass {
    inertia_frame: vec4<f32>,
    inv_principal_inertia: vec3<f32>,
    pad_inertia: u32,
    inv_mass: vec3<f32>,
    pad_mass: u32,
    com: vec3<f32>,
    pad_com: u32,
}

struct Spring {
    local_point: vec3<f32>,
    slot: u32,
    goal: vec3<f32>,
    dt: f32,
    stiffness: f32,
    damping: f32,
    max_force: f32,
    padding: f32,
}

@group(0) @binding(0) var<storage, read> poses: array<Pose>;
@group(0) @binding(1) var<storage, read> masses: array<Mass>;
@group(0) @binding(2) var<storage, read_write> velocities: array<Velocity>;
@group(0) @binding(3) var<uniform> spring: Spring;

fn rotate(q: vec4<f32>, p: vec3<f32>) -> vec3<f32> {
    let t = 2.0 * cross(q.xyz, p);
    return p + q.w * t + cross(q.xyz, t);
}

fn inverse_rotate(q: vec4<f32>, p: vec3<f32>) -> vec3<f32> {
    return rotate(vec4(-q.xyz, q.w), p);
}

@compute @workgroup_size(1)
fn apply_spring() {
    let slot = spring.slot;
    let p = poses[slot];
    let mass = masses[slot];
    let v = velocities[slot];
    let anchor = p.translation.xyz + rotate(p.rotation, spring.local_point);
    let lever = rotate(p.rotation, spring.local_point - mass.com);
    let point_velocity = v.linear + cross(v.angular, lever);
    let force = spring.stiffness * (spring.goal - anchor) - spring.damping * point_velocity;
    let magnitude = length(force);
    if !(magnitude <= 3.402823e38) { return; }
    let impulse = spring.dt * force * min(1.0, spring.max_force / max(magnitude, 1e-8));
    let torque = cross(lever, impulse);
    let principal_torque = inverse_rotate(mass.inertia_frame, inverse_rotate(p.rotation, torque));
    let local_angular_delta = rotate(mass.inertia_frame, mass.inv_principal_inertia * principal_torque);
    let linear = v.linear + impulse * mass.inv_mass;
    let angular = v.angular + rotate(p.rotation, local_angular_delta);
    let limit = vec3(3.402823e38);
    if all(abs(linear) <= limit) && all(abs(angular) <= limit) {
        velocities[slot].linear = linear;
        velocities[slot].angular = angular;
    }
}
