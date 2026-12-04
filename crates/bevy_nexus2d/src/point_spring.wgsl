struct Pose {
    rotation: vec2<f32>,
    translation: vec2<f32>,
}

struct Velocity {
    linear: vec2<f32>,
    angular: f32,
    pad: u32,
}

struct Mass {
    inv_mass: vec2<f32>,
    com: vec2<f32>,
    pad: u32,
    inv_inertia: f32,
}

struct Spring {
    local_point: vec2<f32>,
    goal: vec2<f32>,
    slot: u32,
    dt: f32,
    stiffness: f32,
    damping: f32,
    max_force: f32,
}

@group(0) @binding(0) var<storage, read> poses: array<Pose>;
@group(0) @binding(1) var<storage, read> masses: array<Mass>;
@group(0) @binding(2) var<storage, read_write> velocities: array<Velocity>;
@group(0) @binding(3) var<uniform> spring: Spring;

fn rotate(r: vec2<f32>, p: vec2<f32>) -> vec2<f32> {
    return vec2(r.x * p.x - r.y * p.y, r.y * p.x + r.x * p.y);
}

@compute @workgroup_size(1)
fn apply_spring() {
    let slot = spring.slot;
    let pose = poses[slot];
    let mass = masses[slot];
    let velocity = velocities[slot];
    let point = pose.translation + rotate(pose.rotation, spring.local_point);
    let lever = rotate(pose.rotation, spring.local_point - mass.com);
    let point_velocity = velocity.linear + velocity.angular * vec2(-lever.y, lever.x);
    let force = spring.stiffness * (spring.goal - point) - spring.damping * point_velocity;
    let magnitude = length(force);
    if !(magnitude <= 3.402823e38) { return; }
    let impulse = spring.dt * force * min(1.0, spring.max_force / max(magnitude, 1e-8));
    let torque = lever.x * impulse.y - lever.y * impulse.x;
    let linear = velocity.linear + impulse * mass.inv_mass;
    let angular = velocity.angular + torque * mass.inv_inertia;
    let limit = 3.402823e38;
    if all(abs(linear) <= vec2(limit)) && abs(angular) <= limit {
        velocities[slot].linear = linear;
        velocities[slot].angular = angular;
    }
}
