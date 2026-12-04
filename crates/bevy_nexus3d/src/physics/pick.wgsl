struct Pose {
    rotation: vec4<f32>,
    translation: vec4<f32>,
}

// The type tag is bitcast into shape.a.w by Nexus.
struct Shape {
    a: vec4<f32>,
    b: vec4<f32>,
    c: vec4<f32>,
}

struct Ray {
    origin: vec3<f32>,
    max_distance: f32,
    direction: vec3<f32>,
    count: u32,
}

struct Hit {
    local_point: vec3<f32>,
    distance: f32,
    world_point: vec3<f32>,
    slot: u32,
    padding: vec4<u32>,
}

@group(0) @binding(0) var<storage, read> poses: array<Pose>;
@group(0) @binding(1) var<storage, read> local_poses: array<Pose>;
@group(0) @binding(2) var<storage, read> shapes: array<Shape>;
@group(0) @binding(3) var<storage, read> parents: array<u32>;
@group(0) @binding(4) var<uniform> ray: Ray;
@group(0) @binding(5) var<storage, read_write> hit: Hit;

var<workgroup> candidates: array<vec2<u32>, 64>;
const NONE: u32 = 0xffffffffu;
const MISS: f32 = 3.402823e38;

fn rotate(q: vec4<f32>, p: vec3<f32>) -> vec3<f32> {
    let t = 2.0 * cross(q.xyz, p);
    return p + q.w * t + cross(q.xyz, t);
}

fn inverse_rotate(q: vec4<f32>, p: vec3<f32>) -> vec3<f32> {
    return rotate(vec4(-q.xyz, q.w), p);
}

fn sphere(o: vec3<f32>, d: vec3<f32>, radius: f32) -> f32 {
    let c = dot(o, o) - radius * radius;
    if c <= 0.0 { return 0.0; }
    let b = dot(o, d);
    let discriminant = b * b - c;
    if b >= 0.0 || discriminant < 0.0 { return MISS; }
    return -b - sqrt(discriminant);
}

fn cuboid(o: vec3<f32>, d: vec3<f32>, half_extents: vec3<f32>) -> f32 {
    var near = 0.0;
    var far = ray.max_distance;
    for (var axis = 0u; axis < 3u; axis += 1u) {
        if abs(d[axis]) < 1e-8 {
            if abs(o[axis]) > half_extents[axis] { return MISS; }
        } else {
            let first = (-half_extents[axis] - o[axis]) / d[axis];
            let second = (half_extents[axis] - o[axis]) / d[axis];
            near = max(near, min(first, second));
            far = min(far, max(first, second));
        }
    }
    return select(MISS, near, near <= far);
}

fn capsule(origin: vec3<f32>, d: vec3<f32>, a: vec3<f32>, b: vec3<f32>, radius: f32) -> f32 {
    let o = origin - a;
    let segment = b - a;
    let length_sq = dot(segment, segment);
    if length_sq == 0.0 { return sphere(o, d, radius); }
    let position = dot(o, segment);
    let offset = o - segment * clamp(position / length_sq, 0.0, 1.0);
    if dot(offset, offset) <= radius * radius { return 0.0; }
    let direction = dot(d, segment);
    let transverse_d = d - segment * direction / length_sq;
    let transverse_o = o - segment * position / length_sq;
    let qa = dot(transverse_d, transverse_d);
    let qb = dot(transverse_o, transverse_d);
    let qc = dot(transverse_o, transverse_o) - radius * radius;
    let discriminant = qb * qb - qa * qc;
    var result = min(sphere(o, d, radius), sphere(origin - b, d, radius));
    if qa > 1e-8 && discriminant >= 0.0 {
        let t = (-qb - sqrt(discriminant)) / qa;
        let y = position + t * direction;
        if t >= 0.0 && y >= 0.0 && y <= length_sq { result = min(result, t); }
    }
    return result;
}

fn closest(a: vec2<u32>, b: vec2<u32>) -> vec2<u32> {
    if b.x < a.x || (b.x == a.x && b.y < a.y) { return b; }
    return a;
}

@compute @workgroup_size(64)
fn pick(@builtin(local_invocation_index) lane: u32) {
    var best = vec2(NONE, NONE);
    for (var i = lane; i < ray.count; i += 64u) {
        let body = poses[parents[i]];
        let local = local_poses[i];
        let body_origin = inverse_rotate(body.rotation, ray.origin - body.translation.xyz);
        let body_direction = inverse_rotate(body.rotation, ray.direction);
        let origin = inverse_rotate(local.rotation, body_origin - local.translation.xyz);
        let direction = inverse_rotate(local.rotation, body_direction);
        let shape = shapes[i];
        let tag = bitcast<u32>(shape.a.w);
        var distance = MISS;
        if tag == 0u { distance = sphere(origin, direction, shape.a.x); }
        if tag == 1u { distance = cuboid(origin, direction, shape.a.xyz); }
        if tag == 2u { distance = capsule(origin, direction, shape.a.xyz, shape.b.xyz, shape.b.w); }
        if distance < MISS && distance <= ray.max_distance && distance >= 0.0 {
            best = closest(best, vec2(bitcast<u32>(distance + 0.0), i));
        }
    }
    candidates[lane] = best;
    workgroupBarrier();
    for (var stride = 32u; stride > 0u; stride /= 2u) {
        if lane < stride {
            candidates[lane] = closest(candidates[lane], candidates[lane + stride]);
        }
        workgroupBarrier();
    }
    if lane == 0u {
        let nearest = candidates[0];
        hit.slot = NONE;
        if nearest.y != NONE {
            let slot = parents[nearest.y];
            let body = poses[slot];
            let distance = bitcast<f32>(nearest.x);
            let world_point = ray.origin + distance * ray.direction;
            hit.slot = slot;
            hit.distance = distance;
            hit.world_point = world_point;
            hit.local_point = inverse_rotate(body.rotation, world_point - body.translation.xyz);
        }
    }
}
