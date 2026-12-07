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
    groups: u32,
    index_start: u32,
    index_stride: u32,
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
@group(0) @binding(6) var<storage, read> vertices: array<vec4<f32>>;
@group(0) @binding(7) var<storage, read> indices: array<u32>;
@group(0) @binding(8) var<storage, read_write> partial_hits: array<vec2<u32>>;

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

fn bounds(o: vec3<f32>, d: vec3<f32>, mins: vec3<f32>, maxs: vec3<f32>, limit: f32) -> f32 {
    var near = 0.0;
    var far = limit;
    for (var axis = 0u; axis < 3u; axis += 1u) {
        if abs(d[axis]) < 1e-8 {
            if o[axis] < mins[axis] || o[axis] > maxs[axis] { return MISS; }
        } else {
            let first = (mins[axis] - o[axis]) / d[axis];
            let second = (maxs[axis] - o[axis]) / d[axis];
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

fn disk(o: vec3<f32>, d: vec3<f32>, y: f32, radius_sq: f32) -> f32 {
    if abs(d.y) <= 1e-8 { return MISS; }
    let t = (y - o.y) / d.y;
    let radial = o.xz + t * d.xz;
    return select(MISS, t, t >= 0.0 && dot(radial, radial) <= radius_sq);
}

fn axial_shape(o: vec3<f32>, d: vec3<f32>, h: f32, radius: f32, cone: bool) -> f32 {
    let slope_sq = select(0.0, (radius / (2.0 * h)) * (radius / (2.0 * h)), cone);
    let radius_term = select(radius * radius, 0.0, cone);
    let y = h - o.y;
    let c = dot(o.xz, o.xz) - slope_sq * y * y - radius_term;
    if abs(o.y) <= h && c <= 0.0 { return 0.0; }
    let a = dot(d.xz, d.xz) - slope_sq * d.y * d.y;
    let b = dot(o.xz, d.xz) + slope_sq * y * d.y;
    var result = disk(o, d, -h, radius * radius);
    if !cone { result = min(result, disk(o, d, h, radius * radius)); }
    let discriminant = b * b - a * c;
    var roots = vec2(MISS);
    if abs(a) > 1e-8 {
        if discriminant >= 0.0 {
            let offset = sqrt(discriminant);
            roots = vec2((-b - offset) / a, (-b + offset) / a);
        }
    } else if abs(b) > 1e-8 {
        roots.x = -c / (2.0 * b);
    }
    for (var i = 0u; i < 2u; i += 1u) {
        let t = roots[i];
        if t >= 0.0 && t < result && abs(o.y + t * d.y) <= h { result = t; }
    }
    return result;
}

fn convex(o: vec3<f32>, d: vec3<f32>, shape: Shape) -> f32 {
    let base = bitcast<u32>(shape.a.x);
    let end = bitcast<u32>(shape.b.y);
    var near = 0.0;
    var far = ray.max_distance;
    // The packed indices give an outward face normal, including polygonal faces.
    for (var i = bitcast<u32>(shape.b.x); i < end; i += 3u) {
        let a = vertices[base + indices[i]].xyz;
        let b = vertices[base + indices[i + 1u]].xyz;
        let c = vertices[base + indices[i + 2u]].xyz;
        let n = cross(b - a, c - a);
        let side = dot(n, o - a);
        let velocity = dot(n, d);
        if abs(velocity) <= 1e-8 {
            if side > 0.0 { return MISS; }
        } else if velocity < 0.0 {
            near = max(near, -side / velocity);
        } else {
            far = min(far, -side / velocity);
        }
        if near > far { return MISS; }
    }
    return near;
}

fn triangle(o: vec3<f32>, d: vec3<f32>, a: vec3<f32>, b: vec3<f32>, c: vec3<f32>) -> f32 {
    let ab = b - a;
    let ac = c - a;
    let h = cross(d, ac);
    let determinant = dot(ab, h);
    if abs(determinant) < 1e-8 { return MISS; }
    let ao = o - a;
    let u = dot(ao, h) / determinant;
    let q = cross(ao, ab);
    let v = dot(d, q) / determinant;
    let t = dot(ac, q) / determinant;
    return select(MISS, t, u >= 0.0 && v >= 0.0 && u + v <= 1.0 && t >= 0.0);
}

fn trimesh(o: vec3<f32>, d: vec3<f32>, shape: Shape) -> f32 {
    let vertex_root = bitcast<u32>(shape.a.x);
    let index_root = bitcast<u32>(shape.a.y);
    let nodes = bitcast<u32>(shape.a.z);
    let vertex_base = vertex_root + 2u * nodes;
    let triangle_base = index_root + 3u * nodes;
    var node = 0u;
    var best = MISS;
    for (var i = 0u; i < nodes && node < nodes; i += 1u) {
        let v = vertex_root + 2u * node;
        let n = index_root + 3u * node;
        let entry = indices[n];
        node = indices[n + 1u];
        if bounds(o, d, vertices[v].xyz, vertices[v + 1u].xyz, min(ray.max_distance, best)) == MISS {
            continue;
        }
        if entry == NONE {
            let t = triangle_base + 3u * indices[n + 2u];
            best = min(best, triangle(o, d, vertices[vertex_base + indices[t]].xyz,
                vertices[vertex_base + indices[t + 1u]].xyz, vertices[vertex_base + indices[t + 2u]].xyz));
        } else {
            node = entry;
        }
    }
    return best;
}

fn cast_shape(origin: vec3<f32>, direction: vec3<f32>, shape: Shape) -> f32 {
    switch bitcast<u32>(shape.a.w) {
        case 0u: { return sphere(origin, direction, shape.a.x); }
        case 1u: { return bounds(origin, direction, -shape.a.xyz, shape.a.xyz, ray.max_distance); }
        case 2u: { return capsule(origin, direction, shape.a.xyz, shape.b.xyz, shape.b.w); }
        case 3u, 4u: { return axial_shape(origin, direction, shape.a.x, shape.a.y, bitcast<u32>(shape.a.w) == 3u); }
        case 6u: { return trimesh(origin, direction, shape); }
        case 7u: { return convex(origin, direction, shape); }
        case 8u: { return triangle(origin, direction, shape.a.xyz, shape.b.xyz, shape.c.xyz); }
        default: { return MISS; }
    }
}

fn closest(a: vec2<u32>, b: vec2<u32>) -> vec2<u32> {
    if b.x < a.x || (b.x == a.x && b.y < a.y) { return b; }
    return a;
}

fn reduce(lane: u32, best: vec2<u32>) {
    candidates[lane] = best;
    workgroupBarrier();
    for (var stride = 32u; stride > 0u; stride /= 2u) {
        if lane < stride {
            candidates[lane] = closest(candidates[lane], candidates[lane + stride]);
        }
        workgroupBarrier();
    }
}

@compute @workgroup_size(64)
fn pick_candidates(@builtin(local_invocation_index) lane: u32, @builtin(workgroup_id) batch: vec3<u32>) {
    var best = vec2(NONE, NONE);
    for (var i = batch.x * 64u + lane; i < ray.count; i += ray.groups * 64u) {
        let collider = ray.index_start + i * ray.index_stride;
        let body = poses[parents[collider]];
        let local = local_poses[collider];
        let body_origin = inverse_rotate(body.rotation, ray.origin - body.translation.xyz);
        let body_direction = inverse_rotate(body.rotation, ray.direction);
        let origin = inverse_rotate(local.rotation, body_origin - local.translation.xyz);
        let direction = inverse_rotate(local.rotation, body_direction);
        let distance = cast_shape(origin, direction, shapes[collider]);
        if distance < MISS && distance <= ray.max_distance && distance >= 0.0 {
            best = closest(best, vec2(bitcast<u32>(distance + 0.0), collider));
        }
    }
    reduce(lane, best);
    if lane == 0u { partial_hits[batch.x] = candidates[0]; }
}

@compute @workgroup_size(64)
fn resolve_hit(@builtin(local_invocation_index) lane: u32) {
    var best = vec2(NONE, NONE);
    for (var i = lane; i < ray.groups; i += 64u) {
        best = closest(best, partial_hits[i]);
    }
    reduce(lane, best);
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
