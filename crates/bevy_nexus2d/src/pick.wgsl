struct Pose {
    rotation: vec2<f32>,
    translation: vec2<f32>,
}

struct Shape {
    a: vec4<f32>,
    b: vec4<f32>,
    c: vec4<f32>,
}

struct Mass {
    inv_mass: vec2<f32>,
    com: vec2<f32>,
    pad: u32,
    inv_inertia: f32,
}

struct Query {
    origin: vec3<f32>,
    max_distance: f32,
    direction: vec3<f32>,
    count: u32,
    groups: u32,
}

struct Hit {
    local_point: vec3<f32>,
    distance: f32,
    world_point: vec3<f32>,
    slot: u32,
    pad: vec4<u32>,
}

@group(0) @binding(0) var<storage, read> poses: array<Pose>;
@group(0) @binding(1) var<storage, read> local_poses: array<Pose>;
@group(0) @binding(2) var<storage, read> shapes: array<Shape>;
@group(0) @binding(3) var<storage, read> parents: array<u32>;
@group(0) @binding(4) var<uniform> query: Query;
@group(0) @binding(5) var<storage, read_write> hit: Hit;
@group(0) @binding(6) var<storage, read> vertices: array<vec2<f32>>;
@group(0) @binding(7) var<storage, read> indices: array<u32>;
@group(0) @binding(8) var<storage, read_write> partial_hits: array<vec2<u32>>;
@group(0) @binding(9) var<storage, read> masses: array<Mass>;

var<workgroup> candidates: array<vec2<u32>, 64>;
const NONE: u32 = 0xffffffffu;

fn local_point(pose: Pose, point: vec2<f32>) -> vec2<f32> {
    let p = point - pose.translation;
    let r = pose.rotation;
    return vec2(dot(r, p), r.x * p.y - r.y * p.x);
}

fn cross2(a: vec2<f32>, b: vec2<f32>) -> f32 {
    return a.x * b.y - a.y * b.x;
}

fn capsule(p: vec2<f32>, a: vec2<f32>, b: vec2<f32>, radius: f32) -> bool {
    let edge = b - a;
    let t = clamp(dot(p - a, edge) / max(dot(edge, edge), 1e-20), 0.0, 1.0);
    let delta = p - a - t * edge;
    return dot(delta, delta) <= radius * radius;
}

fn convex(p: vec2<f32>, shape: Shape) -> bool {
    let first = bitcast<u32>(shape.a.x);
    let end = bitcast<u32>(shape.a.y);
    for (var i = first; i < end; i += 1u) {
        let a = vertices[i];
        let b = vertices[select(i + 1u, first, i + 1u == end)];
        if cross2(b - a, p - a) < 0.0 { return false; }
    }
    return first < end;
}

fn polyline(p: vec2<f32>, shape: Shape) -> bool {
    // Same contact thickness as Nexus's polyline narrow phase.
    let radius = 0.4;
    let vertex_root = bitcast<u32>(shape.a.x);
    let index_root = bitcast<u32>(shape.a.y);
    let nodes = bitcast<u32>(shape.a.z);
    let vertex_base = vertex_root + 2u * nodes;
    let segment_base = index_root + 3u * nodes;
    var node = 0u;
    for (var i = 0u; i < nodes && node < nodes; i += 1u) {
        let v = vertex_root + 2u * node;
        let n = index_root + 3u * node;
        let entry = indices[n];
        node = indices[n + 1u];
        if any(p < vertices[v] - vec2(radius)) || any(p > vertices[v + 1u] + vec2(radius)) { continue; }
        if entry == NONE {
            let segment = segment_base + 2u * indices[n + 2u];
            if capsule(p, vertices[vertex_base + indices[segment]], vertices[vertex_base + indices[segment + 1u]], radius) {
                return true;
            }
        } else {
            node = entry;
        }
    }
    return false;
}

fn contains(p: vec2<f32>, shape: Shape) -> bool {
    switch bitcast<u32>(shape.a.w) {
        case 0u: { return dot(p, p) <= shape.a.x * shape.a.x; }
        case 1u: { return all(abs(p) <= shape.a.xy); }
        case 2u: { return capsule(p, shape.a.xy, shape.b.xy, shape.b.w); }
        case 5u: { return polyline(p, shape); }
        case 7u: { return convex(p, shape); }
        default: { return false; }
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
    for (var i = batch.x * 64u + lane; i < query.count; i += query.groups * 64u) {
        let parent = parents[i];
        let p = local_point(local_poses[i], local_point(poses[parent], query.origin.xy));
        if contains(p, shapes[i]) {
            let fixed = all(masses[parent].inv_mass == vec2(0.0));
            best = closest(best, vec2(select(0u, 1u, fixed), i));
        }
    }
    reduce(lane, best);
    if lane == 0u { partial_hits[batch.x] = candidates[0]; }
}

@compute @workgroup_size(64)
fn resolve_hit(@builtin(local_invocation_index) lane: u32) {
    var best = vec2(NONE, NONE);
    for (var i = lane; i < query.groups; i += 64u) {
        best = closest(best, partial_hits[i]);
    }
    reduce(lane, best);
    if lane == 0u {
        let choice = candidates[0].y;
        hit.slot = NONE;
        if choice != NONE {
            let body = parents[choice];
            hit.slot = body;
            hit.distance = 0.0;
            hit.world_point = vec3(query.origin.xy, 0.0);
            hit.local_point = vec3(local_point(poses[body], query.origin.xy), 0.0);
        }
    }
}
