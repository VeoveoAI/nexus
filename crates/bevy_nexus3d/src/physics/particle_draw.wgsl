struct View {
    clip_from_world: mat4x4<f32>,
}

@group(0) @binding(0) var<uniform> view: View;

struct VertexOut {
    @builtin(position) clip: vec4<f32>,
    @location(0) color: vec4<f32>,
}

// Two octahedral fans. Each side has the outward-facing winding.
const POINTS = array<vec3<f32>, 6>(
    vec3(0.0, 0.5, 0.0), vec3(0.0, -0.5, 0.0), vec3(0.5, 0.0, 0.0),
    vec3(0.0, 0.0, 0.5), vec3(-0.5, 0.0, 0.0), vec3(0.0, 0.0, -0.5),
);
const TRIANGLES = array<vec3<u32>, 8>(
    vec3(0u, 3u, 2u), vec3(0u, 4u, 3u), vec3(0u, 5u, 4u), vec3(0u, 2u, 5u),
    vec3(1u, 2u, 3u), vec3(1u, 3u, 4u), vec3(1u, 4u, 5u), vec3(1u, 5u, 2u),
);

@vertex
fn vertex(
    @builtin(vertex_index) vertex_id: u32,
    @location(0) position: vec3<f32>,
    @location(1) x: vec3<f32>,
    @location(2) y: vec3<f32>,
    @location(3) z: vec3<f32>,
    @location(4) color: vec4<f32>,
) -> VertexOut {
    let f = TRIANGLES[vertex_id / 3u];
    let transform = mat3x3(x, y, z);
    let a = transform * POINTS[f.x];
    let b = transform * POINTS[f.y];
    let c = transform * POINTS[f.z];
    let shape = array(a, b, c);
    let normal = cross(b - a, c - a);
    let diffuse = 0.52 + 0.48 * max(0.0, dot(normalize(normal + vec3(0.000001)), normalize(vec3(-1.0, 2.0, 0.8))));
    return VertexOut(
        view.clip_from_world * vec4(position + shape[vertex_id % 3u], 1.0),
        vec4(color.rgb * diffuse, color.a),
    );
}

@fragment
fn fragment(in: VertexOut) -> @location(0) vec4<f32> {
    return in.color;
}
