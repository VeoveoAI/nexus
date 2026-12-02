// clip_from_world is the first field of Bevy 0.20.1's ViewUniform.
struct View {
    clip_from_world: mat4x4<f32>,
}

@group(0) @binding(0) var<uniform> view: View;

struct VertexOutput {
    @builtin(position) clip_position: vec4<f32>,
    @location(0) normal: vec3<f32>,
    @location(1) color: vec4<f32>,
    @location(2) local: vec3<f32>,
    @location(3) size: vec3<f32>,
}

const NORMALS = array<vec3<f32>, 6>(
    vec3(1.0, 0.0, 0.0), vec3(-1.0, 0.0, 0.0), vec3(0.0, 1.0, 0.0),
    vec3(0.0, -1.0, 0.0), vec3(0.0, 0.0, 1.0), vec3(0.0, 0.0, -1.0),
);

const TANGENTS = array<vec3<f32>, 6>(
    vec3(0.0, 1.0, 0.0), vec3(0.0, 1.0, 0.0), vec3(0.0, 0.0, 1.0),
    vec3(0.0, 0.0, 1.0), vec3(1.0, 0.0, 0.0), vec3(1.0, 0.0, 0.0),
);

const CORNERS = array<vec2<f32>, 6>(
    vec2(-0.5, -0.5), vec2(0.5, -0.5), vec2(0.5, 0.5),
    vec2(-0.5, -0.5), vec2(0.5, 0.5), vec2(-0.5, 0.5),
);

fn rotate(q: vec4<f32>, v: vec3<f32>) -> vec3<f32> {
    let t = 2.0 * cross(q.xyz, v);
    return v + q.w * t + cross(q.xyz, t);
}

@vertex
fn vertex(
    @builtin(vertex_index) vertex_index: u32,
    @location(0) position: vec4<f32>,
    @location(1) rotation: vec4<f32>,
    @location(2) size: vec4<f32>,
    @location(3) color: vec4<f32>,
) -> VertexOutput {
    let face = vertex_index / 6u;
    let uv = CORNERS[vertex_index % 6u];
    let n = NORMALS[face];
    let t = TANGENTS[face];
    let local = size.xyz * (n * 0.5 + uv.x * t + uv.y * cross(n, t));
    return VertexOutput(
        view.clip_from_world * vec4(position.xyz + rotate(rotation, local), 1.0),
        rotate(rotation, n), color, local, size.xyz,
    );
}

@fragment
fn fragment(in: VertexOutput) -> @location(0) vec4<f32> {
    let diffuse = 0.42 + 0.58 * max(0.0, dot(in.normal, normalize(vec3(-1.0, 2.0, 0.8))));
    var color = in.color.rgb * diffuse;
    if (in.size.x >= 10.0 && in.size.z >= 10.0 && in.normal.y > 0.99) {
        let grid = abs(fract(in.local.xz + 0.5) - 0.5);
        let edge = 1.0 - smoothstep(0.01, 0.045, min(grid.x, grid.y));
        color = mix(color, color + vec3(0.035, 0.050, 0.065), edge);
    }
    return vec4(color, 1.0);
}
