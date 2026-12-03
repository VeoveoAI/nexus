struct View {
    clip_from_world: mat4x4<f32>,
}
@group(0) @binding(0) var<uniform> view: View;

struct Output {
    @builtin(position) clip: vec4<f32>,
    @location(0) color: vec4<f32>,
}

const QUAD = array<vec2<f32>, 6>(
    vec2(-0.5, -0.5), vec2(0.5, -0.5), vec2(0.5, 0.5),
    vec2(-0.5, -0.5), vec2(0.5, 0.5), vec2(-0.5, 0.5),
);

@vertex
fn vertex(
    @builtin(vertex_index) i: u32,
    @location(0) position: vec2<f32>,
    @location(1) deformation: vec4<f32>,
    @location(2) color: vec4<f32>,
) -> Output {
    let model = mat2x2(deformation.xy, deformation.zw);
    let xy = position + model * QUAD[i];
    return Output(view.clip_from_world * vec4(xy, -0.1, 1.0), color);
}

@fragment
fn fragment(input: Output) -> @location(0) vec4<f32> {
    return input.color;
}
