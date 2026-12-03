import bevy_sprite_render::mesh2d::{
    functions as mesh_functions,
    vertex_input::{Vertex, decompress_vertex},
};
@if(SRGB_OUTPUT)
import bevy_render::color_operations::linear_to_srgb;

struct Pose {
    rotation: vec2<f32>,
    translation: vec2<f32>,
}

@group(constants::MATERIAL_BIND_GROUP) @binding(0) var<uniform> color: vec4<f32>;
@group(constants::MATERIAL_BIND_GROUP) @binding(1) var<storage, read> poses: array<Pose>;

@vertex
fn vertex(input: Vertex) -> @builtin(position) vec4<f32> {
    let local = decompress_vertex(input, input.instance_index).position;
    let authored = mesh_functions::get_world_from_local(input.instance_index);
    let p = local.xy * vec2(length(authored[0].xyz), length(authored[1].xyz));
    let slot = mesh_functions::get_tag(input.instance_index);
    if (slot >= arrayLength(&poses)) {
        return vec4<f32>(2.0, 2.0, 2.0, 1.0);
    }
    let pose = poses[slot];
    let transformed = vec2(
        pose.rotation.x * p.x - pose.rotation.y * p.y,
        pose.rotation.y * p.x + pose.rotation.x * p.y,
    );
    return mesh_functions::mesh2d_position_world_to_clip(
        vec4(pose.translation + transformed, authored[3].z + local.z, 1.0)
    );
}

@fragment
fn fragment() -> @location(0) vec4<f32> {
@if(SRGB_OUTPUT)
    return vec4(linear_to_srgb(color.rgb), color.a);
@else
    return color;
}
