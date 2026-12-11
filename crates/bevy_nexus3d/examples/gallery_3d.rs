//! Run the same 3D scene implementations through a shared gallery module.

mod common;
mod mpm;
#[path = "rigid/bin.rs"]
mod rigid_bin;
#[path = "rigid/shape.rs"]
mod rigid_shape;
mod robot;

mod stress;

mod scenes {
    pub(crate) mod balls;
    pub(crate) mod box_columns_100k;
    pub(crate) mod box_pile_32k;
    pub(crate) mod boxes;
    pub(crate) mod boxes_and_balls;
    pub(crate) mod brick_ring_110k;
    pub(crate) mod brick_ring_28k;
    pub(crate) mod brick_walls_27k;
    pub(crate) mod fixed_joints;
    pub(crate) mod jointed_drop;
    pub(crate) mod keva_tower;
    pub(crate) mod many_pyramids;
    pub(crate) mod mujoco_menagerie;
    pub(crate) mod primitives;
    pub(crate) mod pyramids_500k;
    pub(crate) mod ragdolls_on_cloth;
    pub(crate) mod revolute_joints;
    pub(crate) mod spherical_joints;
    pub(crate) mod urdf;

    pub(crate) mod box_pile;
    pub(crate) mod cantilever_beam;
    pub(crate) mod compound_colliders;
    pub(crate) mod dynamic_insertion;
    pub(crate) mod elastic_cut;
    pub(crate) mod erosion;
    pub(crate) mod heightfield;
    pub(crate) mod jelly_drop;
    pub(crate) mod joints;
    pub(crate) mod multibody_pendulum;
    pub(crate) mod prismatic_joints;
    pub(crate) mod pyramid;
    pub(crate) mod sand;
    pub(crate) mod sand_emitter;
    pub(crate) mod snow;
    pub(crate) mod trimesh;
}

fn main() -> bevy::prelude::AppExit {
    let scene = selected_scene().expect("a 3D gallery scene name");
    match scene.as_str() {
        "mujoco-menagerie" => scenes::mujoco_menagerie::run(),
        "urdf" => scenes::urdf::run(),
        "box-columns-100k" => scenes::box_columns_100k::run(),
        "jointed-drop" => scenes::jointed_drop::run(),
        "box-pile-32k" => scenes::box_pile_32k::run(),
        "pyramids-500k" => scenes::pyramids_500k::run(),
        "brick-walls-27k" => scenes::brick_walls_27k::run(),
        "brick-ring-110k" => scenes::brick_ring_110k::run(),
        "brick-ring-28k" => scenes::brick_ring_28k::run(),
        "ragdolls-on-cloth" => scenes::ragdolls_on_cloth::run(),
        "balls" => scenes::balls::run(),
        "boxes" => scenes::boxes::run(),
        "boxes-and-balls" => scenes::boxes_and_balls::run(),
        "primitives" => scenes::primitives::run(),
        "many-pyramids" => scenes::many_pyramids::run(false),
        "many-pyramids-batched" => scenes::many_pyramids::run(true),
        "keva-tower" => scenes::keva_tower::run(),
        "spherical-joints" => scenes::spherical_joints::run(),
        "fixed-joints" => scenes::fixed_joints::run(),
        "revolute-joints" => scenes::revolute_joints::run(false),
        "revolute-joints-batched" => scenes::revolute_joints::run(true),

        "dynamic-insertion" => scenes::dynamic_insertion::run(),
        "box-pile" => scenes::box_pile::run(),
        "joints" => scenes::joints::run(),
        "multibody-pendulum" => scenes::multibody_pendulum::run(),
        "prismatic-joints" => scenes::prismatic_joints::run(),
        "sand-emitter" => scenes::sand_emitter::run(),
        "compound-colliders" => scenes::compound_colliders::run(),
        "pyramid" => scenes::pyramid::run(),
        "trimesh" => scenes::trimesh::run(),
        "cantilever-beam" => scenes::cantilever_beam::run(),
        "sand" => scenes::sand::run(),
        "heightfield" => scenes::heightfield::run(),
        "elastic-cut" => scenes::elastic_cut::run(),
        "erosion" => scenes::erosion::run(),
        "snow" => scenes::snow::run(),
        "jelly-drop" => scenes::jelly_drop::run(),
        _ => panic!("unknown 3D gallery scene {scene}"),
    }
}

#[cfg(not(target_arch = "wasm32"))]
fn selected_scene() -> Option<String> {
    common::option("scene")
}

#[cfg(target_arch = "wasm32")]
fn selected_scene() -> Option<String> {
    web_sys::window()?
        .location()
        .pathname()
        .ok()?
        .rsplit('/')
        .find(|segment| !segment.is_empty() && *segment != "index.html")
        .map(str::to_owned)
}
