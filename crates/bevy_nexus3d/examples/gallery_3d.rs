//! Run the same 3D scene implementations through a shared gallery module.

mod common;
mod mpm;

mod scenes {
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
