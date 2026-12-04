//! Run the same 2D scene implementations through a shared gallery module.

mod common;
mod mpm;

mod scenes {
    pub(crate) mod cantilever_beam_2d;
    pub(crate) mod cohesion_sweep;
    pub(crate) mod compound_colliders_2d;
    pub(crate) mod dam_break;
    pub(crate) mod dynamic_insertion_2d;
    pub(crate) mod elastic_cut_2d;
    pub(crate) mod elasticity;
    pub(crate) mod hourglass;
    pub(crate) mod joint_lattice;
    pub(crate) mod polyline;
    pub(crate) mod sand_2d;
    pub(crate) mod sand_emitter_2d;
    pub(crate) mod snowballs;
}

fn main() -> bevy::prelude::AppExit {
    let scene = selected_scene().expect("a 2D gallery scene name");
    match scene.as_str() {
        "dam-break" => scenes::dam_break::run(),
        "joint-lattice" => scenes::joint_lattice::run(),
        "dynamic-insertion-2d" => scenes::dynamic_insertion_2d::run(),
        "compound-colliders-2d" => scenes::compound_colliders_2d::run(),
        "polyline" => scenes::polyline::run(),
        "cantilever-beam-2d" => scenes::cantilever_beam_2d::run(),
        "sand-2d" => scenes::sand_2d::run(),
        "sand-emitter-2d" => scenes::sand_emitter_2d::run(),
        "elasticity" => scenes::elasticity::run(),
        "elastic-cut-2d" => scenes::elastic_cut_2d::run(),
        "cohesion-sweep" => scenes::cohesion_sweep::run(),
        "snowballs" => scenes::snowballs::run(),
        "hourglass" => scenes::hourglass::run(),
        _ => panic!("unknown 2D gallery scene {scene}"),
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
