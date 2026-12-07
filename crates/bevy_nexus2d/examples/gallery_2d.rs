//! Run the same 2D scene implementations through a shared gallery module.

mod common;
mod mpm;
#[path = "rigid/bin.rs"]
mod rigid_bin;
#[path = "rigid/shape.rs"]
mod rigid_shape;

mod stress;

mod scenes {
    pub(crate) mod balls_2d;
    pub(crate) mod box_rain_1k;
    pub(crate) mod box_rain_5k;
    pub(crate) mod box_rain_90k;
    pub(crate) mod boxes_2d;
    pub(crate) mod boxes_and_balls_2d;
    pub(crate) mod fixed_joints_2d;
    pub(crate) mod joint_lattice_100k;
    pub(crate) mod joint_lattice_262k;
    pub(crate) mod primitives_2d;
    pub(crate) mod prismatic_joints_2d;
    pub(crate) mod pyramid_100_2d;
    pub(crate) mod pyramid_200_2d;
    pub(crate) mod pyramid_2d;
    pub(crate) mod pyramid_50_2d;
    pub(crate) mod spherical_joints_2d;
    pub(crate) mod wrecking_ball_40k;
    pub(crate) mod wrecking_ball_4k;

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
        "wrecking-ball-40k" => scenes::wrecking_ball_40k::run(),
        "joint-lattice-262k" => scenes::joint_lattice_262k::run(),
        "joint-lattice-100k" => scenes::joint_lattice_100k::run(),
        "box-rain-90k" => scenes::box_rain_90k::run(),
        "box-rain-5k" => scenes::box_rain_5k::run(),
        "box-rain-1k" => scenes::box_rain_1k::run(),
        "pyramid-200-2d" => scenes::pyramid_200_2d::run(),
        "pyramid-100-2d" => scenes::pyramid_100_2d::run(),
        "pyramid-50-2d" => scenes::pyramid_50_2d::run(),
        "wrecking-ball-4k" => scenes::wrecking_ball_4k::run(),
        "balls-2d" => scenes::balls_2d::run(),
        "boxes-2d" => scenes::boxes_2d::run(),
        "boxes-and-balls-2d" => scenes::boxes_and_balls_2d::run(),
        "pyramid-2d" => scenes::pyramid_2d::run(),
        "primitives-2d" => scenes::primitives_2d::run(),
        "spherical-joints-2d" => scenes::spherical_joints_2d::run(),
        "prismatic-joints-2d" => scenes::prismatic_joints_2d::run(),
        "fixed-joints-2d" => scenes::fixed_joints_2d::run(),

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
