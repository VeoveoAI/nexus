//! The upstream 30 × 30 × 70 drop bin from `rbd_boxes3.rs`.
//! The shared Bevy setup is in [rigid/bin.rs](../rigid/bin.rs).

use bevy::prelude::*;
use bevy_nexus3d::{FrictionModel, NexusPhysicsSettings};

use crate::rigid_bin::{self, Bin, BodyShape};

pub(crate) fn run() -> AppExit {
    rigid_bin::run(
        "Boxes",
        Bin {
            width: 30,
            layers: 70,
            half_width: 45.0,
            wall_height: 12.0,
            walls_first: false,
            settings: || NexusPhysicsSettings {
                body_capacity: 63_005,
                friction_model: FrictionModel::Simplified,
                collision_pair_capacity: 1_000_000,
                observe_body_bounds: true,
                ..default()
            },
            shapes: |meshes, materials| vec![BodyShape::cube(meshes, materials)],
            spawn: |j, i, k| {
                let x = i as f32 * 1.1 + j as f32 * 0.01;
                let y = j as f32 * 1.1 + 0.6;
                let z = k as f32 * 1.1 + j as f32 * 0.01;
                Some((Vec3::new(x, y, z), 0))
            },
            probes: [
                (0, 0, 0, "box-bottom"),
                (1, 1, 0, "box-second"),
                (34, 0, 0, "box-middle"),
                (69, 0, 0, "box-top"),
            ],
        },
    )
}
