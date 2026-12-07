//! Ragdolls on Cloth (24k) uses the upstream [cloth and seeded ragdoll recipe](../../../examples3d/stress_scenes/ragdolls_on_cloth.rs).
//! The [Bevy stress setup](../stress/mod.rs) authors ordinary bodies and entity-based spherical joints.

use bevy::prelude::AppExit;

use crate::{common, stress};

const SAMPLES: [(&str, usize); 4] = [
    ("cloth-pin-west", 1),
    ("cloth-center", 4657),
    ("ragdoll-torso", 9867),
    ("ragdoll-head", 9876),
];
const CLOTH: [(&str, usize); 4] = [
    ("cloth-pin-west", 1),
    ("cloth-pin-east", 9216),
    ("cloth-center-near", 4656),
    ("cloth-center", 4657),
];

pub(crate) fn run() -> AppExit {
    let samples = if common::option("inspect").as_deref() == Some("cloth") {
        CLOTH
    } else {
        SAMPLES
    };
    stress::run(
        "Ragdolls on Cloth (24k)",
        stress::ragdolls_on_cloth::ragdolls_on_cloth(),
        samples,
        240_000,
        128,
    )
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn stress_ragdoll_and_cloth_anchors_use_their_local_frames() {
        let scene = stress::ragdolls_on_cloth::ragdolls_on_cloth();
        assert_eq!(scene.bodies.len(), 23_617);
        assert_eq!(scene.joints.len(), 31_200);
        assert_eq!(
            scene
                .bodies
                .iter()
                .filter(|part| part.density == 0.0)
                .count(),
            5
        );
        let groups = stress::builder::collision_groups(&scene);
        for (a, b) in [(4656, 4657), (9867, 9876)] {
            let joint = scene
                .joints
                .iter()
                .find(|joint| (joint.a, joint.b) == (a, b))
                .unwrap();
            let [first, second] = [&scene.bodies[a], &scene.bodies[b]];
            let pa = first.position + first.rotation * joint.ra;
            let pb = second.position + second.rotation * joint.rb;
            assert!((pa - pb).length() < 1.0e-5);
            assert!(!groups[a].test(groups[b]));
        }
    }
}
