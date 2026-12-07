//! Wrecking Ball (4k) uses the same [wall and projectile recipe](../../../examples2d/stress_scenes/wrecking_ball.rs)
//! as the direct Nexus viewer. The [Bevy stress setup](../stress/mod.rs) creates the ECS bodies,
//! velocity components, colliders and visual meshes.

use bevy::prelude::AppExit;

use crate::stress;

const SAMPLES: [(&str, usize); 4] = [
    ("floor", 0),
    ("wrecking-projectile", 4001),
    ("brick-impact", 2001),
    ("brick-top", 3901),
];

pub(crate) fn run() -> AppExit {
    stress::run(
        "Wrecking Ball (4k)",
        stress::wrecking_ball::wrecking_ball_100x40(),
        SAMPLES,
        65_536,
        128,
    )
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn wrecking_ball_retains_stagger_and_launch() {
        let scene = stress::wrecking_ball::wrecking_ball_100x40();
        assert_eq!(scene.bodies.len(), 4_002);
        assert!(scene.joints.is_empty() && scene.ignored.is_empty());
        let [(_, floor), (_, projectile), (_, impact), (_, top)] = SAMPLES;
        assert_eq!(scene.bodies[floor].density, 0.0);
        assert_eq!(scene.bodies[projectile].size.to_array(), [6.0, 6.0]);
        assert_eq!(scene.bodies[projectile].position.to_array(), [-67.0, 10.0]);
        assert_eq!(scene.bodies[projectile].linvel.to_array(), [40.0, 0.0]);
        assert_eq!(scene.bodies[projectile].density, 20.0);
        assert_eq!(scene.bodies[impact].position.to_array(), [-50.0, 10.25]);
        assert_eq!(scene.bodies[top].position.to_array(), [-49.5, 19.75]);
    }
}
