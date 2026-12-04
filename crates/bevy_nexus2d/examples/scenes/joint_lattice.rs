//! The upstream 64-by-64 welded lattice with its two pinned corners.

use crate::common;

use bevy::prelude::*;
use bevy_nexus2d::{
    CoefficientCombineRule, Group, InteractionGroups, InteractionTestMode, NexusCollider,
    NexusFixedJoint, NexusPhysicsSettings, NexusRigidBody, NexusVisual,
};

const SIDE: usize = 64;

pub(crate) fn run() -> AppExit {
    common::app(
        "Joint lattice (64 × 64)",
        NexusPhysicsSettings {
            body_capacity: (SIDE * SIDE) as u32,
            joint_capacity: (2 * SIDE * (SIDE - 1)) as u32,
            collision_pair_capacity: 32_004,
            gravity: Vec2::new(0.0, -10.0),
            ..default()
        },
    )
    .add_systems(Startup, setup)
    .run()
}

fn index(x: usize, y: usize) -> usize {
    x * SIDE + y
}

fn setup(
    mut commands: Commands,
    mut meshes: ResMut<Assets<Mesh>>,
    mut inspect: ResMut<common::Inspect>,
) {
    let rectangle = meshes.add(Rectangle::new(0.92, 0.92));
    let groups = collision_groups();
    let mut entities = Vec::with_capacity(SIDE * SIDE);
    for x in 0..SIDE {
        for y in 0..SIDE {
            let pinned = y == SIDE - 1 && (x == 0 || x == SIDE - 1);
            let (body, density, color) = if pinned {
                (
                    NexusRigidBody::Fixed,
                    0.0,
                    LinearRgba::new(1.0, 0.58, 0.23, 1.0),
                )
            } else {
                let stripe = (y / 8) as f32 * 0.015;
                (
                    NexusRigidBody::Dynamic,
                    1.0,
                    LinearRgba::new(0.14 + stripe, 0.43 + stripe, 0.59 + stripe, 1.0),
                )
            };
            entities.push(
                commands
                    .spawn((
                        body,
                        NexusCollider {
                            density,
                            friction: 0.5_f32.sqrt(),
                            friction_combine_rule: CoefficientCombineRule::Multiply,
                            collision_groups: groups[index(x, y)],
                            ..NexusCollider::rectangle(Vec2::splat(0.5))
                        },
                        Mesh2d(rectangle.clone()),
                        NexusVisual(color),
                        Transform::from_xyz(x as f32, y as f32, 0.0),
                    ))
                    .id(),
            );
        }
    }
    for x in 0..SIDE - 1 {
        for y in 0..SIDE {
            commands.spawn(NexusFixedJoint {
                first: entities[index(x, y)],
                second: entities[index(x + 1, y)],
                anchor_first: Vec2::X * 0.5,
                anchor_second: Vec2::X * -0.5,
            });
        }
    }
    for x in 0..SIDE {
        for y in 0..SIDE - 1 {
            commands.spawn(NexusFixedJoint {
                first: entities[index(x, y)],
                second: entities[index(x, y + 1)],
                anchor_first: Vec2::Y * 0.5,
                anchor_second: Vec2::Y * -0.5,
            });
        }
    }
    inspect.0.extend([
        ("left pin", entities[index(0, SIDE - 1)]),
        ("right pin", entities[index(SIDE - 1, SIDE - 1)]),
        ("center lower", entities[index(32, 31)]),
        ("center upper", entities[index(32, 32)]),
    ]);
    common::camera(&mut commands, Vec2::new(31.5, 30.0), 77.0);
}

// This adjacency includes welded neighbors and the two diagonal exclusions
// of every cell. The upstream two-hop round-robin masks are order-sensitive
// in body order and retained here to preserve the effective contact filters.
fn collision_groups() -> Vec<InteractionGroups> {
    const CLASSES: u32 = 31;
    let n = SIDE * SIDE;
    let mut adjacency = vec![Vec::new(); n];
    for x in 0..SIDE {
        for y in 0..SIDE {
            let first = index(x, y);
            for (dx, dy) in [(1isize, 0isize), (0, 1), (1, 1), (1, -1)] {
                let x2 = x as isize + dx;
                let y2 = y as isize + dy;
                if (0..SIDE as isize).contains(&x2) && (0..SIDE as isize).contains(&y2) {
                    let second = index(x2 as usize, y2 as usize);
                    adjacency[first].push(second);
                    adjacency[second].push(first);
                }
            }
        }
    }
    let mut classes = vec![None; n];
    let mut next = 0;
    for (i, neighbors) in adjacency.iter().enumerate() {
        let near = neighbors
            .iter()
            .filter_map(|&j| classes[j])
            .fold(0, |mask, c| mask | (1u32 << c));
        let far = neighbors
            .iter()
            .flat_map(|&j| &adjacency[j])
            .filter(|&&k| k != i)
            .filter_map(|&k| classes[k])
            .fold(0, |mask, c| mask | (1u32 << c));
        let pick = |taken: u32| {
            (0..CLASSES)
                .map(|k| (next + k) % CLASSES)
                .find(|&c| taken & (1 << c) == 0)
        };
        let color = pick(near | far).or_else(|| pick(near)).unwrap_or(next);
        classes[i] = Some(color);
        next = (color + 1) % CLASSES;
    }
    adjacency
        .iter()
        .enumerate()
        .map(|(i, neighbors)| {
            let excluded = neighbors.iter().fold(0, |mask, &j| {
                mask | (1u32 << classes[j].expect("assigned lattice class"))
            });
            InteractionGroups::new(
                Group::from_bits_retain(1u32 << classes[i].expect("assigned lattice class")),
                Group::from_bits_retain(!excluded),
                InteractionTestMode::And,
            )
        })
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn masks_exclude_welded_and_diagonal_neighbors() {
        let groups = collision_groups();
        assert_eq!(groups.len(), 4_096);
        for x in 0..SIDE - 1 {
            for y in 0..SIDE - 1 {
                let a = groups[index(x, y)];
                let b = groups[index(x + 1, y)];
                let c = groups[index(x, y + 1)];
                let d = groups[index(x + 1, y + 1)];
                assert!(!a.test(b) && !a.test(c) && !a.test(d) && !b.test(c));
            }
        }
    }
}
