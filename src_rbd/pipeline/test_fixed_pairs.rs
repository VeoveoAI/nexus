//! Fixed-pair exclusion must happen before broad-phase allocation and mesh expansion.
//! Run with `cargo test -p nexus_rbd3d test_fixed_pairs -- --ignored --nocapture`.
use crate::broad_phase::BRUTE_FORCE_MAX_COLLIDERS;
use crate::math::{Pose, Vector};
use crate::pipeline::{RbdCapacities, RbdPipeline, RbdResizePolicy, RbdState};
use crate::rapier::prelude::*;
use crate::shaders::broad_phase::CollisionPair;
use crate::shaders::dynamics::RbdSimParams;
use khal::backend::{Backend, GpuBackend};
use std::collections::BTreeSet;

fn point(x: f32, y: f32) -> Vector {
    #[cfg(feature = "dim3")]
    return Vector::new(x, y, 0.0);
    #[cfg(feature = "dim2")]
    return Vector::new(x, y);
}

async fn backend() -> GpuBackend {
    #[cfg(feature = "metal")]
    return GpuBackend::Metal(khal::backend::metal::Metal::new().unwrap());
    #[cfg(not(feature = "metal"))]
    return GpuBackend::WebGpu(khal::backend::WebGpu::default().await.unwrap());
}

async fn pairs(backend: &GpuBackend, state: &RbdState) -> BTreeSet<(u32, u32)> {
    let count: Vec<u32> = backend
        .slow_read_vec(state.collision_pairs_len_gpu().buffer())
        .await
        .unwrap();
    assert!(
        count[0] <= state.collision_pairs_capacity(),
        "pair buffer overflow"
    );
    let data: Vec<CollisionPair> = backend
        .slow_read_vec(state.collision_pairs().buffer())
        .await
        .unwrap();
    let result: BTreeSet<_> = data[..count[0] as usize]
        .iter()
        .map(|pair| (pair.colliders.x, pair.colliders.y))
        .collect();
    assert_eq!(result.len(), count[0] as usize, "duplicate pairs");
    result
}

fn capacities(batches: u32, bodies: u32) -> RbdCapacities {
    RbdCapacities {
        batches,
        body_capacity: bodies,
        collisions_capacity: 64,
        collisions_resize_policy: RbdResizePolicy::Fixed,
        solver_colors_resize_policy: RbdResizePolicy::Fixed,
        ..Default::default()
    }
}

#[futures_test::test]
#[serial_test::serial]
#[ignore = "requires a GPU"]
async fn test_fixed_pairs_preserve_moving_bodies_on_all_broad_phases() {
    let backend = backend().await;
    let pipeline = RbdPipeline::new(&backend).unwrap();
    // Parallel brute force, serial brute force, and LBVH, including batching.
    for (padding, batches) in [(0, 1), (0, 128), (BRUTE_FORCE_MAX_COLLIDERS + 1, 2)] {
        let mut bodies = RigidBodySet::new();
        let mut colliders = ColliderSet::new();
        let joints = ImpulseJointSet::new();
        #[allow(unused_mut)]
        let mut multibodies = MultibodyJointSet::new();
        let mut expected = BTreeSet::new();
        let cases = [
            (
                Some(RigidBodyBuilder::fixed()),
                Some(RigidBodyBuilder::fixed()),
                false,
            ),
            (
                Some(RigidBodyBuilder::fixed()),
                Some(RigidBodyBuilder::dynamic()),
                true,
            ),
            (
                Some(RigidBodyBuilder::fixed()),
                Some(RigidBodyBuilder::kinematic_position_based()),
                true,
            ),
            (
                Some(RigidBodyBuilder::fixed()),
                Some(RigidBodyBuilder::kinematic_velocity_based()),
                true,
            ),
            (None, Some(RigidBodyBuilder::fixed()), false),
            (None, Some(RigidBodyBuilder::dynamic()), true),
            (
                Some(RigidBodyBuilder::dynamic()),
                Some(RigidBodyBuilder::dynamic()),
                true,
            ),
        ];
        for (case, (a, b, allowed)) in cases.into_iter().enumerate() {
            let first = colliders.len() as u32;
            for (side, body) in [a, b].into_iter().enumerate() {
                let position = point(case as f32 * 4.0 + side as f32 * 0.75, 0.0);
                if let Some(body) = body {
                    let handle = bodies.insert(body.translation(position));
                    colliders.insert_with_parent(ColliderBuilder::ball(0.5), handle, &mut bodies);
                } else {
                    colliders.insert(ColliderBuilder::ball(0.5).translation(position));
                }
            }
            if allowed {
                for batch in 0..batches {
                    expected.insert((first * batches + batch, (first + 1) * batches + batch));
                }
            }
        }
        // Multiple colliders on the same moving body must still be excluded.
        let handle = bodies.insert(RigidBodyBuilder::dynamic().translation(point(40.0, 0.0)));
        for _ in 0..2 {
            colliders.insert_with_parent(ColliderBuilder::ball(0.5), handle, &mut bodies);
        }
        #[cfg(feature = "dim3")]
        {
            // Dynamic multibody links have zero inverse mass in the shared body
            // buffers, but must still collide with fixed geometry.
            let first = colliders.len() as u32;
            let fixed = bodies.insert(RigidBodyBuilder::fixed().translation(point(50.0, 0.0)));
            let child = bodies.insert(RigidBodyBuilder::dynamic().translation(point(50.75, 0.0)));
            let root = bodies.insert(RigidBodyBuilder::fixed().translation(point(50.75, 2.0)));
            colliders.insert_with_parent(ColliderBuilder::ball(0.5), fixed, &mut bodies);
            colliders.insert_with_parent(ColliderBuilder::ball(0.5), child, &mut bodies);
            multibodies
                .insert(
                    root,
                    child,
                    RevoluteJointBuilder::new(Vector::Z).local_anchor1(point(0.0, -2.0)),
                    true,
                )
                .unwrap();
            for batch in 0..batches {
                expected.insert((first * batches + batch, (first + 1) * batches + batch));
            }
        }
        for i in 0..padding {
            let handle = bodies
                .insert(RigidBodyBuilder::fixed().translation(point(100.0 + i as f32 * 3.0, 0.0)));
            colliders.insert_with_parent(ColliderBuilder::ball(0.5), handle, &mut bodies);
        }
        let params = RbdSimParams::tgs_soft();
        let envs = vec![(&bodies, &colliders, &joints, &multibodies, &params); batches as usize];
        let mut state = RbdState::from_rapier(&backend, &envs, capacities(batches, 128));
        assert_eq!(state.uses_brute_force_broad_phase(), padding == 0);
        pipeline.step(&backend, &mut state, None).unwrap();
        assert_eq!(
            pairs(&backend, &state).await,
            expected,
            "padding={padding}, batches={batches}"
        );
        let contacts: BTreeSet<_> = state
            .debug_contacts(&backend)
            .await
            .iter()
            .map(|contact| {
                let a = contact.colliders[0] * batches + contact.batch;
                let b = contact.colliders[1] * batches + contact.batch;
                (a.min(b), a.max(b))
            })
            .collect();
        assert_eq!(
            contacts, expected,
            "moving-body contact manifolds were lost"
        );
    }
}

#[futures_test::test]
#[serial_test::serial]
#[ignore = "requires a GPU"]
async fn test_fixed_pairs_survive_incremental_swap_removal_and_slot_reuse() {
    let backend = backend().await;
    let pipeline = RbdPipeline::new(&backend).unwrap();
    for batches in [1, 128] {
        let mut state = RbdState::empty(&backend, capacities(batches, 8));
        let mut fixed = vec![true, false, true, false];
        let appended: Vec<_> = fixed
            .iter()
            .enumerate()
            .map(|(i, fixed)| {
                let body = if *fixed {
                    RigidBodyBuilder::fixed()
                } else if i == 3 {
                    RigidBodyBuilder::kinematic_velocity_based()
                } else {
                    RigidBodyBuilder::dynamic()
                };
                (
                    body.translation(point(i as f32 * 0.1, 0.0)).build(),
                    ColliderBuilder::ball(0.5).build(),
                )
            })
            .collect();
        state.append_bodies(&backend, &appended).unwrap();
        for stage in 0..8 {
            match stage {
                // Move a kinematic body into a fixed slot.
                1 => {
                    state.remove_bodies(&backend, &[0]).unwrap();
                    fixed.swap_remove(0);
                }
                2 => {
                    state
                        .append_bodies(
                            &backend,
                            &[(
                                RigidBodyBuilder::fixed().build(),
                                ColliderBuilder::ball(0.5).build(),
                            )],
                        )
                        .unwrap();
                    fixed.push(true);
                }
                // Move a fixed body into a dynamic slot.
                3 => {
                    state.remove_bodies(&backend, &[1]).unwrap();
                    fixed.swap_remove(1);
                }
                4 | 6 => {
                    state
                        .append_bodies(
                            &backend,
                            &[(
                                RigidBodyBuilder::dynamic().build(),
                                ColliderBuilder::ball(0.5).build(),
                            )],
                        )
                        .unwrap();
                    fixed.push(false);
                }
                // Move a dynamic body into a fixed slot, then reuse its old slot.
                5 => {
                    state.remove_bodies(&backend, &[1]).unwrap();
                    fixed.swap_remove(1);
                }
                7 => {
                    state.remove_bodies(&backend, &[2, 0]).unwrap();
                    fixed.swap_remove(2);
                    fixed.swap_remove(0);
                }
                _ => {}
            }
            // Keep the fixture overlapping despite the preceding solver steps.
            let poses: Vec<_> = (0..fixed.len())
                .flat_map(|i| {
                    std::iter::repeat_n(
                        Pose::from_translation(point(i as f32 * 0.1, 0.0)),
                        batches as usize,
                    )
                })
                .collect();
            backend
                .write_buffer(state.body_poses.buffer_mut(), 0, &poses)
                .unwrap();
            pipeline.step(&backend, &mut state, None).unwrap();
            let mut expected = BTreeSet::new();
            for i in 0..fixed.len() {
                for j in i + 1..fixed.len() {
                    if !(fixed[i] && fixed[j]) {
                        for b in 0..batches {
                            expected.insert((i as u32 * batches + b, j as u32 * batches + b));
                        }
                    }
                }
            }
            assert_eq!(
                pairs(&backend, &state).await,
                expected,
                "stage={stage}, batches={batches}"
            );
        }
    }
}

#[cfg(feature = "dim3")]
#[futures_test::test]
#[serial_test::serial]
#[ignore = "requires a GPU"]
async fn test_fixed_mesh_pairs_do_not_expand_or_grow_capacity() {
    let backend = backend().await;
    let pipeline = RbdPipeline::new(&backend).unwrap();
    for padding in [0, BRUTE_FORCE_MAX_COLLIDERS + 1] {
        let mut bodies = RigidBodySet::new();
        let mut colliders = ColliderSet::new();
        let floor =
            bodies.insert(RigidBodyBuilder::fixed().translation(Vector::new(0.0, -0.5, 0.0)));
        colliders.insert_with_parent(ColliderBuilder::cuboid(8.0, 0.5, 8.0), floor, &mut bodies);
        // 2,048 triangles overlap the fixed floor. Only the few beneath the
        // dynamic block should enter the deferred contact work list.
        let mut vertices = Vec::new();
        let mut indices = Vec::new();
        for z in 0..=32 {
            for x in 0..=32 {
                vertices.push(Vector::new(x as f32 * 0.5 - 8.0, 0.0, z as f32 * 0.5 - 8.0));
            }
        }
        for z in 0..32 {
            for x in 0..32 {
                let a = z * 33 + x;
                indices.extend([[a, a + 33, a + 1], [a + 1, a + 33, a + 34]]);
            }
        }
        let mesh = bodies.insert(RigidBodyBuilder::fixed());
        colliders.insert_with_parent(
            ColliderBuilder::trimesh_with_flags(vertices, indices, TriMeshFlags::ORIENTED).unwrap(),
            mesh,
            &mut bodies,
        );
        let block =
            bodies.insert(RigidBodyBuilder::dynamic().translation(Vector::new(0.0, 0.199, 0.0)));
        colliders.insert_with_parent(ColliderBuilder::cuboid(0.2, 0.2, 0.2), block, &mut bodies);
        for i in 0..padding {
            let body = bodies
                .insert(RigidBodyBuilder::fixed().translation(point(100.0 + i as f32 * 3.0, 0.0)));
            colliders.insert_with_parent(ColliderBuilder::ball(0.5), body, &mut bodies);
        }
        let joints = ImpulseJointSet::new();
        let multibodies = MultibodyJointSet::new();
        let params = RbdSimParams::tgs_soft();
        let mut cap = capacities(1, 128);
        cap.collisions_resize_policy = RbdResizePolicy::Grow;
        let mut state = RbdState::from_rapier(
            &backend,
            &[(&bodies, &colliders, &joints, &multibodies, &params)],
            cap,
        );
        let initial_capacity = state.collision_pairs_capacity();
        pipeline.step(&backend, &mut state, None).unwrap();
        let broad: Vec<u32> = backend
            .slow_read_vec(state.collision_pairs_len.buffer())
            .await
            .unwrap();
        let deferred: Vec<u32> = backend
            .slow_read_vec(state.pfm_pairs_len.buffer())
            .await
            .unwrap();
        println!(
            "fixed floor + 2048-triangle mesh, padding={padding}: {} collider pairs, {} deferred pairs, capacity={initial_capacity}",
            broad[0], deferred[0]
        );
        assert_eq!(
            pairs(&backend, &state).await,
            BTreeSet::from([(0, 2), (1, 2)])
        );
        assert!(deferred[0] > 0 && deferred[0] < initial_capacity);
        for _ in 0..60 {
            pipeline.auto_resize_buffers(&backend, &mut state).unwrap();
            pipeline.step(&backend, &mut state, None).unwrap();
            backend.synchronize().unwrap();
        }
        assert_eq!(state.collision_pairs_capacity(), initial_capacity);
        let poses: Vec<Pose> = backend
            .slow_read_vec(state.body_poses().buffer())
            .await
            .unwrap();
        assert!(
            (0.18..0.22).contains(&poses[2].translation.y),
            "dynamic block lost support: {:?}",
            poses[2]
        );
    }
}

#[futures_test::test]
#[serial_test::serial]
#[ignore = "requires a GPU"]
async fn fixed_scheduling_feedback_updates_dispatches_without_resizing() {
    let backend = backend().await;
    let pipeline = RbdPipeline::new(&backend).unwrap();
    let mut bodies = RigidBodySet::new();
    let mut colliders = ColliderSet::new();
    for (body, y) in [
        (RigidBodyBuilder::fixed(), 0.0),
        (RigidBodyBuilder::dynamic(), 0.99),
    ] {
        let body = bodies.insert(body.translation(point(0.0, y)));
        colliders.insert_with_parent(ColliderBuilder::ball(0.5), body, &mut bodies);
    }
    let joints = ImpulseJointSet::new();
    let multibodies = MultibodyJointSet::new();
    let params = RbdSimParams::tgs_soft();
    let caps = RbdCapacities {
        collisions_capacity: 256,
        solver_colors: 63,
        ..capacities(1, 2)
    };
    let scheduled = RbdCapacities {
        scheduling_feedback: true,
        ..caps
    };
    let empty = RbdState::empty(&backend, scheduled);
    assert!(!empty.feedback_enabled());
    let mut fixed_bodies = RigidBodySet::new();
    let mut fixed_colliders = ColliderSet::new();
    let floor = fixed_bodies.insert(RigidBodyBuilder::fixed());
    fixed_colliders.insert_with_parent(ColliderBuilder::ball(0.5), floor, &mut fixed_bodies);
    let mut inert = RbdState::from_rapier(
        &backend,
        &[(
            &fixed_bodies,
            &fixed_colliders,
            &joints,
            &multibodies,
            &params,
        )],
        scheduled,
    );
    assert!(inert.rb_contacts_inert());
    assert!(!inert.feedback_enabled());
    pipeline.step(&backend, &mut inert, None).unwrap();
    pipeline.auto_resize_buffers(&backend, &mut inert).unwrap();
    assert!(inert.resize_readback.is_idle());
    let env = (&bodies, &colliders, &joints, &multibodies, &params);
    let mut control = RbdState::from_rapier(&backend, &[env], caps);
    pipeline.step(&backend, &mut control, None).unwrap();
    pipeline
        .auto_resize_buffers(&backend, &mut control)
        .unwrap();
    assert!(control.resize_readback.is_idle());
    assert_eq!(control.collision_pairs_len_cpu, None);
    assert!(!RbdPipeline::fused_color_dispatches(&control));

    let mut state = RbdState::from_rapier(&backend, &[env], scheduled);
    let initial_buckets = state.color_buckets_gpu().len();
    assert!(!RbdPipeline::fused_color_dispatches(&state));
    pipeline.step(&backend, &mut state, None).unwrap();
    pipeline.auto_resize_buffers(&backend, &mut state).unwrap();
    assert!(!state.resize_readback.is_idle());
    let before = state.graph_key(1);
    backend.synchronize().unwrap();
    pipeline.auto_resize_buffers(&backend, &mut state).unwrap();
    assert!(state.resize_readback.is_idle());
    assert_eq!(state.collision_pairs_len_cpu, Some(1));
    assert!(RbdPipeline::fused_color_dispatches(&state));
    assert!(state.coloring_dispatch.fuse_tail_colors);
    assert!(state.coloring_dispatch.dispatch_threads[1] > 0);
    assert_ne!(state.graph_key(1).generation, before.generation);
    assert_eq!(state.max_colors(), 63);
    assert_eq!(state.color_buckets_gpu().len(), initial_buckets);
    assert_eq!(state.collision_pairs_capacity(), caps.collisions_capacity);

    // A map from the old allocation must not republish bucket hints even if
    // two explicit palette edits restore the same numeric limit before it completes.
    pipeline.step(&backend, &mut state, None).unwrap();
    pipeline.auto_resize_buffers(&backend, &mut state).unwrap();
    assert!(!state.resize_readback.is_idle());
    state.set_max_colors(62);
    state.prepare_color_palette(&backend).unwrap();
    state.set_max_colors(63);
    state.prepare_color_palette(&backend).unwrap();
    backend.synchronize().unwrap();
    pipeline.auto_resize_buffers(&backend, &mut state).unwrap();
    assert!(state.resize_readback.is_idle());
    assert!(!state.coloring_dispatch.fuse_tail_colors);
    assert_eq!(state.coloring_dispatch.dispatch_threads, [0; 64]);

    // Rigid-body slots and pair capacity survive the scheduling changes.
    for _ in 0..12 {
        pipeline.step(&backend, &mut state, None).unwrap();
        pipeline.auto_resize_buffers(&backend, &mut state).unwrap();
    }
    let poses: Vec<Pose> = backend
        .slow_read_vec(state.body_poses().buffer())
        .await
        .unwrap();
    assert!((0.98..1.02).contains(&poses[1].translation.y));
    assert_eq!(state.collision_pairs_capacity(), caps.collisions_capacity);
    assert_eq!(state.color_buckets_gpu().len(), initial_buckets);
}

#[futures_test::test]
#[serial_test::serial]
#[ignore = "requires a GPU"]
async fn live_color_palette_updates_rebind_buckets_before_solving() {
    let backend = backend().await;
    let pipeline = RbdPipeline::new(&backend).unwrap();
    let mut bodies = RigidBodySet::new();
    let mut colliders = ColliderSet::new();
    for (body, y) in [
        (RigidBodyBuilder::fixed(), 0.0),
        (RigidBodyBuilder::dynamic(), 0.99),
    ] {
        let body = bodies.insert(body.translation(point(0.0, y)));
        colliders.insert_with_parent(ColliderBuilder::ball(0.5), body, &mut bodies);
    }
    let joints = ImpulseJointSet::new();
    let multibodies = MultibodyJointSet::new();
    let params = RbdSimParams::tgs_soft();
    let env = (&bodies, &colliders, &joints, &multibodies, &params);
    let make = |colors| {
        let mut state = RbdState::from_rapier(
            &backend,
            &[env; 2],
            RbdCapacities {
                solver_colors: colors,
                ..capacities(2, 2)
            },
        );
        state.set_deterministic(&backend, true);
        state
    };

    let mut reference = make(63);
    for _ in 0..2 {
        pipeline.step(&backend, &mut reference, None).unwrap();
    }
    let reference_poses = backend
        .slow_read_vec(reference.body_poses().buffer())
        .await
        .unwrap();
    let reference_buckets = backend
        .slow_read_vec(reference.color_buckets_gpu().buffer())
        .await
        .unwrap();
    assert_eq!(reference_buckets.len(), 132);
    assert!(
        reference_buckets[reference_buckets.len() - 3] > 0,
        "fixture must generate solved contacts"
    );

    for encoded in [false, true] {
        let mut state = make(8);
        assert_eq!(state.color_buckets_gpu().len(), 22);
        let original = state.graph_key(1);
        if encoded {
            let mut encoder = backend.begin_encoding();
            pipeline
                .step_encoded(&backend, &mut state, None, &mut encoder)
                .unwrap();
            state.set_max_colors(63);
            pipeline
                .step_encoded(&backend, &mut state, None, &mut encoder)
                .unwrap();
            backend.submit(encoder).unwrap();
        } else {
            state.set_max_colors(63);
            for _ in 0..2 {
                pipeline.step(&backend, &mut state, None).unwrap();
            }
        }
        assert_ne!(state.graph_key(1).generation, original.generation);
        let buckets = backend
            .slow_read_vec(state.color_buckets_gpu().buffer())
            .await
            .unwrap();
        assert_eq!(buckets, reference_buckets, "encoded={encoded}");
        let poses = backend
            .slow_read_vec(state.body_poses().buffer())
            .await
            .unwrap();
        assert_eq!(poses, reference_poses, "encoded={encoded}");

        let before_repeat = state.graph_key(1).generation;
        state.set_max_colors(63);
        state.prepare_color_palette(&backend).unwrap();
        assert_eq!(state.graph_key(1).generation, before_repeat);
        state.set_max_colors(8);
        pipeline.step(&backend, &mut state, None).unwrap();
        assert_eq!(state.color_buckets_gpu().len(), 22);
        assert_ne!(state.graph_key(1).generation, before_repeat);
    }
}
