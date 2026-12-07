//! A small scene description (boxes and welds), translated into a nexus scene when run.
//!
//! Conventions: box sizes are full widths, positions are `[x, y, angle]`, a zero density makes
//! a body static, and gravity is -10.

use khal::backend::GpuTimestamps;
use nexus_viewer2d::NexusViewer;
use nexus2d::prelude::{NexusCapacities, NexusPipeline, NexusState, RbdCoupling};
use rapier2d::prelude::*;

pub use super::recipe::*;

/// Builds `scene` into a fresh [`NexusState`], with each body's handle and shape for rendering.
pub fn build_state(scene: &Scene) -> (NexusState, Vec<(RigidBodyHandle, SharedShape)>) {
    let n = scene.bodies.len();
    // The buffers grow from lagging readbacks: start them with room for the scene's initial
    // contacts (twice, for the bodies coming into contact later) instead of letting early steps
    // overflow.
    let (pairs, max_degree) = initial_pairs(scene);
    let mut capacities = NexusCapacities::default()
        .rbd_bodies((n as u32 + 16).max(65536))
        .rbd_collisions((2 * pairs as u32).max(4096));
    // A body's constraints all need distinct colors.
    capacities.rbd.solver_colors = (max_degree as u32 + 8).max(capacities.rbd.solver_colors);
    let mut state = NexusState::new(capacities);
    let groups = collision_groups(scene);

    let mut shapes = Vec::with_capacity(n);
    for (body, groups) in scene.bodies.iter().zip(groups) {
        let builder = if body.density > 0.0 {
            RigidBodyBuilder::dynamic()
        } else {
            RigidBodyBuilder::fixed()
        };
        let rb = builder
            .translation(body.position)
            .rotation(body.angle)
            .linvel(body.linvel)
            .angvel(body.angvel)
            .build();
        // Frictions mix as sqrt(a * b): multiplying square roots gives exactly that.
        let collider = ColliderBuilder::cuboid(body.size.x / 2.0, body.size.y / 2.0)
            .density(body.density.max(0.0))
            .friction(body.friction.sqrt())
            .friction_combine_rule(CoefficientCombineRule::Multiply)
            .collision_groups(groups)
            .build();
        let shape = collider.shared_shape().clone();
        let handle = state.insert_rigid_body(rb, collider, RbdCoupling::None);
        shapes.push((handle, shape));
    }

    for joint in &scene.joints {
        let builder = FixedJointBuilder::new()
            .local_anchor1(joint.ra)
            .local_anchor2(joint.rb);
        state.insert_impulse_joint(shapes[joint.a].0, shapes[joint.b].0, builder);
    }
    (state, shapes)
}

/// Builds `scene` into a fresh [`NexusState`] and runs it until the viewer switches demos.
pub async fn run(
    viewer: &mut NexusViewer,
    pipeline: &mut NexusPipeline,
    scene: Scene,
) -> anyhow::Result<NexusState> {
    let (mut state, shapes) = build_state(&scene);
    for (handle, shape) in &shapes {
        viewer.insert_shape(*handle, shape, Pose::IDENTITY);
    }

    let mut timestamps = GpuTimestamps::new(viewer.backend(), 2048);
    viewer.set_camera_2d(scene.camera.center, scene.camera.zoom);
    state.finalize(viewer.backend()).await?;
    state.set_rbd_gravity(viewer.backend(), GRAVITY);

    while viewer.render_frame().await {
        if viewer.simulating() {
            pipeline
                .simulate(viewer.backend(), &mut state, Some(&mut timestamps))
                .await?;
        }
        viewer.sync(&mut state, Some(&mut timestamps)).await?;
    }

    Ok(state)
}
