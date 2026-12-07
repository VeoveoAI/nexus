//! A small scene description (boxes, spheres and ball joints), translated into a nexus scene
//! when run.
//!
//! Conventions: Z is up, box sizes are full widths, a zero density makes a body static, and
//! gravity is -10.

use khal::backend::GpuTimestamps;
use nexus_viewer3d::NexusViewer;
use nexus3d::prelude::{NexusCapacities, NexusPipeline, NexusState, RbdCoupling};
use rapier3d::prelude::*;

pub use super::recipe::*;

/// A body's render shape and optional color, as built by [`build_state`].
pub struct RenderShape {
    pub handle: RigidBodyHandle,
    pub shape: SharedShape,
    pub color: Option<Vec4>,
}

/// Builds `scene` into a fresh [`NexusState`], returning the render shape of each body.
pub fn build_state(scene: &Scene) -> (NexusState, Vec<RenderShape>) {
    let n = scene.bodies.len();
    // The buffers grow from lagging readbacks: start them with room for the scene's initial
    // contacts (twice, for the debris of an impact) instead of letting early steps overflow.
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
            .can_sleep(false)
            .pose(Pose::from_parts(body.position, body.rotation))
            .linvel(body.linvel)
            .angvel(body.angvel)
            .build();
        let collider = match body.radius {
            Some(r) => ColliderBuilder::ball(r),
            None => {
                ColliderBuilder::cuboid(body.size.x / 2.0, body.size.y / 2.0, body.size.z / 2.0)
            }
        };
        // Frictions mix as sqrt(a * b): multiplying square roots gives exactly that.
        let collider = collider
            .density(body.density.max(0.0))
            .friction(body.friction.sqrt())
            .friction_combine_rule(CoefficientCombineRule::Multiply)
            .collision_groups(groups)
            .build();
        let shape = collider.shared_shape().clone();
        let handle = state.insert_rigid_body(rb, collider, RbdCoupling::None);
        shapes.push(RenderShape {
            handle,
            shape,
            color: body.color,
        });
    }

    for joint in &scene.joints {
        let builder = SphericalJointBuilder::new()
            .local_anchor1(joint.ra)
            .local_anchor2(joint.rb);
        state.insert_impulse_joint(shapes[joint.a].handle, shapes[joint.b].handle, builder);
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
    for s in &shapes {
        match s.color {
            Some(color) => {
                viewer.insert_shape_with_color(s.handle, &s.shape, Pose::IDENTITY, color)
            }
            None => viewer.insert_shape(s.handle, &s.shape, Pose::IDENTITY),
        }
    }

    let mut timestamps = GpuTimestamps::new(viewer.backend(), 2048);
    viewer
        .scene3d_mut()
        .add_directional_light(glamx::Vec3::new(1.0, 2.0, -3.0));
    viewer.set_up_axis(Vector::Z);
    viewer.set_camera(scene.camera.eye(), scene.camera.target);

    let result = simulate(viewer, pipeline, &mut state, &mut timestamps).await;
    // The other demos are Y-up.
    viewer.set_up_axis(Vector::Y);
    result.map(|_| state)
}

async fn simulate(
    viewer: &mut NexusViewer,
    pipeline: &mut NexusPipeline,
    state: &mut NexusState,
    timestamps: &mut GpuTimestamps,
) -> anyhow::Result<()> {
    state.finalize(viewer.backend()).await?;
    state.set_rbd_gravity(viewer.backend(), GRAVITY);

    while viewer.render_frame().await {
        if viewer.simulating() {
            pipeline
                .simulate(viewer.backend(), state, Some(timestamps))
                .await?;
        }
        viewer.sync(state, Some(timestamps)).await?;
    }

    Ok(())
}
