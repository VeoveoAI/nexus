//! Reads multibody state back on the WebGPU backend, which validates buffer usages (native
//! Metal does not). A readback from a buffer without `COPY_SRC` panics with a wgpu error.
//! Needs a GPU: `cargo test -p nexus3d --release --features rbd,mpm --test readback -- --ignored`.

use khal::backend::{GpuBackend, GpuBuffer, WebGpu};
use nexus3d::mpm::solver::{BoundaryCondition, Particle, ParticleModel};
use nexus3d::prelude::{NexusCapacities, NexusPipeline, NexusState, RbdCoupling};
use rapier3d::prelude::{ColliderBuilder, RevoluteJointBuilder, RigidBodyBuilder, Vec3};

const NUM_LINKS: usize = 4;

#[test]
#[ignore = "needs a GPU"]
fn multibody_state_reads_back_on_webgpu() {
    pollster::block_on(async {
        let backend = GpuBackend::WebGpu(WebGpu::default().await.unwrap());
        let mut state = NexusState::new(NexusCapacities::default());
        state.insert_rigid_body(
            RigidBodyBuilder::fixed().build(),
            ColliderBuilder::cuboid(40.0, 1.0, 40.0).build(),
            RbdCoupling::None,
        );
        let half = 0.4f32;
        let mut links = Vec::new();
        for l in 0..NUM_LINKS {
            let handle = state.insert_rigid_body(
                RigidBodyBuilder::dynamic()
                    .translation(Vec3::new(0.0, 8.0 - l as f32 * 2.0 * half, 0.0))
                    .build(),
                ColliderBuilder::cuboid(half, half, half).build(),
                RbdCoupling::None,
            );
            if let Some(&parent) = links.last() {
                let joint = RevoluteJointBuilder::new(Vec3::Z)
                    .local_anchor1(Vec3::new(0.0, -half, 0.0))
                    .local_anchor2(Vec3::new(0.0, half, 0.0));
                state.insert_multibody_joint(parent, handle, joint);
            }
            links.push(handle);
        }

        let mut pipeline = NexusPipeline::default();
        state.finalize(&backend).await.unwrap();
        for _ in 0..3 {
            pipeline.simulate(&backend, &mut state, None).await.unwrap();
        }

        // `dof_state`: the generalized velocities.
        let vels = state
            .multibody_joint_velocities(&backend, 0, links[0])
            .await
            .unwrap();
        // A free root (6 DoFs) and one revolute DoF per joint.
        assert_eq!(vels.len(), 6 + NUM_LINKS - 1);

        // `links_static` and `dof_state`, read by the env-reset snapshot.
        let rbd = state.rbd.as_mut().unwrap();
        let _ = rbd.snapshot(&backend).await;

        // `multibody_info`, reallocated when joint friction reserves constraint slots.
        let ndofs = (rbd.multibodies().dofs_per_batch() * rbd.multibodies().num_batches()) as usize;
        rbd.set_dof_frictionloss(&backend, &vec![0.1; ndofs]);
        let (layout, _) = rbd.multibodies().debug_cons_layout(&backend).await;
        assert!(!layout.is_empty());
    });
}

#[test]
#[ignore = "needs a GPU"]
fn particle_append_keeps_coupled_boundary_storage_and_pose() {
    pollster::block_on(async {
        let backend = GpuBackend::WebGpu(WebGpu::default().await.unwrap());
        let mut state = NexusState::new(NexusCapacities::default().mpm_particles(32));
        let origin = Vec3::new(0.25, -0.5, 0.75);
        let boundary = state.insert_rigid_body(
            RigidBodyBuilder::fixed().translation(origin).build(),
            ColliderBuilder::cuboid(2.0, 0.5, 2.0).build(),
            RbdCoupling::MpmOneWay(BoundaryCondition::separate(1.0)),
        );
        state.insert_rigid_body(
            RigidBodyBuilder::fixed()
                .translation(Vec3::new(0.0, -20.0, 0.0))
                .build(),
            ColliderBuilder::ball(0.5).build(),
            RbdCoupling::None,
        );
        let particle = |x| {
            Particle::new(
                Vec3::new(x, 1.0, 0.0),
                0.25,
                2700.0,
                ParticleModel::sand(2.0e8, 0.2),
            )
        };
        let chunk = state.add_particles(&backend, vec![particle(0.0)]).unwrap();
        state.finalize_now(&backend).unwrap();
        let GpuBuffer::WebGpu(original) = state.mpm.as_ref().unwrap().bodies.poses.buffer() else {
            panic!("expected WebGPU boundary storage");
        };
        let original = original.clone();
        let slot = state.rigid_body_gpu_index(0, boundary).unwrap() as usize;
        let mut pipeline = NexusPipeline::default();
        state.set_mpm_substeps(1);
        pipeline.simulate_step(&backend, &mut state, None).unwrap();
        let before = state.read_rigid_body_poses(&backend).await[slot];
        state
            .extend_chunk(&backend, chunk, vec![particle(1.0)])
            .unwrap();
        pipeline.simulate_step(&backend, &mut state, None).unwrap();
        let mpm = state.mpm.as_ref().unwrap();
        let GpuBuffer::WebGpu(after) = mpm.bodies.poses.buffer() else {
            panic!("expected WebGPU boundary storage");
        };
        assert_eq!(&original, after);
        assert_eq!(mpm.particles.len(), 2);
        assert_eq!(state.read_rigid_body_poses(&backend).await[slot], before);
        assert_eq!(before.translation, origin);

        assert!(state.rbd_world_mut(0).remove_body(boundary).is_some());
        state.finalize_now(&backend).unwrap();
        let mpm = state.mpm.as_ref().unwrap();
        assert_eq!(mpm.bodies.len(), 0);
        assert!(!mpm.use_cpic);
        assert_eq!(mpm.particles.len(), 2);
    });
}
