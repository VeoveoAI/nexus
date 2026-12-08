//! Exercise the same storage-to-uniform hub plan and guarded kernels as WASM.

use crate::dynamics::contact_kernels::{ContactTiles, GpuHubWarmstartConstraintsGuarded};
use crate::shaders::Vector;
use crate::shaders::dynamics::contact_tiles::{TILE_LEN, tile_lane};
use crate::shaders::dynamics::coulomb_tiles::CoulombTile;
use crate::shaders::dynamics::{
    ContactLink, GpuHubAverageGuarded, GpuHubPlan, GpuHubScatterGuarded, GpuHubSplitConstraints,
    HubCounts, TwoBodyConstraint, Velocity, hub_direct_workgroups,
};
use khal::BufferUsages;
use khal::backend::{Backend, DispatchGrid, Encoder, GpuBackend, WebGpu};
use vortx::tensor::Tensor;

#[futures_test::test]
#[serial_test::serial]
#[ignore = "requires a WebGPU adapter"]
async fn guarded_hubs_keep_live_warmstart_and_skip_unallocated_tail() {
    let gpu = GpuBackend::WebGpu(WebGpu::default().await.unwrap());
    let shaders = &crate::SPIRV_DIR;
    let make_plan = GpuHubPlan::from_dir(&gpu, shaders).unwrap();
    let split = GpuHubSplitConstraints::from_dir(&gpu, shaders).unwrap();
    let scatter = GpuHubScatterGuarded::from_dir(&gpu, shaders).unwrap();
    let warmstart = GpuHubWarmstartConstraintsGuarded::from_dir(&gpu, shaders).unwrap();
    let average = GpuHubAverageGuarded::from_dir(&gpu, shaders).unwrap();
    let storage = BufferUsages::STORAGE | BufferUsages::COPY_SRC;
    let pool = 1100;
    let requests_per_hub = 33;
    for (live_hubs, rejected) in [(0, 0), (1, 0), (32, 0), (32, 50), (0, 1200)] {
        let live_slots = live_hubs * requests_per_hub;
        let base = live_hubs + 1; // One separate fixed endpoint.
        let last_slot = live_slots.max(1);
        let gpu_counts = Tensor::scalar(
            &gpu,
            HubCounts {
                hubs: live_hubs,
                slots: live_slots + rejected,
                base,
                pool,
            },
            storage,
        )
        .unwrap();
        let mut plan =
            Tensor::scalar(&gpu, HubCounts::default(), storage | BufferUsages::UNIFORM).unwrap();
        // The hub-list append order need not match the allocation order.
        let mut bodies = (0..live_hubs).rev().collect::<Vec<_>>();
        bodies.resize(live_hubs.max(1) as usize, u32::MAX);
        let list = Tensor::vector(&gpu, bodies, storage).unwrap();
        let mut first_slots = (0..live_hubs)
            .map(|i| i * requests_per_hub)
            .collect::<Vec<_>>();
        first_slots.push(u32::MAX);
        let first = Tensor::vector(&gpu, first_slots, storage).unwrap();
        let mut cumulative = (1..=live_hubs)
            .map(|i| i * requests_per_hub)
            .collect::<Vec<_>>();
        cumulative.push(live_slots);
        let counts = Tensor::vector(&gpu, cumulative, storage).unwrap();
        let ids = Tensor::vector(&gpu, (0..last_slot).collect::<Vec<_>>(), storage).unwrap();
        let links = (0..last_slot)
            .map(|slot| ContactLink {
                len: 1,
                solver_body_a: slot / requests_per_hub,
                solver_body_b: live_hubs,
                ..Default::default()
            })
            .collect::<Vec<_>>();
        let mut links = Tensor::vector(&gpu, links, storage).unwrap();

        // Simulate a reuse after an earlier step wrote every pooled slot.
        // Both tables carry in-bounds but deliberately wrong stale entries.
        let stale = vec![0u32; pool as usize];
        let mut slot_bodies = Tensor::vector(&gpu, &stale, storage).unwrap();
        let mut slot_constraints = Tensor::vector(&gpu, &stale, storage).unwrap();
        let stale_velocity = Velocity {
            linear: Vector::splat(-23.0),
            ..Default::default()
        };
        let mut input_velocities = (0..base)
            .map(|body| Velocity {
                linear: Vector::splat(body as f32),
                ..Default::default()
            })
            .collect::<Vec<_>>();
        input_velocities.resize((base + pool) as usize, stale_velocity);
        let mut velocities = Tensor::vector(&gpu, &input_velocities, storage).unwrap();

        let mut tiles = vec![CoulombTile::default(); (last_slot as usize).div_ceil(TILE_LEN)];
        for slot in 0..live_slots {
            let mut constraint = TwoBodyConstraint {
                len: 1,
                dir_a: Vector::X,
                im_a: Vector::ONE,
                solver_body_a: slot / requests_per_hub,
                solver_body_b: live_hubs,
                vel_slot_a: base + slot,
                vel_slot_b: live_hubs,
                ..Default::default()
            };
            #[cfg(feature = "dim3")]
            {
                constraint.tangent_a = Vector::Y;
            }
            constraint.points[0].normal_impulse = 2.0;
            let (tile, lane) = tile_lane(slot as usize);
            tiles[tile].write_constraint(lane, &constraint);
        }
        let tiles = ContactTiles::Coulomb(Tensor::vector(&gpu, tiles, storage).unwrap());

        let grid = || DispatchGrid::Grid([hub_direct_workgroups(pool), 1, 1]);
        let mut encoder = gpu.begin_encoding();
        let mut pass = encoder.begin_pass("guarded hubs", None);
        make_plan
            .call(
                &mut pass,
                1u32,
                &gpu_counts,
                &list,
                &first,
                &counts,
                &mut plan,
            )
            .unwrap();
        split
            .call(
                &mut pass,
                grid(),
                &counts,
                &ids,
                &first,
                &mut links,
                &mut slot_bodies,
                &mut slot_constraints,
                &gpu_counts,
                &list,
            )
            .unwrap();
        scatter
            .call(&mut pass, grid(), &mut velocities, &slot_bodies, &plan)
            .unwrap();
        warmstart
            .call(
                &mut pass,
                grid(),
                &mut velocities,
                &tiles,
                &slot_constraints,
                &plan,
                &ids,
            )
            .unwrap();
        average
            .call(
                &mut pass,
                grid(),
                &mut velocities,
                &list,
                &first,
                &counts,
                &plan,
            )
            .unwrap();
        drop(pass);
        gpu.submit(encoder).unwrap();

        let plan = gpu.slow_read_vec(plan.buffer()).await.unwrap();
        assert_eq!(
            plan,
            [HubCounts {
                hubs: live_hubs,
                slots: live_slots,
                base,
                pool
            }]
        );
        let result = gpu.slow_read_vec(velocities.buffer()).await.unwrap();
        let split_links = gpu.slow_read_vec(links.buffer()).await.unwrap();
        for (slot, link) in split_links.iter().enumerate().take(live_slots as usize) {
            let body = slot as u32 / requests_per_hub;
            assert_eq!(link.vel_slot_a, base + slot as u32);
            assert_eq!(link.mass_scale_a, requests_per_hub as f32);
            let expected = Vector::splat(body as f32) + Vector::X * 2.0;
            assert_eq!(result[base as usize + slot].linear, expected);
            assert!((result[body as usize].linear - expected).length() < 0.00001);
        }
        assert_eq!(
            result[live_hubs as usize],
            input_velocities[live_hubs as usize]
        );
        assert!(
            result[(base + live_slots) as usize..]
                .iter()
                .all(|vel| *vel == stale_velocity)
        );
    }
}
