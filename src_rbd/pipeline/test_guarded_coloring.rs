//! Test the browser's actual guarded kernels on a native wgpu device.

use crate::dynamics::{ColoringArgs, GpuColoring};
use crate::shaders::{broad_phase::ContactPlan, dynamics::ContactLink, utils::BatchIndices};
use khal::backend::{Backend, Encoder, GpuBackend, WebGpu};
use khal::{BufferUsages, Shader};
use vortx::tensor::Tensor;

#[futures_test::test]
#[serial_test::serial]
#[ignore = "requires a WebGPU adapter"]
async fn guarded_topo_gc_matches_indirect_with_stale_hint_and_warmstart() {
    let backend = GpuBackend::WebGpu(
        WebGpu::new(Default::default(), Default::default())
            .await
            .unwrap(),
    );
    let coloring = GpuColoring::from_backend(&backend).unwrap();
    let storage = BufferUsages::STORAGE | BufferUsages::COPY_SRC;
    let indirect = BufferUsages::STORAGE | BufferUsages::INDIRECT;
    let uniform = BufferUsages::UNIFORM;
    // More contacts than the launch chosen by a zero hint (8 * 64 lanes).
    for num_groups in [0u32, 389] {
        let n = num_groups * 2;
        let counts = (0..=num_groups).map(|i| i * 2).collect::<Vec<_>>();
        let groups = (0..=num_groups).collect::<Vec<_>>();
        let ids = Tensor::vector(&backend, (0..n.max(1)).collect::<Vec<_>>(), storage).unwrap();
        let counts = Tensor::vector(&backend, counts, storage).unwrap();
        let groups = Tensor::vector(&backend, groups, storage).unwrap();
        let cards = (0..n.max(1))
            .map(|i| {
                let body = 1 + i / 2;
                ContactLink {
                    len: 1,
                    solver_body_a: body,
                    solver_body_b: 0,
                    vel_slot_a: body,
                    vel_slot_b: 0,
                    ..Default::default()
                }
            })
            .collect::<Vec<_>>();
        let links = Tensor::vector(&backend, cards, storage).unwrap();
        let plan = Tensor::scalar(
            &backend,
            ContactPlan {
                // The final half of the direct dispatch's second stride is
                // live. Include both broad and deferred slots in the extent.
                bound: n,
                pfm_base: num_groups,
                pfm_len: num_groups,
            },
            uniform,
        )
        .unwrap();
        let batch = Tensor::scalar(
            &backend,
            BatchIndices {
                deterministic: 1,
                ..Default::default()
            },
            uniform,
        )
        .unwrap();
        let grid = Tensor::scalar(&backend, [n.div_ceil(64), 1, 1], indirect).unwrap();
        let mut rands = Tensor::vector(&backend, vec![0; n.max(1) as usize], storage).unwrap();
        let mut curr_color = Tensor::scalar(&backend, 0, storage).unwrap();
        let staging = Tensor::scalar(&backend, 0, storage).unwrap();

        for budget in [2, 63, 128] {
            let mut actual = Vec::new();
            for guarded in [false, true] {
                // Model a real warm start where every slot kept the same
                // previous color. Round one must still prune conflicts.
                let mut colors =
                    Tensor::vector(&backend, vec![1; n.max(1) as usize], storage).unwrap();
                let mut colored =
                    Tensor::vector(&backend, vec![1; n.max(1) as usize], storage).unwrap();
                let mut pending =
                    Tensor::vector(&backend, vec![u32::MAX; n.max(1) as usize], storage).unwrap();
                let mut flag = Tensor::scalar(&backend, 1, storage).unwrap();
                let mut round_grid =
                    Tensor::scalar(&backend, [0, 1, 1], indirect | uniform).unwrap();
                let args = ColoringArgs {
                    contacts_len_indirect: &grid,
                    body_constraint_counts: &counts,
                    body_constraint_ids: &ids,
                    links: &links,
                    constraints_colors: &mut colors,
                    constraints_pending_colors: &mut pending,
                    constraints_rands: &mut rands,
                    curr_color: &mut curr_color,
                    uncolored: &mut flag,
                    uncolored_staging: &staging,
                    contact_plan: &plan,
                    colored: &mut colored,
                    batch_indices: &batch,
                    body_group: &groups,
                    coloring_indirect: &mut round_grid,
                };
                let mut encoder = backend.begin_encoding();
                let mut pass = encoder.begin_pass("guarded topo-gc", None);
                if guarded {
                    coloring.dispatch_topo_gc_guarded_iterations(
                        &mut pass,
                        args,
                        budget,
                        Some(0),
                        crate::utils::contact_grid::ContactGrids::browser(Some(0), Some(0), true)
                            .flat_contacts,
                    )
                } else {
                    coloring.dispatch_topo_gc_iterations(&mut pass, args, budget)
                }
                .unwrap();
                drop(pass);
                backend.submit(encoder).unwrap();
                let colors = backend.slow_read_vec(colors.buffer()).await.unwrap();
                let flag = backend.slow_read_vec(flag.buffer()).await.unwrap();
                actual.push((colors, flag));
            }
            assert_eq!(actual[0], actual[1], "contacts={n}, rounds={budget}");
            let (colors, flag) = &actual[1];
            assert_eq!(flag, &[u32::from(n == 0 || budget > 2)]);
            if n != 0 {
                assert!(colors.chunks_exact(2).all(|pair| pair == [2, 1]));
            } else {
                assert_eq!(colors, &[1], "unused slot must stay untouched");
            }
        }
    }
}
