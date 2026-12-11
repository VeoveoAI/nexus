use super::*;
use crate::robots::RobotVisual;

#[derive(Default, Resource)]
struct ExtractedRobots(Vec<Change>);

enum Change {
    Set(Entity, RobotVisual, bool),
    Remove(Entity),
}

type RobotMeshes<'w, 's> = Query<
    'w,
    's,
    (Entity, &'static RobotVisual, &'static ViewVisibility),
    (
        With<Mesh3d>,
        Or<(
            Changed<RobotVisual>,
            Changed<Mesh3d>,
            Changed<ViewVisibility>,
        )>,
    ),
>;

struct RobotPresentation {
    pipeline: wgpu::ComputePipeline,
    assignments: Option<wgpu::Buffer>,
    binding: Option<(wgpu::Buffer, wgpu::Buffer, wgpu::BindGroup)>,
    visuals: EntityHashMap<(RobotVisual, bool)>,
    waiting_for_mesh: bool,
    live: Vec<Assignment>,
    next: Vec<Assignment>,
}

/// Installed only by NexusRobotPlugin, so ordinary mesh scenes keep their
/// existing update path and never extract an attachment list.
pub(crate) fn install_robot_presentation(app: &mut App) {
    if let Some(render_app) = app.get_sub_app_mut(RenderApp) {
        render_app
            .init_resource::<ExtractedRobots>()
            .add_systems(ExtractSchedule, extract)
            .add_systems(
                RenderGraph,
                present_robots
                    .in_set(RenderGraphSystems::Begin)
                    .after(update_sparse_buffers)
                    .before(camera_driver),
            );
    }
}

fn extract(
    visuals: Extract<RobotMeshes>,
    mut removed: Extract<RemovedComponents<RobotVisual>>,
    mut removed_meshes: Extract<RemovedComponents<Mesh3d>>,
    mut frame: ResMut<ExtractedRobots>,
) {
    frame.0.extend(
        removed
            .read()
            .chain(removed_meshes.read())
            .map(Change::Remove),
    );
    frame.0.extend(
        visuals
            .iter()
            .map(|(entity, visual, visibility)| Change::Set(entity, *visual, visibility.get())),
    );
}

fn present_robots(
    runtime: Option<Res<Runtime>>,
    presentation: MeshPresentation,
    mut frame: ResMut<ExtractedRobots>,
    status: Res<NexusPhysicsStatus>,
    mut state: Local<Option<RobotPresentation>>,
    mut context: RenderContext,
) {
    let Some(runtime) = runtime else { return };
    if (state.is_none() && frame.0.is_empty())
        || runtime.slots.in_slot.is_empty()
        || status.failed()
    {
        return;
    }
    let MeshPresentation {
        meshes,
        buffers,
        capability,
        device,
        queue,
    } = presentation;
    let (Some(meshes), Some(buffers), Some(capability)) = (meshes, buffers, capability) else {
        status.fail("Nexus robot meshes require Bevy GPU mesh preprocessing");
        return;
    };
    if !capability.is_available() {
        status.fail("Nexus robot meshes require Bevy GPU mesh preprocessing");
        return;
    }
    let Some(destination) = buffers.current_input_buffer.buffer().buffer() else {
        return;
    };
    let destination: &wgpu::Buffer = destination;
    let device = device.wgpu_device();
    let state = state.get_or_insert_with(|| RobotPresentation {
        pipeline: compute(
            device,
            "Nexus robot mesh pose assignments",
            include_str!("../mesh_input.wgsl"),
            "update_mesh_input",
        ),
        assignments: None,
        binding: None,
        visuals: EntityHashMap::default(),
        waiting_for_mesh: false,
        live: Vec::new(),
        next: Vec::new(),
    });
    let mut dirty = std::mem::take(&mut state.waiting_for_mesh);
    for change in frame.0.drain(..) {
        match change {
            Change::Set(entity, visual, visible) => {
                state.visuals.insert(entity, (visual, visible));
                dirty = true;
            }
            Change::Remove(entity) => dirty |= state.visuals.remove(&entity).is_some(),
        }
    }
    if state.visuals.is_empty() {
        return;
    }

    let count = state.visuals.len();
    let bytes = count as u64 * size_of::<Assignment>() as u64;
    let groups = (count as u64).div_ceil(64);
    let limits = device.limits();
    if bytes > u64::from(limits.max_storage_buffer_binding_size)
        || groups > u64::from(limits.max_compute_workgroups_per_dimension)
    {
        status.fail("Nexus robot mesh assignments exceed the render device limits");
        return;
    }
    if state
        .assignments
        .as_ref()
        .is_none_or(|buffer| buffer.size() != bytes)
    {
        state.assignments = Some(device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("Nexus robot link-to-primitive assignments"),
            size: bytes,
            usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        }));
        state.binding = None;
        state.live.clear();
        dirty = true;
    }
    let assignments = state.assignments.as_ref().expect("robot assignment buffer");
    if dirty {
        state.next.clear();
        for (&entity, &(visual, visible)) in &state.visuals {
            let value = if let Some(body) = runtime
                .slots
                .by_entity
                .get(&visual.body)
                .filter(|_| visible)
            {
                if let Some(mesh) = meshes.render_mesh_queue_data(MainEntity::from(entity)) {
                    match assignment(body, mesh.current_uniform_index.0, visual.local) {
                        Ok(assignment) => assignment,
                        Err(()) => {
                            status
                                .fail(format!("invalid Nexus robot visual transform for {entity}"));
                            return;
                        }
                    }
                } else {
                    state.waiting_for_mesh = true;
                    Assignment::zeroed()
                }
            } else {
                Assignment::zeroed()
            };
            state.next.push(value);
        }
        if state.next != state.live {
            queue.write_buffer(assignments, 0, bytemuck::cast_slice(&state.next));
            std::mem::swap(&mut state.live, &mut state.next);
        }
    }
    let poses = match raw(runtime
        .scene
        .rbd
        .as_ref()
        .expect("active Nexus robot")
        .body_poses()
        .buffer())
    {
        Ok(poses) => poses,
        Err(error) => {
            status.fail(error);
            return;
        }
    };
    if state
        .binding
        .as_ref()
        .is_none_or(|(old_poses, old_dst, _)| old_poses != poses || old_dst != destination)
    {
        state.binding = Some((
            poses.clone(),
            destination.clone(),
            storage_group(device, &state.pipeline, &[poses, assignments, destination]),
        ));
    }

    // Like ordinary Nexus visuals, write the native Bevy mesh inputs only
    // after Bevy's sparse scatter and before its per-view mesh processing.
    let mut pass = context
        .command_encoder()
        .begin_compute_pass(&wgpu::ComputePassDescriptor {
            label: Some("Nexus robot mesh pose update"),
            timestamp_writes: None,
        });
    pass.set_pipeline(&state.pipeline);
    pass.set_bind_group(
        0,
        &state.binding.as_ref().expect("robot mesh binding").2,
        &[],
    );
    pass.dispatch_workgroups(groups as u32, 1, 1);
}
