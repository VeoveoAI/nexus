use std::{
    mem::{offset_of, size_of},
    sync::Mutex,
};

use bevy::{
    camera::visibility::ViewVisibility,
    core_pipeline::schedule::camera_driver,
    ecs::entity::{EntityHashMap, EntityHashSet},
    ecs::system::SystemParam,
    pbr::{MeshInputUniform, MeshUniform, RenderMeshInstances},
    prelude::*,
    render::{
        Extract, ExtractSchedule, RenderApp,
        batching::gpu_preprocessing::{BatchedInstanceBuffers, GpuPreprocessingSupport},
        render_resource::update_sparse_buffers,
        renderer::{RenderContext, RenderDevice, RenderGraph, RenderGraphSystems, RenderQueue},
        sync_world::MainEntity,
    },
};
use bytemuck::{Pod, Zeroable};

use super::{NexusPhysicsSettings, NexusPhysicsStatus, NexusVisual, Runtime, Slot};
use crate::graphics::{compute, raw, storage_group};

// Raw WGSL mirrors the prefix and stride of Bevy 0.20.1's storage record.
const _: () = assert!(size_of::<MeshInputUniform>() == 112);
const _: () = assert!(offset_of!(MeshInputUniform, world_from_local) == 0);

#[derive(Default, Resource)]
struct MeshChanges(Mutex<Vec<Entity>>);

#[derive(Default, Resource)]
struct ExtractedChanges {
    meshes: Vec<Entity>,
    visibility: Vec<(Entity, bool)>,
}

type ChangedVisibleBodies<'w, 's> =
    Query<'w, 's, (Entity, &'static ViewVisibility), (With<NexusVisual>, Changed<ViewVisibility>)>;

type MeshInputBuffers = BatchedInstanceBuffers<MeshUniform, MeshInputUniform>;

#[derive(SystemParam)]
struct MeshPresentation<'w> {
    meshes: Option<Res<'w, RenderMeshInstances>>,
    buffers: Option<Res<'w, MeshInputBuffers>>,
    capability: Option<Res<'w, GpuPreprocessingSupport>>,
    device: Res<'w, RenderDevice>,
    queue: Res<'w, RenderQueue>,
}

#[derive(Clone, Copy, PartialEq, Pod, Zeroable)]
#[repr(C)]
struct Assignment {
    slots: [u32; 4],
    offset: [f32; 4],
    rotation: [f32; 4],
    scale: [f32; 4],
}

struct Presentation {
    pipeline: wgpu::ComputePipeline,
    assignments: wgpu::Buffer,
    binding: Option<(wgpu::Buffer, wgpu::BindGroup)>,
    pending_entities: EntityHashSet,
    visibility: EntityHashMap<bool>,
    dirty_slots: Vec<u32>,
    upload: Vec<Assignment>,
}

pub(super) fn install(app: &mut App) {
    app.init_resource::<MeshChanges>()
        .add_observer(|event: On<Insert<Mesh3d>>, changes: Res<MeshChanges>| {
            changes
                .0
                .lock()
                .expect("Nexus mesh changes lock")
                .push(event.entity);
        })
        .add_observer(|event: On<Remove<Mesh3d>>, changes: Res<MeshChanges>| {
            changes
                .0
                .lock()
                .expect("Nexus mesh changes lock")
                .push(event.entity);
        });
    app.sub_app_mut(RenderApp)
        .init_resource::<ExtractedChanges>()
        .add_systems(ExtractSchedule, extract_mesh_changes)
        .add_systems(
            RenderGraph,
            present
                .in_set(RenderGraphSystems::Begin)
                .after(update_sparse_buffers)
                .before(camera_driver),
        );
}

fn extract_mesh_changes(
    changes: Extract<Res<MeshChanges>>,
    visibility: Extract<ChangedVisibleBodies>,
    mut frame: ResMut<ExtractedChanges>,
) {
    frame
        .meshes
        .append(&mut changes.0.lock().expect("Nexus mesh changes lock"));
    frame.visibility.extend(
        visibility
            .iter()
            .map(|(entity, value)| (entity, value.get())),
    );
}

fn present(
    runtime: Option<ResMut<Runtime>>,
    presentation: MeshPresentation,
    mut extracted: ResMut<ExtractedChanges>,
    settings: Res<NexusPhysicsSettings>,
    status: Res<NexusPhysicsStatus>,
    mut state: Local<Option<Presentation>>,
    mut context: RenderContext,
) {
    let Some(mut runtime) = runtime else { return };
    if status.failed() {
        return;
    }
    let MeshPresentation {
        meshes,
        buffers,
        capability,
        device,
        queue,
    } = presentation;
    let device = device.wgpu_device();
    let can_present = capability
        .as_ref()
        .is_some_and(|support| support.is_available())
        && meshes.is_some()
        && buffers.is_some();
    if !can_present {
        if runtime.changed_visual_slots.iter().any(|&i| {
            runtime
                .slots
                .in_slot
                .get(i as usize)
                .is_some_and(|e| runtime.slots.by_entity[e].visual.is_some())
        }) {
            status.fail("Nexus standard meshes require Bevy GPU mesh preprocessing");
        }
        runtime.changed_visual_slots.clear();
        runtime.retired_visual_entities.clear();
        extracted.meshes.clear();
        extracted.visibility.clear();
        return;
    }
    let meshes = meshes.as_ref().expect("mesh preprocessing");
    let Some(destination) = buffers
        .as_ref()
        .and_then(|buffers| buffers.current_input_buffer.buffer().buffer())
    else {
        // Assets can become renderable in a later frame. Keep the pending deltas.
        return;
    };
    let destination: &wgpu::Buffer = destination;
    let state = state.get_or_insert_with(|| Presentation {
        pipeline: compute(
            device,
            "Nexus transforms for Bevy mesh preprocessing",
            include_str!("mesh_input.wgsl"),
            "update_mesh_input",
        ),
        assignments: device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("Nexus body-to-Bevy mesh assignments"),
            size: u64::from(settings.body_capacity) * size_of::<Assignment>() as u64,
            usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        }),
        binding: None,
        pending_entities: EntityHashSet::default(),
        visibility: EntityHashMap::default(),
        dirty_slots: Vec::new(),
        upload: Vec::new(),
    });

    state.dirty_slots.append(&mut runtime.changed_visual_slots);
    for entity in runtime.retired_visual_entities.drain(..) {
        state.visibility.remove(&entity);
        state.pending_entities.remove(&entity);
    }
    for (entity, visible) in extracted.visibility.drain(..) {
        if let Some(body) = runtime.slots.by_entity.get(&entity) {
            state.visibility.insert(entity, visible);
            state.dirty_slots.push(body.index);
        }
    }
    state.dirty_slots.extend(
        extracted
            .meshes
            .drain(..)
            .chain(state.pending_entities.drain())
            .filter_map(|entity| runtime.slots.by_entity.get(&entity).map(|body| body.index)),
    );
    let count = runtime.slots.in_slot.len() as u32;
    state.dirty_slots.sort_unstable();
    state.dirty_slots.dedup();
    for run in state
        .dirty_slots
        .chunk_by(|left, right| *left + 1 == *right)
    {
        state.upload.clear();
        for &slot in run {
            let Some(&entity) = runtime.slots.in_slot.get(slot as usize) else {
                state.upload.push(Assignment::zeroed());
                continue;
            };
            let body = &runtime.slots.by_entity[&entity];
            let visible = state.visibility.get(&entity) != Some(&false);
            match assign(body, visible, || {
                let mesh = meshes.render_mesh_queue_data(MainEntity::from(entity));
                if mesh.is_none() {
                    state.pending_entities.insert(entity);
                }
                mesh.map(|mesh| mesh.current_uniform_index.0)
            }) {
                Ok(assignment) => state.upload.push(assignment),
                Err(()) => {
                    status.fail(format!("invalid Nexus visual transform for {entity}"));
                    return;
                }
            }
        }
        queue.write_buffer(
            &state.assignments,
            u64::from(run[0]) * size_of::<Assignment>() as u64,
            bytemuck::cast_slice(&state.upload),
        );
    }
    state.dirty_slots.clear();
    if count == 0 {
        return;
    }
    if state
        .binding
        .as_ref()
        .is_none_or(|(old, _)| old != destination)
    {
        let poses = match raw(runtime
            .scene
            .rbd
            .as_ref()
            .expect("active Nexus rigid bodies")
            .body_poses()
            .buffer())
        {
            Ok(poses) => poses,
            Err(error) => {
                status.fail(error);
                return;
            }
        };
        let binding = storage_group(
            device,
            &state.pipeline,
            &[poses, &state.assignments, destination],
        );
        state.binding = Some((destination.clone(), binding));
    }
    // Sparse uploads scatter complete mesh records in the same render graph.
    // Encoding here keeps their GPU writes before this pass and both before
    // the first mesh-preprocessing consumer. A separate queue submission from
    // this system would run before Bevy submits its pending graph buffers.
    let mut pass = context
        .command_encoder()
        .begin_compute_pass(&wgpu::ComputePassDescriptor {
            label: Some("Nexus standard mesh pose update"),
            timestamp_writes: None,
        });
    pass.set_pipeline(&state.pipeline);
    pass.set_bind_group(0, &state.binding.as_ref().expect("mesh binding").1, &[]);
    pass.dispatch_workgroups(count.div_ceil(64), 1, 1);
}

fn assign(
    body: &Slot,
    visible: bool,
    mesh_index: impl FnOnce() -> Option<u32>,
) -> Result<Assignment, ()> {
    let Some(visual) = body.visual.filter(|_| visible) else {
        return Ok(Assignment::zeroed());
    };
    let Some(mesh_index) = mesh_index() else {
        return Ok(Assignment::zeroed());
    };
    assignment(body, mesh_index, visual.0)
}

fn assignment(body: &Slot, mesh_index: u32, local: Transform) -> Result<Assignment, ()> {
    let scale = local.scale * body.scale;
    if !local.translation.is_finite()
        || !local.rotation.is_normalized()
        || !scale.is_finite()
        || scale.min_element() <= 0.0
    {
        return Err(());
    }
    Ok(Assignment {
        slots: [body.index, mesh_index, 1, 0],
        offset: local.translation.extend(0.0).to_array(),
        rotation: local.rotation.to_array(),
        scale: scale.extend(0.0).to_array(),
    })
}

#[cfg(feature = "robots")]
#[path = "visual/robot.rs"]
mod robot;
#[cfg(feature = "robots")]
pub(crate) use robot::install_robot_presentation;

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{NexusCollider, NexusRigidBody};

    #[test]
    fn hidden_body_disables_write_when_its_mesh_slot_is_reused() {
        let body = Slot {
            index: 7,
            environment: crate::NexusEnvironment(1),
            created_tick: 1,
            body: NexusRigidBody::Dynamic,
            collider: Some(NexusCollider::ball(0.5)),
            child_colliders: Vec::new(),
            visual: Some(NexusVisual::default()),
            scale: Vec3::ONE,
            velocity: default(),
            #[cfg(feature = "mpm")]
            boundary: None,
        };
        assert_eq!(
            assign(&body, true, || Some(11)).unwrap().slots,
            [7, 11, 1, 0]
        );
        let hidden = assign(&body, false, || {
            panic!("hidden mesh slot belongs to another entity")
        })
        .unwrap();
        assert_eq!(hidden.slots, [0; 4]);
        assert_eq!(
            assign(&body, true, || Some(13)).unwrap().slots,
            [7, 13, 1, 0]
        );
    }
}
