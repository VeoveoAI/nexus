//! Load articulated robots through Bevy's asset sources, then spawn Nexus entities.

mod loader;

use std::{
    collections::{BTreeMap, HashMap},
    sync::Arc,
};

use bevy::{
    asset::{LoadState, RecursiveDependencyLoadState, VisitAssetDependencies},
    camera::visibility::NoFrustumCulling,
    ecs::{entity::EntityHashMap, world::EntityRef},
    math::Affine3A,
    mesh::skinning::SkinnedMesh,
    prelude::*,
    world_serialization::WorldAsset,
};
use nexus_rbd3d::rapier::{
    dynamics::{MultibodyJoint, MultibodyJointHandle, RigidBody, RigidBodyHandle},
    math::{Pose, Rotation, Vector},
};
use nexus3d::state::NexusState;

use crate::{
    GenericJoint, JointAxis, NexusCollider, NexusInitialVelocity, NexusJoint, NexusJointKind,
    NexusRigidBody, fixed_input::BodyDescription,
};

/// Retarget an enabled imported robot motor on the current fixed tick.
/// Emit from [`crate::NexusFixedInput`]. Angle targets are in radians and
/// slider targets in world units, in the joint's authored frame.
#[derive(Clone, Copy, Debug, Message)]
pub struct NexusRobotMotorTarget {
    pub joint: Entity,
    pub axis: JointAxis,
    pub position: f32,
}

#[derive(Default)]
pub(crate) struct RobotMotors(EntityHashMap<(usize, MultibodyJointHandle)>);

impl RobotMotors {
    pub fn bind(&mut self, entity: Entity, env: usize, handle: MultibodyJointHandle) {
        self.0.insert(entity, (env, handle));
    }

    pub fn apply(
        &self,
        backend: &khal::backend::GpuBackend,
        scene: &mut NexusState,
        targets: &[NexusRobotMotorTarget],
    ) -> Result<(u64, u64), String> {
        if targets.is_empty() {
            return Ok((0, 0));
        }
        // Retain only the last write to each motor within the tick. Resolve
        // and validate the whole packet before sending any GPU uploads.
        let latest: HashMap<_, _> = targets
            .iter()
            .map(|target| ((target.joint, target.axis as usize), target))
            .collect();
        let mut by_env: BTreeMap<_, Vec<_>> = BTreeMap::new();
        for target in latest.into_values() {
            let &(env, handle) = self.0.get(&target.joint).ok_or_else(|| {
                format!(
                    "robot motor target references unknown joint {}",
                    target.joint
                )
            })?;
            let (body, link) = scene
                .rbd_world(env)
                .multibody_joints
                .get(handle)
                .ok_or_else(|| format!("robot joint {} has no live articulation", target.joint))?;
            let joint = &body
                .link(link)
                .ok_or("robot joint has no live link")?
                .joint
                .data;
            let current = validated_motor_position(joint, target)?;
            if current != target.position {
                by_env
                    .entry(env)
                    .or_default()
                    .push((handle, target.axis, target.position));
            }
        }
        let uploads = by_env.len() as u64;
        let mut changes = 0;
        for (env, targets) in by_env {
            changes += targets.len() as u64;
            scene
                .control_multibody_motors_env(backend, env, |world| {
                    for (handle, axis, target) in targets {
                        let (body, index) = world
                            .multibody_joints
                            .get_mut(handle)
                            .expect("validated robot motor handle");
                        body.link_mut(index)
                            .expect("validated robot link")
                            .joint
                            .data
                            .motors[axis as usize]
                            .target_pos = target;
                    }
                })
                .map_err(|error| format!("robot motor upload: {error}"))?;
        }
        Ok((changes, uploads))
    }
}

fn validated_motor_position(
    joint: &GenericJoint,
    target: &NexusRobotMotorTarget,
) -> Result<f32, String> {
    let motor = joint.motor(target.axis).ok_or_else(|| {
        format!(
            "robot joint {} has no enabled {:?} motor",
            target.joint, target.axis
        )
    })?;
    if !target.position.is_finite()
        || joint
            .limits(target.axis)
            .is_some_and(|limits| !(limits.min..=limits.max).contains(&target.position))
    {
        return Err(format!(
            "invalid robot motor target {:?} for {}",
            target.position, target.joint
        ));
    }
    Ok(motor.target_pos)
}

/// Registers the [`NexusRobot`] asset loader. Add with Bevy's asset plugins.
pub struct NexusRobotPlugin;

impl Plugin for NexusRobotPlugin {
    fn build(&self, app: &mut App) {
        app.init_asset::<NexusRobot>()
            .init_asset_loader::<loader::RobotLoader>();
        crate::physics::install_robot_presentation(app);
    }
}

/// Robot with sealed multibody topology and body-local render meshes.
#[derive(Asset, TypePath)]
pub struct NexusRobot {
    #[dependency]
    links: Vec<Link>,
    joints: Vec<Joint>,
}

#[derive(VisitAssetDependencies)]
struct Link {
    name: String,
    body: ImportedBody,
    colliders: Vec<NexusCollider>,
    #[dependency]
    visuals: Vec<VisualRef>,
}

#[derive(VisitAssetDependencies)]
struct VisualRef {
    #[dependency]
    scene: Handle<WorldAsset>,
    local: Transform,
}

#[derive(Clone, Copy, Component)]
#[component(immutable)]
#[require(NoFrustumCulling)]
pub(crate) struct RobotVisual {
    pub body: Entity,
    pub local: Transform,
}

struct RobotPrimitive {
    mesh: Mesh3d,
    material: MeshMaterial3d<StandardMaterial>,
    local: Transform,
}

impl VisualRef {
    fn primitives(&self, scenes: &Assets<WorldAsset>) -> Result<Vec<RobotPrimitive>, String> {
        let path = self
            .scene
            .path()
            .map(ToString::to_string)
            .unwrap_or_default();
        let scene = scenes
            .get(&self.scene)
            .ok_or_else(|| format!("robot visual scene {path} is not loaded"))?;
        let mut primitives = Vec::new();
        for entity in scene.world.iter_entities() {
            let Some(mesh) = entity.get::<Mesh3d>() else {
                continue;
            };
            if entity.contains::<SkinnedMesh>() {
                return Err(format!("robot GLB primitive in {path} cannot be skinned"));
            }
            let material = entity
                .get::<MeshMaterial3d<StandardMaterial>>()
                .ok_or_else(|| {
                    format!("robot GLB primitive in {path} lacks its Bevy PBR material")
                })?;
            let local = primitive_transform(&scene.world, entity, self.local)
                .map_err(|error| format!("robot GLB primitive in {path}: {error}"))?;
            primitives.push(RobotPrimitive {
                mesh: mesh.clone(),
                material: material.clone(),
                local,
            });
        }
        if primitives.is_empty() {
            return Err(format!("robot visual scene {path} has no mesh primitives"));
        }
        Ok(primitives)
    }
}

fn primitive_transform<'w>(
    world: &'w World,
    mut entity: EntityRef<'w>,
    link_local: Transform,
) -> Result<Transform, &'static str> {
    let mut mesh_local = Affine3A::IDENTITY;
    for _ in 0..world.entities().len() {
        if let Some(transform) = entity.get::<Transform>() {
            mesh_local = transform.compute_affine() * mesh_local;
        }
        let Some(parent) = entity.get::<ChildOf>() else {
            let affine = link_local.compute_affine() * mesh_local;
            let determinant = affine.matrix3.determinant();
            if !determinant.is_finite() || determinant <= 0.0 || !affine.translation.is_finite() {
                return Err("mesh transform is singular, nonfinite or mirrored");
            }
            let (scale, rotation, translation) = affine.to_scale_rotation_translation();
            let local = Transform {
                translation,
                rotation,
                scale,
            };
            if !scale.is_finite()
                || scale.min_element() <= 0.0
                || !rotation.is_normalized()
                || !local
                    .compute_affine()
                    .matrix3
                    .abs_diff_eq(affine.matrix3, 1.0e-5)
            {
                return Err("mesh transform cannot be represented without shear");
            }
            return Ok(local);
        };
        entity = world
            .get_entity(parent.parent())
            .map_err(|_| "mesh parent is missing")?;
    }
    Err("cyclic mesh hierarchy")
}

struct Joint {
    name: String,
    parent: usize,
    child: usize,
    state: ImportedJoint,
}

impl NexusRobot {
    /// Reports a failed GLB scene dependency by its asset path and loader error.
    /// Consult this after the robot's recursive dependency state fails.
    pub fn visual_load_error(&self, server: &AssetServer) -> Option<String> {
        self.links
            .iter()
            .flat_map(|link| &link.visuals)
            .find_map(|visual| {
                let error = match server.get_load_states(visual.scene.id()) {
                    Some((LoadState::Failed(error), _, _))
                    | Some((_, _, RecursiveDependencyLoadState::Failed(error))) => error,
                    _ => return None,
                };
                let path = visual.scene.path()?;
                Some(format!("{path}: {error}"))
            })
    }

    /// Spawn this asset's links, collider children and joints before the first
    /// physics tick, after its GLB scene dependencies are ready. Returns
    /// model link names paired with Bevy entity IDs.
    pub fn spawn(
        &self,
        commands: &mut Commands,
        scenes: &Assets<WorldAsset>,
    ) -> Result<Vec<(String, Entity)>, String> {
        self.spawn_with_joints(commands, scenes, |_, _| {})
    }

    /// Spawn with application-selected changes to each imported joint's motors.
    pub fn spawn_with_joints(
        &self,
        commands: &mut Commands,
        scenes: &Assets<WorldAsset>,
        mut configure: impl FnMut(&str, &mut GenericJoint),
    ) -> Result<Vec<(String, Entity)>, String> {
        let visuals = self
            .links
            .iter()
            .map(|link| {
                link.visuals
                    .iter()
                    .try_fold(Vec::new(), |mut primitives, visual| {
                        primitives.extend(visual.primitives(scenes)?);
                        Ok::<_, String>(primitives)
                    })
            })
            .collect::<Result<Vec<_>, _>>()?;
        let entities: Vec<_> = self
            .links
            .iter()
            .zip(visuals)
            .map(|(link, primitives)| {
                let body = &link.body.0;
                let mode = if body.is_dynamic() {
                    NexusRigidBody::Dynamic
                } else {
                    NexusRigidBody::Fixed
                };
                let id = commands
                    .spawn((
                        Name::new(link.name.clone()),
                        mode,
                        bevy_transform(*body.position()),
                        Visibility::default(),
                        NexusInitialVelocity {
                            linear: Vec3::from_array(body.linvel().to_array()),
                            angular: Vec3::from_array(body.angvel().to_array()),
                        },
                        link.body.clone(),
                    ))
                    .id();
                for primitive in primitives {
                    commands.spawn((
                        primitive.mesh,
                        primitive.material,
                        primitive.local,
                        ChildOf(id),
                        RobotVisual {
                            body: id,
                            local: primitive.local,
                        },
                    ));
                }
                for collider in &link.colliders {
                    commands.spawn((collider.clone(), Transform::IDENTITY, ChildOf(id)));
                }
                (link.name.clone(), id)
            })
            .collect();

        for joint in &self.joints {
            let mut imported = joint.state;
            configure(&joint.name, &mut imported.joint.data);
            commands.spawn((
                Name::new(joint.name.clone()),
                NexusJoint {
                    parent: entities[joint.parent].1,
                    child: entities[joint.child].1,
                    kind: NexusJointKind::Multibody,
                    data: imported.joint.data,
                },
                imported,
            ));
        }
        Ok(entities)
    }
}

pub(crate) fn bevy_transform(pose: Pose) -> Transform {
    Transform {
        translation: Vec3::from_array(pose.translation.to_array()),
        rotation: Quat::from_array(pose.rotation.to_array()).normalize(),
        ..Default::default()
    }
}

#[derive(Clone, Component, Debug)]
#[component(immutable)]
pub(crate) struct ImportedBody(Arc<RigidBody>);

impl ImportedBody {
    pub(crate) fn build_body(&self, desc: &BodyDescription) -> Result<RigidBody, String> {
        let transform = desc.initial_pose;
        if desc.parented
            || !transform.translation.is_finite()
            || !transform.rotation.is_normalized()
            || !desc.velocity.linear.is_finite()
            || !desc.velocity.angular.is_finite()
        {
            return Err(format!(
                "invalid initial robot link pose or velocity for {}",
                desc.entity
            ));
        }
        if self.0.is_dynamic() != (desc.body == NexusRigidBody::Dynamic) {
            return Err(format!("robot link {} changed body mode", desc.entity));
        }
        let mut body = (*self.0).clone();
        body.set_position(
            Pose::from_parts(
                Vector::from_array(transform.translation.to_array()),
                Rotation::from_array(transform.rotation.to_array()),
            ),
            false,
        );
        body.set_linvel(Vector::from_array(desc.velocity.linear.to_array()), false);
        body.set_angvel(Vector::from_array(desc.velocity.angular.to_array()), false);
        Ok(body)
    }
}

#[derive(Clone, Copy, Component, Debug)]
#[component(immutable)]
pub(crate) struct ImportedJoint {
    joint: MultibodyJoint,
    dof: Option<ImportedDof>,
    self_contacts: bool,
}

#[derive(Clone, Copy, Debug)]
struct ImportedDof {
    velocity: f32,
    damping: f32,
    armature: f32,
    friction: f32,
}

#[derive(Debug, Default)]
pub(crate) struct RobotStartup {
    pub bodies: EntityHashMap<ImportedBody>,
    pub joints: EntityHashMap<ImportedJoint>,
}

pub(crate) fn restore_joint_state(
    scene: &mut NexusState,
    joints: &[(usize, RigidBodyHandle, MultibodyJointHandle, ImportedJoint)],
) -> Result<(), String> {
    let mut roots = Vec::new();
    for &(env, child, handle, state) in joints {
        let world = scene.rbd_world_mut_untracked(env);
        let root = world
            .multibody_joints
            .rigid_body_link(child)
            .ok_or("imported robot child is missing from the assembled multibody")?
            .multibody;
        let (body, link_id) = world
            .multibody_joints
            .get_mut(handle)
            .ok_or("imported robot joint is missing from the assembled multibody")?;
        let link = body
            .link_mut(link_id)
            .ok_or("imported robot link is missing")?;
        if link.joint.ndofs() != state.joint.ndofs() {
            return Err("imported robot joint changed its degrees of freedom".into());
        }
        link.joint = state.joint;
        let i = link.assembly_id();
        if let Some(dof) = state.dof {
            body.generalized_velocity_mut()[i] = dof.velocity;
            body.damping_mut()[i] = dof.damping;
            body.armature_mut()[i] = dof.armature;
            body.frictions_mut()[i] = dof.friction;
        }
        body.set_self_contacts_enabled(state.self_contacts);
        if !roots.contains(&(env, root)) {
            roots.push((env, root));
        }
    }
    for (env, root) in roots {
        let world = scene.rbd_world_mut_untracked(env);
        let body = world
            .multibody_joints
            .get_multibody_mut(root)
            .ok_or("imported robot root is missing from the assembled multibody")?;
        body.forward_kinematics(&world.bodies, true);
        body.update_rigid_bodies(&mut world.bodies, false);
    }
    Ok(())
}

#[cfg(test)]
mod visual_tests {
    use super::*;

    #[test]
    fn robot_scene_keeps_each_material_and_composes_the_primitive_pose() {
        let mut scenes = Assets::<WorldAsset>::default();
        let mut materials = Assets::<StandardMaterial>::default();
        let a = materials.add(Color::srgb(0.2, 0.4, 0.7));
        let b = materials.add(Color::srgb(0.8, 0.5, 0.1));
        let mut meshes = Assets::<Mesh>::default();
        let mesh = Mesh3d(meshes.add(Cuboid::default()));
        let mut scene = World::new();
        let parent = scene
            .spawn(
                Transform::from_xyz(1.0, 0.0, 0.0)
                    .with_rotation(Quat::from_rotation_z(std::f32::consts::FRAC_PI_2)),
            )
            .id();
        for material in [a.clone(), b.clone()] {
            scene.spawn((
                mesh.clone(),
                MeshMaterial3d(material),
                Transform::from_xyz(2.0, 0.0, 0.0),
                ChildOf(parent),
            ));
        }
        let visual = VisualRef {
            scene: scenes.add(WorldAsset::new(scene)),
            local: Transform::from_xyz(0.0, 0.0, 3.0).with_scale(Vec3::splat(2.0)),
        };
        let primitives = visual.primitives(&scenes).unwrap();
        assert_eq!(primitives.len(), 2);
        assert_ne!(primitives[0].material.0, primitives[1].material.0);
        assert!(primitives.iter().all(|primitive| {
            (primitive.material.0 == a || primitive.material.0 == b)
                && primitive.mesh == mesh
                && primitive
                    .local
                    .translation
                    .abs_diff_eq(Vec3::new(2.0, 4.0, 3.0), 1.0e-5)
                && primitive.local.scale.abs_diff_eq(Vec3::splat(2.0), 1.0e-5)
        }));
    }

    #[test]
    fn robot_scene_refuses_shear_and_mirrored_scale() {
        let mut world = World::new();
        let parent = world
            .spawn(Transform::from_scale(Vec3::new(2.0, 1.0, 1.0)))
            .id();
        let child = world
            .spawn((
                ChildOf(parent),
                Transform::from_rotation(Quat::from_rotation_z(0.35)),
            ))
            .id();
        assert!(primitive_transform(&world, world.entity(child), Transform::IDENTITY).is_err());
        let mirrored = world
            .spawn(Transform::from_scale(Vec3::new(-1.0, 1.0, 1.0)))
            .id();
        assert!(primitive_transform(&world, world.entity(mirrored), Transform::IDENTITY).is_err());
    }
}
