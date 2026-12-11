//! Load articulated robots through Bevy's asset sources, then spawn Nexus entities.

mod loader;

use std::{
    collections::{BTreeMap, HashMap},
    sync::Arc,
};

use bevy::{asset::VisitAssetDependencies, ecs::entity::EntityHashMap, prelude::*};
use nexus_rbd3d::rapier::{
    dynamics::{MultibodyJoint, MultibodyJointHandle, RigidBody, RigidBodyHandle},
    math::{Pose, Rotation, Vector},
};
use nexus3d::state::NexusState;

use crate::{
    GenericJoint, JointAxis, NexusCollider, NexusInitialVelocity, NexusJoint, NexusJointKind,
    NexusRigidBody, NexusVisual, fixed_input::BodyDescription,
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
    visual: Option<Handle<Mesh>>,
}

struct Joint {
    name: String,
    parent: usize,
    child: usize,
    state: ImportedJoint,
}

impl NexusRobot {
    /// Spawn this asset's links, collider children and joints before the first
    /// physics tick. Returns model link names paired with Bevy entity IDs.
    pub fn spawn(
        &self,
        commands: &mut Commands,
        material: Handle<StandardMaterial>,
    ) -> Vec<(String, Entity)> {
        self.spawn_with_joints(commands, material, |_, _| {})
    }

    /// Spawn with application-selected changes to each imported joint's motors.
    pub fn spawn_with_joints(
        &self,
        commands: &mut Commands,
        material: Handle<StandardMaterial>,
        mut configure: impl FnMut(&str, &mut GenericJoint),
    ) -> Vec<(String, Entity)> {
        let entities: Vec<_> = self
            .links
            .iter()
            .map(|link| {
                let body = &link.body.0;
                let mode = if body.is_dynamic() {
                    NexusRigidBody::Dynamic
                } else {
                    NexusRigidBody::Fixed
                };
                let mut entity = commands.spawn((
                    Name::new(link.name.clone()),
                    mode,
                    bevy_transform(*body.position()),
                    NexusInitialVelocity {
                        linear: Vec3::from_array(body.linvel().to_array()),
                        angular: Vec3::from_array(body.angvel().to_array()),
                    },
                    link.body.clone(),
                ));
                if let Some(mesh) = &link.visual {
                    entity.insert((
                        Mesh3d(mesh.clone()),
                        MeshMaterial3d(material.clone()),
                        NexusVisual::default(),
                    ));
                }
                let id = entity.id();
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
        entities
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
