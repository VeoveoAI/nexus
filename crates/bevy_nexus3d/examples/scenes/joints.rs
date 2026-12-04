//! The upstream 3D joints scene, including open chains and mixed joint grids.

use crate::common;
#[path = "joints/contact_capacity.rs"]
mod contact_capacity;

use std::{collections::HashMap, f32::consts::FRAC_PI_2};

use bevy::prelude::*;
use bevy_nexus3d::{
    FixedJointBuilder, FrictionModel, GenericJoint, JointAxis, MotorModel, NexusCollider,
    NexusColliderShape, NexusInitialVelocity, NexusJoint, NexusJointKind, NexusPhysicsSettings,
    NexusPhysicsStatus, NexusRigidBody, NexusVisual, PrismaticJointBuilder, RevoluteJointBuilder,
    SphericalJointBuilder,
};

pub(crate) fn run() -> AppExit {
    if let Some(slots) = common::option("multibody-contact-capacity") {
        return contact_capacity::run(
            slots
                .parse()
                .expect("multibody contact slots must be a u32"),
        );
    }
    common::app(
        "Joints (multibody)",
        NexusPhysicsSettings {
            body_capacity: 224,
            friction_model: FrictionModel::Simplified,
            ..default()
        },
    )
    .add_systems(Startup, setup)
    .run()
}

struct Assembly<'a, 'w, 's> {
    commands: &'a mut Commands<'w, 's>,
    meshes: &'a mut Assets<Mesh>,
    cube: Handle<Mesh>,
    sphere: Handle<Mesh>,
    capsules: HashMap<(u32, u32), Handle<Mesh>>,
    fixed: Handle<StandardMaterial>,
    links: [Handle<StandardMaterial>; 3],
    color: usize,
}

impl Assembly<'_, '_, '_> {
    fn capsule_mesh(&mut self, half: f32, radius: f32) -> Handle<Mesh> {
        self.capsules
            .entry((half.to_bits(), radius.to_bits()))
            .or_insert_with(|| self.meshes.add(Capsule3d::new(radius, half * 2.0)))
            .clone()
    }

    fn body(&mut self, pos: Vec3, fixed: bool, collider: NexusCollider) -> Entity {
        self.moving_body(pos, fixed, collider, Vec3::ZERO)
    }

    fn moving_body(
        &mut self,
        pos: Vec3,
        fixed: bool,
        collider: NexusCollider,
        velocity: Vec3,
    ) -> Entity {
        let (mesh, scale, rotation) = match collider.shape {
            NexusColliderShape::Cuboid { half_extents } => {
                (self.cube.clone(), half_extents * 2.0, Quat::IDENTITY)
            }
            NexusColliderShape::Ball { radius } => {
                (self.sphere.clone(), Vec3::splat(radius), Quat::IDENTITY)
            }
            NexusColliderShape::CapsuleY {
                half_height,
                radius,
            } => (
                self.capsule_mesh(half_height, radius),
                Vec3::ONE,
                Quat::IDENTITY,
            ),
            NexusColliderShape::CapsuleZ {
                half_height,
                radius,
            } => (
                self.capsule_mesh(half_height, radius),
                Vec3::ONE,
                Quat::from_rotation_x(FRAC_PI_2),
            ),
            NexusColliderShape::Shared(_) => unreachable!("joint fixture uses inline primitives"),
        };
        let (body, material) = if fixed {
            (NexusRigidBody::Fixed, self.fixed.clone())
        } else {
            (NexusRigidBody::Dynamic, self.links[self.color].clone())
        };
        self.commands
            .spawn((
                body,
                collider,
                Transform::from_translation(pos).with_scale(scale),
                NexusInitialVelocity {
                    linear: velocity,
                    ..default()
                },
                NexusVisual(Transform::from_rotation(rotation)),
                Mesh3d(mesh),
                MeshMaterial3d(material),
            ))
            .id()
    }

    fn cube(&mut self, pos: Vec3, fixed: bool, half: f32) -> Entity {
        self.body(pos, fixed, NexusCollider::cuboid(Vec3::splat(half)))
    }

    fn joint(&mut self, parent: Entity, child: Entity, data: impl Into<GenericJoint>) {
        self.link(parent, child, data, NexusJointKind::Multibody);
    }

    fn link(
        &mut self,
        parent: Entity,
        child: Entity,
        data: impl Into<GenericJoint>,
        kind: NexusJointKind,
    ) {
        self.commands.spawn(NexusJoint {
            parent,
            child,
            kind,
            data: data.into(),
        });
    }

    fn prismatic(&mut self, origin: Vec3, actuated: bool) -> [Entity; 2] {
        let base = self.cube(origin, true, 0.4);
        let mut parent = base;
        let mut first = base;
        let shift = Vec3::Z * 2.0;
        for i in 0..4 {
            let child = self.cube(origin + shift * (i + 1) as f32, false, 0.4);
            if i == 0 {
                first = child;
            }
            let axis = Vec3::new(if i % 2 == 0 { 1.0 } else { -1.0 }, 1.0, 0.0).normalize();
            let builder = PrismaticJointBuilder::new(axis);
            if actuated {
                let mut joint = builder.local_anchor1(shift).build();
                match i {
                    0 => {
                        joint
                            .set_motor_velocity(2.0, 1.0e5)
                            .set_limits([-2.0, 5.0])
                            .set_motor_max_force(100.0);
                    }
                    1 => {
                        joint
                            .set_limits([-f32::MAX, 5.0])
                            .set_motor_velocity(6.0, 1.0e3)
                            .set_motor_max_force(100.0);
                    }
                    _ => {
                        joint
                            .set_motor_position(2.0, 1.0e3, 1.0e2)
                            .set_motor_max_force(60.0);
                    }
                }
                self.joint(parent, child, joint);
            } else {
                self.joint(
                    parent,
                    child,
                    builder.local_anchor2(-shift).limits([-2.0, 2.0]),
                );
            }
            parent = child;
        }
        [base, first]
    }

    fn revolute(&mut self, origin: Vec3) {
        let mut parent = self.cube(origin, true, 0.4);
        let x = Vec3::X * 2.0;
        let z = Vec3::Z * 2.0;
        for i in 0..3 {
            let corner = origin + z * (2 * i + 1) as f32;
            for (pos, axis, anchor) in [
                (corner, Vec3::Z, -z),
                (corner + x, Vec3::X, -x),
                (corner + x + z, Vec3::Z, -z),
                (corner + z, Vec3::X, x),
            ] {
                let child = self.cube(pos, false, 0.4);
                self.joint(
                    parent,
                    child,
                    RevoluteJointBuilder::new(axis).local_anchor2(anchor),
                );
                parent = child;
            }
        }
    }

    fn limited_revolute(&mut self, origin: Vec3) -> [Entity; 3] {
        let shift = Vec3::Z * 6.0;
        let base = self.cube(origin, true, 0.1);
        let platform = NexusCollider::cuboid(Vec3::new(4.0, 0.2, 2.0));
        let first = self.body(origin + shift, false, platform.clone());
        let second = self.body(origin + 2.0 * shift, false, platform);
        self.joint(
            base,
            first,
            RevoluteJointBuilder::new(Vec3::Z)
                .local_anchor1(shift)
                .limits([-0.2, 0.2]),
        );
        self.joint(
            first,
            second,
            RevoluteJointBuilder::new(Vec3::Z)
                .local_anchor2(-shift)
                .limits([-0.2, 0.2]),
        );
        let falling = NexusCollider {
            friction: 1.0,
            ..NexusCollider::cuboid(Vec3::splat(0.6))
        };
        self.body(
            origin + shift + Vec3::new(-2.0, 4.0, 0.0),
            false,
            falling.clone(),
        );
        self.body(
            origin + 2.0 * shift + Vec3::new(2.0, 16.0, 0.0),
            false,
            falling,
        );
        [base, first, second]
    }

    fn fixed_grid(&mut self, origin: Vec3) {
        let mut rows = [[Entity::PLACEHOLDER; 10]; 10];
        for i in 0..10 {
            for k in 0..10 {
                let fixed = i == 0 && ((k % 4 == 0 && k != 8) || k == 9);
                let child = self.body(
                    origin + Vec3::new(k as f32, 0.0, i as f32),
                    fixed,
                    NexusCollider::ball(0.4),
                );
                rows[i][k] = child;
                if i > 0 {
                    self.joint(
                        rows[i - 1][k],
                        child,
                        FixedJointBuilder::new().local_anchor2(-Vec3::Z),
                    );
                }
                if k > 0 {
                    self.link(
                        rows[i][k - 1],
                        child,
                        FixedJointBuilder::new().local_anchor2(-Vec3::X),
                        NexusJointKind::Impulse,
                    );
                }
            }
        }
    }

    fn spherical_grid(&mut self) {
        let mut columns = [[Entity::PLACEHOLDER; 9]; 9];
        let capsule = NexusCollider::capsule_z(0.5, 0.4);
        for k in 0..9 {
            for i in 0..9 {
                let pinned = i == 0 && (k % 4 == 0 || k == 8);
                let child = self.body(
                    Vec3::new(k as f32, 0.0, i as f32 * 2.0),
                    pinned,
                    capsule.clone(),
                );
                columns[k][i] = child;
                if i > 0 {
                    self.joint(
                        columns[k][i - 1],
                        child,
                        SphericalJointBuilder::new().local_anchor2(Vec3::Z * -2.0),
                    );
                }
                if k > 0 {
                    self.link(
                        columns[k - 1][i],
                        child,
                        SphericalJointBuilder::new().local_anchor2(-Vec3::X),
                        NexusJointKind::Impulse,
                    );
                }
            }
        }
    }

    fn actuated_revolute(&mut self, origin: Vec3) {
        let mut parent = Entity::PLACEHOLDER;
        for i in 0..6 {
            let y = if i == 0 { 0.0 } else { -2.0 };
            let half = Vec3::new(0.8, 2.4 / (i + 1) as f32, 0.4);
            let child = self.body(
                origin + Vec3::new(0.0, y, 2.0 * i as f32),
                i == 0,
                NexusCollider::cuboid(half),
            );
            if i != 0 {
                let mut joint = RevoluteJointBuilder::new(Vec3::Z)
                    .local_anchor2(Vec3::Z * -2.0)
                    .motor_model(MotorModel::AccelerationBased);
                if i == 1 {
                    joint = joint
                        .local_anchor2(Vec3::new(0.0, 2.0, -2.0))
                        .motor_velocity(-2.0, 1000.0);
                } else if i % 3 == 1 {
                    joint = joint.motor_velocity(-20.0, 100.0);
                } else if i == 5 {
                    joint = joint.motor_position(FRAC_PI_2, 200.0, 100.0);
                }
                self.joint(parent, child, joint);
            }
            parent = child;
        }
    }

    fn actuated_spherical(&mut self, origin: Vec3) {
        let mut parent = Entity::PLACEHOLDER;
        for i in 0..3 {
            let child = self.body(
                origin + Vec3::Z * (2 * i) as f32,
                i == 0,
                NexusCollider::capsule_y(0.8 / (i + 1) as f32, 0.4),
            );
            if i != 0 {
                let joint = SphericalJointBuilder::new().local_anchor1(Vec3::Z * 2.0);
                if i == 1 {
                    self.joint(
                        parent,
                        child,
                        joint
                            .motor_velocity(JointAxis::AngX, 0.0, 0.1)
                            .motor_velocity(JointAxis::AngY, 0.5, 0.1)
                            .motor_velocity(JointAxis::AngZ, -2.0, 0.1),
                    );
                } else {
                    self.joint(
                        parent,
                        child,
                        joint
                            .motor_position(JointAxis::AngX, 0.0, 0.2, 1.0)
                            .motor_position(JointAxis::AngY, 1.0, 0.2, 1.0)
                            .motor_position(JointAxis::AngZ, FRAC_PI_2, 0.2, 1.0),
                    );
                }
            }
            parent = child;
        }
    }

    fn limited_spherical(&mut self, origin: Vec3) -> [Entity; 2] {
        let shift = Vec3::Z * 3.0;
        let base = self.cube(origin, true, 0.1);
        let first = self.moving_body(
            origin + shift,
            false,
            NexusCollider::cuboid(Vec3::ONE),
            Vec3::new(20.0, 20.0, 0.0),
        );
        let second = self.cube(origin + 2.0 * shift, false, 1.0);
        for (parent, child, range) in [(base, first, 0.2), (first, second, 0.3)] {
            self.joint(
                parent,
                child,
                SphericalJointBuilder::new()
                    .local_anchor2(-shift)
                    .limits(JointAxis::LinX, [-range, range])
                    .limits(JointAxis::LinY, [-range, range]),
            );
        }
        [base, first]
    }
}

fn setup(
    mut commands: Commands,
    mut meshes: ResMut<Assets<Mesh>>,
    mut materials: ResMut<Assets<StandardMaterial>>,
    mut inspect: ResMut<common::Inspect>,
    status: Res<NexusPhysicsStatus>,
) {
    let cube = meshes.add(Cuboid::default());
    let sphere = meshes.add(Sphere::new(1.0).mesh().ico(2).expect("unit sphere"));
    let mut scene = Assembly {
        commands: &mut commands,
        meshes: &mut meshes,
        cube,
        sphere,
        color: 0,
        capsules: HashMap::new(),
        fixed: materials.add(Color::srgb(0.48, 0.53, 0.59)),
        links: [
            Color::srgb(0.25, 0.62, 0.82),
            Color::srgb(0.90, 0.49, 0.21),
            Color::srgb(0.19, 0.67, 0.55),
        ]
        .map(|color| materials.add(color)),
    };
    scene.prismatic(Vec3::new(20.0, 5.0, 0.0), false);
    let sliders = scene.prismatic(Vec3::new(25.0, 5.0, 0.0), true);
    scene.revolute(Vec3::new(20.0, 0.0, 0.0));
    let revolute = scene.limited_revolute(Vec3::new(34.0, 0.0, 0.0));
    scene.color = 1;
    scene.fixed_grid(Vec3::new(0.0, 10.0, 0.0));
    scene.actuated_revolute(Vec3::new(20.0, 10.0, 0.0));
    scene.actuated_spherical(Vec3::new(13.0, 10.0, 0.0));
    scene.color = 2;
    scene.spherical_grid();
    let limited = scene.limited_spherical(Vec3::new(-5.0, 0.0, 0.0));
    match common::option("joint-probe").as_deref() {
        None => {
            inspect.name(sliders[0], "actuated prismatic base");
            inspect.name(sliders[1], "actuated prismatic first link");
            inspect.name(limited[0], "limited spherical base");
            inspect.name(limited[1], "limited spherical first link");
        }
        Some("revolute") => {
            inspect.name(revolute[0], "limited revolute base");
            inspect.name(revolute[1], "limited revolute first platform");
            inspect.name(revolute[2], "limited revolute second platform");
        }
        Some(value) => panic!("invalid joint probe {value:?}; expected revolute"),
    }
    status.observe(&inspect.0).expect("joint sample selection");
    common::camera(
        &mut commands,
        Vec3::new(40.0, 26.0, 41.0),
        Vec3::new(15.0, 5.0, 6.0),
        Vec3::Y,
    );
}
