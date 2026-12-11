use std::{
    collections::{HashMap, HashSet},
    io,
    path::{Component, Path},
};

use bevy::{
    asset::{AssetLoader, AssetPath, LoadContext, io::Reader},
    gltf::{GltfAssetLabel, GltfLoaderSettings, convert_coordinates::GltfConvertCoordinates},
    prelude::*,
    tasks::BoxedFuture,
    world_serialization::WorldAsset,
};
use mjcf_rs::{body::GeomType, model::Model};
use nexus_rbd3d::{
    math::{Pose, Rotation, Vector},
    parry::shape::TypedShape,
    rapier::prelude::{
        Collider, ColliderSet, ImpulseJointSet, InteractionGroups, JointAxesMask, JointAxis,
        MultibodyJoint, MultibodyJointSet, RigidBodySet,
    },
};
use rapier3d_mjcf::{MjcfLoaderOptions, MjcfMultibodyOptions, MjcfRobot};
use rapier3d_urdf::{UrdfLoaderOptions, UrdfRobot};
use roxmltree::Document;

use super::{ImportedBody, ImportedDof, ImportedJoint, Joint, Link, NexusRobot, VisualRef};
use crate::{NexusCollider, NexusCollisionGeometry};

#[derive(Default, TypePath)]
pub(super) struct RobotLoader;

impl AssetLoader for RobotLoader {
    type Asset = NexusRobot;
    type Settings = ();
    type Error = io::Error;

    async fn load(
        &self,
        reader: &mut dyn Reader,
        _: &(),
        context: &mut LoadContext<'_>,
    ) -> Result<NexusRobot, io::Error> {
        let mut bytes = Vec::new();
        reader.read_to_end(&mut bytes).await?;
        let xml = String::from_utf8(bytes).map_err(invalid)?;
        let path = context.path().clone_owned();
        let mut meshes = MeshFiles::default();
        match path.path().extension().and_then(|ext| ext.to_str()) {
            Some("urdf") => urdf(&xml, &path, context, &mut meshes).await,
            Some("xml") => {
                let xml = expand_mjcf(xml, &path, vec![path.clone()], context).await?;
                mjcf(&xml, &path, context)
            }
            _ => Err(invalid("expected a .urdf or .xml robot document")),
        }
    }

    fn extensions(&self) -> &[&str] {
        &["urdf"]
    }
}

fn invalid(error: impl std::fmt::Display) -> io::Error {
    io::Error::new(io::ErrorKind::InvalidData, error.to_string())
}

fn asset_reference(
    origin: &AssetPath<'static>,
    reference: &str,
) -> Result<AssetPath<'static>, io::Error> {
    if reference.is_empty()
        || reference.contains([':', '#', '\\', '?', '%'])
        || !Path::new(reference)
            .components()
            .all(|part| matches!(part, Component::CurDir | Component::Normal(_)))
    {
        return Err(invalid(format!(
            "invalid package-relative robot dependency {reference:?}"
        )));
    }
    origin.resolve_embed_str(reference).map_err(invalid)
}

fn expand_mjcf<'a>(
    xml: String,
    origin: &'a AssetPath<'static>,
    chain: Vec<AssetPath<'static>>,
    context: &'a mut LoadContext<'_>,
) -> BoxedFuture<'a, Result<String, io::Error>> {
    Box::pin(async move {
        let replacements: Vec<_> = Document::parse(&xml)
            .map_err(invalid)?
            .descendants()
            .filter(|node| node.has_tag_name("include"))
            .map(|node| {
                let file = node
                    .attribute("file")
                    .ok_or_else(|| invalid("MJCF include needs file"))?;
                Ok((node.range(), asset_reference(origin, file)?))
            })
            .collect::<Result<_, io::Error>>()?;
        let mut result = String::with_capacity(xml.len());
        let mut cursor = 0;
        for (range, dependency) in replacements {
            if chain.len() >= 16 || chain.contains(&dependency) {
                return Err(invalid(format!(
                    "cyclic or too deeply nested MJCF include {dependency}"
                )));
            }
            result.push_str(&xml[cursor..range.start]);
            let bytes = context
                .read_asset_bytes(dependency.clone())
                .await
                .map_err(|error| invalid(format!("{dependency}: {error}")))?;
            let mut next_chain = chain.clone();
            next_chain.push(dependency.clone());
            let expanded = expand_mjcf(
                String::from_utf8(bytes).map_err(invalid)?,
                &dependency,
                next_chain,
                context,
            )
            .await?;
            let fragment = Document::parse(&expanded).map_err(invalid)?;
            let root = fragment.root_element();
            if !root.has_tag_name("mujoco") && !root.has_tag_name("mujocoinclude") {
                return Err(invalid(format!(
                    "invalid MJCF include root in {dependency}"
                )));
            }
            for child in root.children().filter(roxmltree::Node::is_element) {
                result.push_str(&expanded[child.range()]);
                result.push('\n');
            }
            cursor = range.end;
        }
        result.push_str(&xml[cursor..]);
        Ok(result)
    })
}

#[derive(Default)]
struct MeshFiles(HashMap<AssetPath<'static>, mesh_loader::Scene>);

impl MeshFiles {
    async fn stl<'a>(
        &'a mut self,
        context: &mut LoadContext<'_>,
        origin: &AssetPath<'static>,
        reference: &str,
    ) -> Result<&'a mesh_loader::Scene, io::Error> {
        use std::collections::hash_map::Entry;
        let path = asset_reference(origin, reference)?;
        if !path
            .path()
            .extension()
            .and_then(|ext| ext.to_str())
            .is_some_and(|ext| ext.eq_ignore_ascii_case("stl"))
        {
            return Err(invalid(format!(
                "unsupported robot mesh format: {path} (expected STL)"
            )));
        }
        Ok(match self.0.entry(path.clone()) {
            Entry::Occupied(entry) => entry.into_mut(),
            Entry::Vacant(entry) => {
                let bytes = context
                    .read_asset_bytes(path.clone())
                    .await
                    .map_err(|error| invalid(format!("{path}: {error}")))?;
                let scene = mesh_loader::Loader::default()
                    .load_stl_from_slice(&bytes, path.path())
                    .map_err(|error| invalid(format!("{path}: {error}")))?;
                entry.insert(scene)
            }
        })
    }
}

fn glb_visual(
    context: &mut LoadContext<'_>,
    origin: &AssetPath<'static>,
    reference: &str,
    local: Transform,
) -> Result<VisualRef, io::Error> {
    let path = asset_reference(origin, reference)?;
    if !path
        .path()
        .extension()
        .and_then(|ext| ext.to_str())
        .is_some_and(|ext| ext.eq_ignore_ascii_case("glb"))
    {
        return Err(invalid(format!(
            "unsupported robot visual format: {path} (expected GLB)"
        )));
    }
    if !local.translation.is_finite()
        || !local.rotation.is_normalized()
        || !local.scale.is_finite()
        || local.scale.min_element() <= 0.0
    {
        return Err(invalid(format!(
            "invalid robot visual transform for {path}"
        )));
    }
    let scene: Handle<WorldAsset> = context
        .load_builder()
        .with_settings(|settings: &mut GltfLoaderSettings| {
            settings.convert_coordinates = Some(GltfConvertCoordinates::default());
            settings.load_cameras = false;
            settings.load_lights = false;
            settings.load_animations = false;
        })
        .load(GltfAssetLabel::Scene(0).from_asset(path));
    Ok(VisualRef { scene, local })
}

fn urdf_pose(pose: &urdf_rs::Pose) -> Transform {
    let [roll, pitch, yaw] = pose.rpy.0.map(|a| a as f32);
    Transform {
        translation: Vec3::from_array(pose.xyz.0.map(|a| a as f32)),
        rotation: Quat::from_euler(EulerRot::ZYX, yaw, pitch, roll),
        ..Default::default()
    }
}

fn urdf_scale(scale: Option<&urdf_rs::Vec3>) -> Vec3 {
    Vec3::from_array(scale.map_or([1.0; 3], |s| s.0).map(|x| x as f32))
}

async fn urdf_mesh_collider(
    context: &mut LoadContext<'_>,
    origin: &AssetPath<'static>,
    reference: &str,
    scale: Vec3,
    local: Transform,
    meshes: &mut MeshFiles,
) -> Result<NexusCollider, io::Error> {
    if !scale.is_finite() || scale.abs().min_element() == 0.0 {
        return Err(invalid("collision STL scale must be finite and nonzero"));
    }
    let mesh = meshes.stl(context, origin, reference).await?;
    let points: Vec<_> = mesh
        .meshes
        .iter()
        .flat_map(|mesh| &mesh.vertices)
        .map(|&vertex| Vec3::from_array(vertex) * scale)
        .collect();
    let mut collider =
        NexusCollider::shared(NexusCollisionGeometry::convex_hull(&points).map_err(invalid)?);
    collider.density = 0.0;
    collider.collision_groups = InteractionGroups::none();
    collider.local_translation = local.translation;
    collider.local_rotation = local.rotation;
    Ok(collider)
}

fn imported_collider(source: &Collider) -> Result<NexusCollider, io::Error> {
    let mut local = *source.position();
    let mut collider = match source.shape().as_typed_shape() {
        TypedShape::Ball(shape) => NexusCollider::ball(shape.radius),
        TypedShape::Cuboid(shape) => {
            NexusCollider::cuboid(Vec3::from_array(shape.half_extents.to_array()))
        }
        TypedShape::Capsule(shape) => {
            let axis = shape.segment.b - shape.segment.a;
            let half_height = axis.length() * 0.5;
            if half_height == 0.0 {
                return Err(invalid("degenerate robot capsule"));
            }
            let center = (shape.segment.a + shape.segment.b) * 0.5;
            let rotation =
                Quat::from_rotation_arc(Vec3::Y, Vec3::from_array(axis.to_array()).normalize());
            local *= Pose::from_parts(center, Rotation::from_array(rotation.to_array()));
            NexusCollider::capsule_y(half_height, shape.radius)
        }
        _ => NexusCollider::shared(source.shared_shape().clone().try_into().map_err(invalid)?),
    };
    let transform = super::bevy_transform(local);
    collider.density = source.density();
    collider.friction = source.friction();
    collider.friction_combine_rule = source.friction_combine_rule();
    collider.restitution = source.restitution();
    collider.collision_groups = source.collision_groups();
    collider.local_translation = transform.translation;
    collider.local_rotation = transform.rotation;
    Ok(collider)
}

fn y_up() -> Pose {
    Pose::from_parts(
        Vector::ZERO,
        Rotation::from_rotation_x(-std::f32::consts::FRAC_PI_2),
    )
}

async fn urdf(
    xml: &str,
    path: &AssetPath<'static>,
    context: &mut LoadContext<'_>,
    meshes: &mut MeshFiles,
) -> Result<NexusRobot, io::Error> {
    let model = urdf_rs::read_from_string(xml).map_err(invalid)?;
    validate_urdf_tree(&model)?;
    let mut analytic = model.clone();
    // Keep the original links, geometry and signs for Bevy dependencies and
    // mesh hull construction. Rapier must never see a file-backed collider.
    for link in &mut analytic.links {
        link.collision
            .retain(|collision| !matches!(collision.geometry, urdf_rs::Geometry::Mesh { .. }));
    }
    let options = UrdfLoaderOptions {
        enable_joint_collisions: true,
        make_roots_fixed: true,
        shift: y_up(),
        ..Default::default()
    };
    // The Rapier conversion only sees analytic collision shapes.
    let robot = UrdfRobot::from_robot(&analytic, options, Path::new(""));
    let mut links = Vec::with_capacity(robot.links.len());
    for link in robot.links {
        let source = &model.links[link.urdf_link_index];
        let mut colliders = link
            .colliders
            .iter()
            .map(|c| imported_collider(&c.collider))
            .collect::<Result<Vec<_>, _>>()?;
        for geometry in &source.collision {
            if let urdf_rs::Geometry::Mesh { filename, scale } = &geometry.geometry {
                colliders.push(
                    urdf_mesh_collider(
                        context,
                        path,
                        filename,
                        urdf_scale(scale.as_ref()),
                        urdf_pose(&geometry.origin),
                        meshes,
                    )
                    .await?,
                );
            }
        }
        let mut visuals = Vec::new();
        for geometry in &source.visual {
            if let urdf_rs::Geometry::Mesh { filename, scale } = &geometry.geometry {
                let mut local = urdf_pose(&geometry.origin);
                local.scale = urdf_scale(scale.as_ref());
                visuals.push(glb_visual(context, path, filename, local)?);
            }
        }
        links.push(Link {
            name: source.name.clone(),
            body: ImportedBody(link.body.into()),
            colliders,
            visuals,
        });
    }
    let joints = robot
        .joints
        .into_iter()
        .map(|source| {
            let mut data = source.joint;
            let joint = &model.joints[source.urdf_joint_index];
            if joint.joint_type == urdf_rs::JointType::Revolute {
                let axis = JointAxis::AngX;
                if joint.limit.effort > 0.0 {
                    data.set_motor_max_force(axis, joint.limit.effort as f32);
                }
            }
            Joint {
                name: joint.name.clone(),
                parent: source.link1,
                child: source.link2,
                state: ImportedJoint {
                    joint: MultibodyJoint::new(data, false),
                    dof: None,
                    self_contacts: false,
                },
            }
        })
        .collect();
    Ok(NexusRobot { links, joints })
}

fn validate_urdf_tree(model: &urdf_rs::Robot) -> Result<(), io::Error> {
    let names: HashSet<_> = model.links.iter().map(|link| &link.name).collect();
    if names.is_empty() || names.len() != model.links.len() {
        return Err(invalid("URDF must have unique, nonempty links"));
    }
    let mut parents = HashMap::new();
    for joint in &model.joints {
        if !names.contains(&joint.parent.link)
            || !names.contains(&joint.child.link)
            || parents
                .insert(&joint.child.link, &joint.parent.link)
                .is_some()
        {
            return Err(invalid(format!(
                "invalid URDF parent or child for {}",
                joint.name
            )));
        }
    }
    for link in names {
        let mut visited = HashSet::new();
        let mut current = link;
        while let Some(&parent) = parents.get(current) {
            if !visited.insert(current) {
                return Err(invalid("cyclic URDF joint graph"));
            }
            current = parent;
        }
    }
    Ok(())
}

fn mjcf(
    xml: &str,
    path: &AssetPath<'static>,
    context: &mut LoadContext<'_>,
) -> Result<NexusRobot, io::Error> {
    // Model::from_str may perform I/O for certain file assets. Only mesh
    // filenames remain after Bevy resolves includes, and we handle those here.
    if Document::parse(xml)
        .map_err(invalid)?
        .descendants()
        .any(|node| node.attribute("file").is_some() && !node.has_tag_name("mesh"))
    {
        return Err(invalid(
            "unsupported external MJCF asset (only GLB visuals and XML includes are supported)",
        ));
    }
    let mut model = Model::from_str(xml, Path::new("")).map_err(invalid)?;
    let mut visuals = HashMap::new();
    for (body_id, entry) in model.bodies.iter().enumerate() {
        let mut body_visuals = Vec::new();
        for geom in entry
            .body
            .geoms
            .iter()
            .filter(|geom| geom.type_ == GeomType::Mesh)
        {
            if geom.contype != 0 || geom.conaffinity != 0 {
                return Err(invalid(
                    "MJCF mesh geoms must be visual-only; use analytic collision geoms",
                ));
            }
            let name = geom
                .mesh
                .as_deref()
                .ok_or_else(|| invalid("MJCF mesh geom has no asset name"))?;
            let mesh = model
                .assets
                .mesh(name)
                .ok_or_else(|| invalid(format!("missing MJCF mesh asset {name}")))?;
            let reference = model
                .resolve_mesh_file(mesh, Path::new(""))
                .ok_or_else(|| invalid(format!("MJCF mesh {name} must reference a GLB file")))?;
            let reference = reference
                .to_str()
                .ok_or_else(|| invalid("non-UTF-8 MJCF mesh path"))?;
            let mut local = super::bevy_transform(Pose::from(geom.pose));
            local.scale = Vec3::from_array(mesh.scale.map(|x| x as f32));
            body_visuals.push(glb_visual(context, path, reference, local)?);
        }
        if !body_visuals.is_empty() {
            visuals.insert(body_id, body_visuals);
        }
    }
    for entry in &mut model.bodies {
        entry.body.geoms.retain(|geom| geom.type_ != GeomType::Mesh);
    }
    let robot = MjcfRobot::from_model(
        &model,
        MjcfLoaderOptions {
            enable_joint_collisions: true,
            shift: y_up(),
            ..Default::default()
        },
        Path::new(""),
    );
    if robot.bodies.len() <= 1 || !robot.equality_joints.is_empty() {
        return Err(invalid(
            "MJCF asset must have a robot tree without loop closures",
        ));
    }
    let mut bodies = RigidBodySet::new();
    let mut colliders = ColliderSet::new();
    let mut multibodies = MultibodyJointSet::new();
    let handles = robot.clone().insert_using_multibody_joints(
        &mut bodies,
        &mut colliders,
        &mut multibodies,
        &mut ImpulseJointSet::new(),
        MjcfMultibodyOptions::DISABLE_SELF_CONTACTS,
    );
    if let Some(home) = robot.keyframe_by_name("home") {
        handles.apply_keyframe(&mut bodies, &mut multibodies, &robot, home);
        handles.apply_controls_multibody(
            &mut bodies,
            &mut multibodies,
            &robot.keyframe_controls(home),
        );
    }
    let mut body_indices = vec![None; robot.bodies.len()];
    let mut links = Vec::new();
    for (index, (data, handle)) in robot.bodies.iter().zip(&handles.bodies).enumerate() {
        let Some(handle) = handle else { continue };
        let mut body = data.body.clone();
        let prepared = &bodies[handle.body];
        body.set_position(*prepared.position(), false);
        body.set_linvel(prepared.linvel(), false);
        body.set_angvel(prepared.angvel(), false);
        if !(body.is_dynamic() || body.is_fixed()) {
            return Err(invalid("unsupported MJCF kinematic or mocap body"));
        }
        body_indices[index] = Some(links.len());
        links.push(Link {
            name: data.name.clone().unwrap_or_else(|| format!("link-{index}")),
            body: ImportedBody(body.into()),
            colliders: data
                .colliders
                .iter()
                .map(imported_collider)
                .collect::<Result<_, _>>()?,
            visuals: if data.is_intermediate {
                Vec::new()
            } else {
                visuals.remove(&data.mjcf_body_id).unwrap_or_default()
            },
        });
    }
    let mut joints = Vec::with_capacity(robot.joints.len());
    for (spec, handle) in robot.joints.iter().zip(&handles.joints) {
        let missing = || invalid(format!("MJCF joint {:?} was not assembled", spec.name));
        let (mb, index) = multibodies
            .get(handle.joint.ok_or_else(missing)?)
            .ok_or_else(missing)?;
        let link = mb.link(index).ok_or_else(missing)?;
        let id = link.assembly_id();
        let dof = match link.joint.ndofs() {
            0 => None,
            1 => Some(ImportedDof {
                velocity: mb.generalized_velocity()[id],
                damping: mb.damping()[id],
                armature: mb.armature()[id],
                friction: mb.frictions()[id],
            }),
            _ => return Err(invalid("MJCF demo supports fixed, hinge and slide joints")),
        };
        let mut joint = link.joint;
        // The sealed articulation disables self contacts as a whole.
        joint.data.set_contacts_enabled(true);
        if joint.data.locked_axes == JointAxesMask::empty() {
            return Err(invalid("unexpected free joint between MJCF bodies"));
        }
        joints.push(Joint {
            name: spec
                .name
                .clone()
                .unwrap_or_else(|| format!("fixed-{index}")),
            parent: body_indices[spec.link1].ok_or_else(missing)?,
            child: body_indices[spec.link2].ok_or_else(missing)?,
            state: ImportedJoint {
                joint,
                dof,
                self_contacts: false,
            },
        });
    }
    Ok(NexusRobot { links, joints })
}

#[cfg(all(test, not(target_arch = "wasm32")))]
mod tests {
    use super::*;
    use bevy::{
        app::TaskPoolPlugin,
        asset::{
            AssetMetaCheck, AssetPlugin, LoadState,
            io::{
                AssetSourceBuilder, AssetSourceId,
                memory::{Dir, MemoryAssetReader},
            },
        },
    };

    const VISUAL: &[u8] = include_bytes!("../../assets/robots/openarm/visual/finger.glb");
    const COLLISION: &[u8] = include_bytes!("../../assets/robots/openarm/collision/finger.stl");
    const URDF: &str = r#"<robot name="urdf-fixture">
      <link name="base"><collision><geometry><box size="1 1 1"/></geometry></collision></link>
      <link name="tip">
        <inertial><mass value="1"/><inertia ixx="0.1" ixy="0" ixz="0" iyy="0.1" iyz="0" izz="0.1"/></inertial>
        <visual><geometry><mesh filename="links/tip.glb"/></geometry></visual>
        <collision><geometry><mesh filename="links/tip.stl" scale="0.001 -0.001 0.001"/></geometry></collision>
      </link>
      <joint name="hinge" type="revolute">
        <parent link="base"/><child link="tip"/><origin xyz="0 0 0.6"/><axis xyz="1 0 0"/>
        <limit lower="-1" upper="1" effort="10" velocity="8"/>
      </joint>
    </robot>"#;

    const MJCF: &str = r#"<mujoco model="mjcf-fixture"><include file="parts/model.xml"/></mujoco>"#;
    const MJCF_FRAGMENT: &str = r#"<mujocoinclude>
      <compiler angle="radian" meshdir="links"/>
      <asset><mesh name="tip_visual" file="tip.glb"/></asset>
      <worldbody>
        <body name="base">
          <freejoint/>
          <inertial mass="2" pos="0 0 0" diaginertia="0.3 0.3 0.3"/>
          <geom type="sphere" size="0.2"/>
          <body name="tip" pos="0 0 0.5">
            <inertial mass="1" pos="0 0 0" diaginertia="0.1 0.1 0.1"/>
            <joint name="hinge" axis="1 0 0" range="-1 1" damping="2" armature="0.02" frictionloss="0.1"/>
            <geom type="sphere" size="0.1"/>
            <geom type="mesh" mesh="tip_visual" contype="0" conaffinity="0"/>
          </body>
        </body>
      </worldbody>
      <actuator><position joint="hinge" kp="10" forcerange="-5 5"/></actuator>
      <keyframe><key name="home" qpos="0 0 1 1 0 0 0 0.3" ctrl="0.3"/></keyframe>
    </mujocoinclude>"#;

    #[test]
    fn asset_server_resolves_robot_dependencies_and_reports_missing_file() {
        let directory = Dir::default();
        for (path, text) in [
            ("robots/arm/model.urdf", URDF),
            ("robots/dog/scene.xml", MJCF),
            ("robots/dog/parts/model.xml", MJCF_FRAGMENT),
            ("robots/missing/model.urdf", URDF),
            ("robots/missing-glb/model.urdf", URDF),
            (
                "robots/cycle/scene.xml",
                r#"<mujoco><include file="scene.xml"/></mujoco>"#,
            ),
        ] {
            directory.insert_asset_text(Path::new(path), text);
        }
        for path in ["robots/arm/links/tip.glb", "robots/dog/links/tip.glb"] {
            directory.insert_asset(Path::new(path), VISUAL);
        }
        for path in [
            "robots/arm/links/tip.stl",
            "robots/missing-glb/links/tip.stl",
        ] {
            directory.insert_asset(Path::new(path), COLLISION);
        }
        let mut app = App::new();
        app.register_asset_source(
            AssetSourceId::Default,
            AssetSourceBuilder::new(move || {
                Box::new(MemoryAssetReader {
                    root: directory.clone(),
                })
            }),
        )
        .add_plugins((
            TaskPoolPlugin::default(),
            AssetPlugin {
                meta_check: AssetMetaCheck::Never,
                ..Default::default()
            },
        ))
        .init_asset::<Mesh>()
        .init_asset::<Image>()
        .init_asset::<WorldAsset>()
        .init_asset::<bevy::mesh::skinning::SkinnedMeshInverseBindposes>()
        .add_plugins((
            bevy::gltf::GltfPlugin::default(),
            crate::robots::NexusRobotPlugin,
        ));
        app.finish();
        app.cleanup();
        let [urdf, mjcf, missing, missing_glb, cycle] = [
            "robots/arm/model.urdf",
            "robots/dog/scene.xml",
            "robots/missing/model.urdf",
            "robots/missing-glb/model.urdf",
            "robots/cycle/scene.xml",
        ]
        .map(|path| {
            app.world()
                .resource::<AssetServer>()
                .load::<NexusRobot>(path)
        });
        let started = std::time::Instant::now();
        loop {
            app.update();
            let server = app.world().resource::<AssetServer>();
            let loaded = |handle: &Handle<NexusRobot>| match server.load_state(handle.id()) {
                LoadState::Failed(error) => panic!("robot failed to load: {error}"),
                _ => server.is_loaded_with_dependencies(handle.id()),
            };
            if loaded(&urdf)
                && loaded(&mjcf)
                && matches!(server.load_state(missing.id()), LoadState::Failed(_))
                && matches!(
                    server.get_recursive_dependency_load_state(missing_glb.id()),
                    Some(bevy::asset::RecursiveDependencyLoadState::Failed(_)),
                )
                && matches!(server.load_state(cycle.id()), LoadState::Failed(_))
            {
                break;
            }
            assert!(
                started.elapsed().as_secs_f32() < 5.0,
                "robot asset load timed out"
            );
            std::thread::yield_now();
        }

        let assets = app.world().resource::<Assets<NexusRobot>>();
        let scenes = app.world().resource::<Assets<WorldAsset>>();
        let server = app.world().resource::<AssetServer>();
        let broken = assets.get(&missing_glb).unwrap();
        let detail = broken.visual_load_error(server).unwrap();
        let expected = "robots/missing-glb/links/tip.glb#Scene0: ";
        assert!(
            detail
                .strip_prefix(expected)
                .is_some_and(|error| !error.is_empty()),
            "{detail}"
        );
        let arm = assets.get(&urdf).unwrap();
        assert!(arm.visual_load_error(server).is_none());
        assert_eq!(arm.links.len(), 2);
        assert_eq!(arm.joints.len(), 1);
        let mut hinge = arm.joints[0].state.joint.data;
        assert!(hinge.motor(JointAxis::AngX).is_none());
        assert_eq!(hinge.limits(JointAxis::AngX).unwrap().max, 1.0);
        hinge.set_motor_model(JointAxis::AngX, crate::MotorModel::ForceBased);
        hinge.set_motor_position(JointAxis::AngX, 0.35, 90.0, 9.0);
        assert_eq!(hinge.motor(JointAxis::AngX).unwrap().max_force, 10.0);
        let dog = assets.get(&mjcf).unwrap();
        assert_eq!(dog.links.len(), 2);
        assert_eq!(dog.joints.len(), 1);
        assert_eq!(dog.joints[0].state.joint.coords()[3], 0.3);
        let motor = dog.joints[0]
            .state
            .joint
            .data
            .motor(JointAxis::AngX)
            .unwrap();
        assert_eq!(motor.target_pos, 0.3);
        assert_eq!(motor.max_force, 5.0);
        let dof = dog.joints[0].state.dof.unwrap();
        assert_eq!(dof.damping, 2.0);
        assert_eq!(dof.armature, 0.02);
        assert_eq!(dof.friction, 0.1);
        for robot in [arm, dog] {
            let tip = robot.links.iter().find(|link| link.name == "tip").unwrap();
            assert_eq!(tip.colliders.len(), 1);
            assert_eq!(tip.visuals.len(), 1);
            assert_eq!(tip.visuals[0].local.scale, Vec3::ONE);
            let scene = scenes.get(&tip.visuals[0].scene).unwrap();
            assert_eq!(
                scene
                    .world
                    .iter_entities()
                    .filter(|entity| entity.contains::<Mesh3d>())
                    .count(),
                6
            );
        }
    }
}
