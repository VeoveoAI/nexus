# Nexus for Bevy 0.20.1

`bevy_nexus3d` runs Nexus physics for entities in a Bevy 0.20.1 app.
Spawn a body and collider with `Commands`, choose a mesh and material for its
appearance, and drive gameplay in `FixedUpdate`. The plugin shares Bevy's
WebGPU device and queue. Nexus owns the live poses used for drawing.
[Adapter design](DESIGN.md)

Add the fork to your app's `Cargo.toml` with the exact Bevy 0.20.1 pin.

```toml
[dependencies]
bevy = "=0.20.1"
bevy_nexus3d = { git = "https://github.com/VeoveoAI/nexus.git", branch = "bevy-0.20.1", features = ["mesh"] }
```

Commit your app’s `Cargo.lock` to retain the resolved Nexus revision. The app uses the crates.io releases of
`khal` and `vortx`. Before the first build, run the [shader toolchain installation
commands](#native-reference) from the root of a Nexus checkout matching the lockfile revision.
For local development, replace `git` and `branch` with
`path = "../nexus/crates/bevy_nexus3d"`, adjusted to your checkout.

## Composable rigid bodies

Add `NexusPhysicsPlugin` after Bevy's render plugins and use
`nexus_wgpu_settings()` in `RenderPlugin`. Spawn bodies with `NexusRigidBody`,
`NexusCollider`, and their initial `Transform`. Schedule systems that spawn
or remove bodies in the `NexusFixedInput` set of `FixedUpdate`. Bevy's
`Time<Fixed>` controls the simulation frequency. Use
`NexusPhysicsStatus::observe` for asynchronous observations of up to four
entities, tagged with the actual physics tick. To associate an observation
with a particular fixed update, use `observe_at(tick, entities)` before the
renderer claims that tick. The same API is available in the
[planar crate](../bevy_nexus2d/README.md).

For example, this startup system adds a falling ball to an existing Bevy 3D
scene. Physics dimensions are in world units. The initial body pose comes
from the entity's root `Transform`. Its live pose stays on the GPU.

```rust
use bevy::{
    app::AppExit,
    prelude::*,
    render::{RenderPlugin, settings::RenderCreation},
};
use bevy_nexus3d::{
    NexusCollider, NexusPhysicsPlugin, NexusRigidBody, NexusVisual, nexus_wgpu_settings,
};

fn main() -> AppExit {
    App::new()
        .add_plugins(DefaultPlugins.set(RenderPlugin {
            render_creation: RenderCreation::Automatic(Box::new(nexus_wgpu_settings())),
            ..default()
        }))
        .add_plugins(NexusPhysicsPlugin)
        .insert_resource(Time::<Fixed>::from_hz(60.0))
        .add_systems(Startup, spawn_ball)
        .run()
}

fn spawn_ball(
    mut commands: Commands,
    mut meshes: ResMut<Assets<Mesh>>,
    mut materials: ResMut<Assets<StandardMaterial>>,
) {
    commands.spawn((
        NexusRigidBody::Dynamic,
        NexusCollider::ball(0.5),
        Transform::from_xyz(0.0, 3.0, 0.0),
        NexusVisual::default(),
        Mesh3d(meshes.add(Sphere::new(0.5))),
        MeshMaterial3d(materials.add(Color::srgb(0.2, 0.7, 0.9))),
    ));
    commands.spawn((
        Camera3d::default(),
        Transform::from_xyz(0.0, 2.0, 8.0).looking_at(Vec3::Y, Vec3::Y),
    ));
    commands.spawn((
        DirectionalLight::default(),
        Transform::from_xyz(2.0, 5.0, 3.0).looking_at(Vec3::ZERO, Vec3::Y),
    ));
}
```

Enable the `mesh` feature in an application to display physics entities
with `NexusVisual`, `Mesh3d`, and ordinary Bevy material handles. This path
uses Bevy GPU mesh preprocessing. Body transforms remain GPU-resident.
The examples use the separate `gallery` feature for window and probe tooling.
Left drag pans, right drag orbits in 3D, and the wheel zooms. Space pauses
or resumes. N advances one fixed tick while paused. These playback keys
leave finite probes to control their own clock.
H toggles the diagnostics HUD and D toggles details.
FPS and frame time use a rolling wall-clock window. Nexus CPU step time
includes topology edits, encode and submission. Nexus GPU time sums timed
solver passes at the displayed sample tick. Bevy Update and Render timings
measure their separate host schedule intervals. The browser offers the same
HUD text below the canvas. Probe screenshots exclude the HUD.
In [Dynamic insertion](examples/scenes/dynamic_insertion.rs) one fixed-update system
spawns a batch of balls and boxes. In [Box pile](examples/scenes/box_pile.rs) a
startup system uses the same components to create the entire stack.

Hold **Shift** and drag with the **left mouse button** to pull a dynamic body
at the point you clicked. An off-center pull can rotate the body. A jointed
body follows its constraints. In material-point examples the gesture steers
a spherical tool that pushes the material. Release the button or Shift, press
Escape, or leave the canvas to let go. Space pauses the simulation and N
advances it by one fixed tick.

Applications can add `NexusInteractionPlugin` after the physics plugin.
Pass a camera ray and maximum distance to `NexusInteractions::request_pick`.
A successful hit identifies the body and the anchor in its local frame.
Spawn `NexusPointSpring::from_hit(hit, target)`, update its world-space
`target` while dragging, and despawn the spring on release. Each pick
downloads one 48-byte result. The solver applies the spring on fixed ticks.

With the `mpm` feature, spawn one `NexusParticleTool { target, radius }`
to push material. Both fields use world units. Update `target` while moving
the tool and despawn its entity to release. Read
`NexusInteractions::particle_tool_status()` for the center and velocity the
solver actually reached. This lets a visual follow the contact surface even
when the pointer travels farther than the tool can move in one tick.
[Interaction design](DESIGN.md#opt-in-gpu-picking-and-point-springs)

After installing the shader toolchain below, run either example from the
workspace root.

```sh
cargo run --locked --release -p bevy_nexus3d --features gallery --example dynamic-insertion
cargo run --locked --release -p bevy_nexus3d --features gallery --example box-pile
```

The [Joints example](examples/scenes/joints.rs) spawns a `NexusJoint` entity with two
body entity references, local frames, and a joint kind. Add all joints and their
bodies before the first fixed tick. The [Sand emitter](examples/scenes/sand_emitter.rs)
uses the optional `mpm` feature, marks the floor and walls as one-way particle
boundaries, and submits particle batches in `NexusFixedInput`. Each batch names
the ECS emitter that produced it. The upstream material model and the numerical
particle state belong to Nexus. The application owns the emitter and its timing.

```sh
cargo run --locked --release -p bevy_nexus3d --features gallery --example joints
cargo run --locked --release -p bevy_nexus3d --features gallery --example sand-emitter
```

[Multibody Pendulum](examples/scenes/multibody_pendulum.rs) swings the upstream
20-link chain about Z-axis hinges. Its exact observations include the root,
first two links, and tip. [Prismatic Joints](examples/scenes/prismatic_joints.rs)
keeps all 12,000 chains and 120,000 limited impulse sliders. It observes
the anchor and first three links of the first chain. Add `--inspect tail`
to observe the four distal pendulum links or the same four bodies in the
last prismatic chain. The equivalent browser option is `?inspect=tail`.
Pendulum reserves 4,096 collision pairs. Prismatic reserves 36,000 up
front, matching the capacity reached when the upstream viewer grows its
initial 4,096-slot buffer.

```sh
cargo run --locked --release -p bevy_nexus3d --features gallery --example multibody-pendulum -- --probe-ticks 1,2,60,120,240,600
cargo run --locked --release -p bevy_nexus3d --features gallery --example prismatic-joints -- --probe-ticks 1,2,60,120,240,600
```

The [joint frames and named positions](DESIGN.md#standalone-pendulum-and-prismatic-chains)
describe how to check hinge motion, joint-anchor error, and signed slider travel.

### Robot assets

[OpenArm](examples/scenes/urdf.rs) loads a two-arm URDF.
[Unitree A1](examples/scenes/mujoco_menagerie.rs) loads a
MuJoCo Menagerie scene whose XML includes the quadruped model. Run either
example from the workspace root with the optional `robots` feature.

```sh
cargo run --locked --release -p bevy_nexus3d --features gallery,robots --example urdf
cargo run --locked --release -p bevy_nexus3d --features gallery,robots --example mujoco-menagerie
```

To run the [68-scene WebGPU release](https://github.com/VeoveoAI/nexus/releases/tag/bevy-gallery-92f63ad)
without building Rust, extract `bevy-gallery.tar.gz` into an empty directory.
Run `python3 -m http.server 8765 --bind 127.0.0.1` there and open
`http://127.0.0.1:8765/?category=robots#examples`.

To try your own model, put its files under your app's `assets/` directory
and pass an asset path such as `-- --robot robots/my_arm/arm.urdf`. On the
web, serve the same files under the player's `assets/` directory and use
`?robot=robots/my_arm/arm.urdf`. The examples keep the selected scene's
camera, motor controls and capacity limits when you change the file.

The [shared scene setup](examples/robot/mod.rs) shows the Bevy lifecycle.
Add `bevy_nexus3d::robots::NexusRobotPlugin` after Bevy's asset plugins.
Request a typed `Handle<NexusRobot>` in `Startup` and keep it in a resource.
During loading, check `AssetServer::get_load_states` after
`AssetTrackingSystems`. Wait for the model and its recursive dependencies,
and report a failure on either before starting physics.
The [robot loader](src/robots/loader.rs) resolves relative GLB paths, MJCF
includes and collision files through Bevy's `LoadContext`. Bevy loads the
first glTF scene as a `WorldAsset`, including its meshes, PBR materials and
images. Pass `&Assets<WorldAsset>` to `robot.spawn(&mut commands, &scenes)`
or use `spawn_with_joints` to configure motors. Check the result before
starting the fixed clock. Each visual primitive shares Bevy asset handles
and follows its link through GPU pose updates. Extra material regions
do not add physics bodies.

During playback, write `NexusRobotMotorTarget` messages in
`FixedUpdate` in the `NexusFixedInput` set. The target refers to the
joint's Bevy entity. Nexus applies the changes for that fixed tick
without rebuilding the multibody or reading poses back to the CPU.
For example, a system can send a position setpoint when a control changes.

```rust
use bevy::prelude::*;
use bevy_nexus3d::{JointAxis, NexusFixedInput, robots::NexusRobotMotorTarget};

#[derive(Component)]
struct ShoulderAngle(f32);

fn drive_shoulder(
    changed: Query<(Entity, &ShoulderAngle), Changed<ShoulderAngle>>,
    mut targets: MessageWriter<NexusRobotMotorTarget>,
) {
    for (joint, angle) in &changed {
        targets.write(NexusRobotMotorTarget {
            joint,
            axis: JointAxis::AngX,
            position: angle.0,
        });
    }
}

fn add_controls(app: &mut App) {
    app.add_systems(FixedUpdate, drive_shoulder.in_set(NexusFixedInput));
}
```

Attach `ShoulderAngle` to the imported joint entity with an enabled motor.
The importer expresses a hinge's rotation around the joint's local X axis.
Use radians within the imported limits. The examples select joints using
their Bevy `Name` components.

#### Preparing robot visuals

Use a static GLB for each reusable link visual. Store the geometry in meters
relative to the link's visual origin. Put the materials and images in the
GLB. Keep the link frames, inertias, joints and collision geometry in the
robot description. For example, a URDF link can include the following.

```xml
<visual>
  <origin xyz="0 0 0.06" rpy="0 0 0"/>
  <geometry><mesh filename="visual/forearm.glb"/></geometry>
</visual>
<collision>
  <origin xyz="0 0 0.06" rpy="0 0 0"/>
  <geometry><box size="0.05 0.05 0.12"/></geometry>
</collision>
```

[OpenArm](assets/robots/openarm/NOTICE.txt) uses the manufacturer's
COLLADA material regions, converted to GLB offline. Its separate STL
collision files supply convex hulls for picking. [Unitree A1](assets/robots/unitree_a1/NOTICE.txt)
uses the original Menagerie trunk image and OBJ texture coordinates in
[trunk.glb](assets/robots/unitree_a1/assets/trunk.glb). Its MJCF includes
primitive collisions, a home keyframe and position actuators.

These GLB references target the Bevy adapter. For use in other robotics
tools, start with the original packages linked in the notices. The gallery
covers rigid link visuals and scalar joints. URDF mimic coupling and
standalone MJCF texture files are outside this import path.

### Compound colliders and shared geometry

[Compound colliders](examples/scenes/compound_colliders.rs) gives each U-shaped
body three collider children. Attach ordinary direct `ChildOf` entities
with a `NexusCollider` and a unit-scale local `Transform`. A root may also
have an inline collider. Set the optional `collider_capacity` separately
from `body_capacity` for a compound scene, then author its topology before
the first fixed tick. One shared Bevy mesh presents each U on the GPU.

```sh
cargo run --locked --release -p bevy_nexus3d --features gallery --example compound-colliders
```

The scene reserves 10,005 bodies, 30,005 colliders and 280,000 collision
pairs. A finite probe can sample four named U bodies with
`-- --probe-ticks 1,60,240,600`. Add `--sample walls` to observe four
of the fixed body origins instead. The browser uses the same parameters.
Set `NexusPhysicsSettings::friction_model` in `NexusFixedInput` to
change rigid contact friction for that iteration. The registered spatial
rigid scenes start with Simplified friction as in the pinned upstream viewer.
Box Pile retains the historical benchmark's Coulomb first step and
Simplified subsequent steps.

[Pyramid](examples/scenes/pyramid.rs) uses the same friction sequence for the
upstream 50-layer stack. It reserves 42,926 bodies including the floor and
170,000 collision pairs. It schedules up to 128 coloring rounds with the
same 63-color reservation. The exact probe records four cubes from base
to apex and GPU body-origin bounds.

For a dense scene, `NexusPhysicsSettings::solver_coloring_round_floor`
can raise the scheduled Topo-GC round budget without adding solver colors
or changing the contact solve order. The detailed diagnostics report the
color reservation and scheduled round budget. The contact coloring health
check still reports an error if convergence is unconfirmed.

```sh
cargo run --locked --release -p bevy_nexus3d --features gallery --example pyramid -- --probe-ticks 1,60,240,600
```

[Trimesh](examples/scenes/trimesh.rs) drops 14,200 cylinders, boxes, cones,
capsules, spheres and seeded hulls onto the upstream triangulated
heightfield. Its fixed reservation is 200,000 pairs. It uses Simplified
friction from the first tick.

```sh
cargo run --locked --release -p bevy_nexus3d --features gallery --example trimesh -- --probe-ticks 1,2,3,15,30,60,120,240,300,600
```

Prepare a `NexusCollisionGeometry` once for an immutable hull or fixed
triangle mesh, then use `NexusCollider::shared(geometry)` at startup. Clone
the collider descriptor when reusing it. `NexusCollider` and
`NexusColliderShape` implement `Clone`. Shared-geometry worlds seal at the
first tick. Each collider keeps its own body and material, and GPU
geometry ranges are reused for clones. The gallery's
`collision_geometry` status reports the packing counts. Mesh visuals
use ordinary Bevy mesh assets.

Use `-- --probe-ticks 1,2,3,999,1000 --fixed-per-frame 4 --screenshot /tmp/dynamic.png`
for a finite native Dynamic insertion run. The examples emit a
`NEXUS_GALLERY_REPORT` with actual checkpoint receipts, selected poses,
health, timing, and the final captured window size. The probe pauses at each
checkpoint and resumes after receiving the corresponding asynchronous observation.
Box pile additionally reduces body-origin bounds on the GPU.

For the joints example, add `--joint-probe revolute` to sample the fixed base
and both ±0.2 rad platforms. The browser equivalent is
`?joint-probe=revolute&probe-ticks=1,60,120,300`. The three named poses let
you compute each platform's signed local-Z rotation and its anchor separation
from the [authored joint frames](DESIGN.md).

The joints example also provides a contact-capacity probe. It uses one
reduced-coordinate prismatic link to drop a broad plate onto eight fixed
pads. Run the same geometry with two slot budgets from the workspace root.

```sh
cargo run --locked --release -p bevy_nexus3d --features gallery --example joints -- --multibody-contact-capacity 256 --deterministic true --probe-ticks 1,8,16,60,120
cargo run --locked --release -p bevy_nexus3d --features gallery --example joints -- --multibody-contact-capacity 16 --deterministic true --probe-ticks 1,8,16,60,120
```

On the web, pass `multibody-contact-capacity`, `deterministic` and
`probe-ticks` as query parameters. Both builds report the requested and
actual contact-constraint capacity, peak unclamped demand and the first
overflow tick. Press D in the normal joints scene to see the same audit
when an observation arrives. The smaller reservation is an intentional
failure case. A failed interval reports an error with its audit sample,
and returns a nonzero process exit in the finite native run.

To run a gallery example in a browser, set `example` to its Cargo example name.
For either robot, add `robots` to the feature list and copy
`crates/bevy_nexus3d/assets` into the destination before serving the page.
The [gallery packager](#package-the-gallery) handles this automatically.

```sh
example=dynamic-insertion
destination="dist/nexus-gallery/${example}"
cargo build --locked --release -p bevy_nexus3d --features gallery --example "${example}" --target wasm32-unknown-unknown
wasm-bindgen --target web --no-typescript --out-name nexus_gallery --out-dir "${destination}" \
  "target/wasm32-unknown-unknown/release/examples/${example}.wasm"
cp crates/bevy_nexus3d/web/gallery.html "${destination}/index.html"
python3 -m http.server 8765 --bind 127.0.0.1 --directory "${destination}"
```

The browser can request the same checkpoints using
`?probe-ticks=1,2,3,999,1000&fixed-per-frame=4` and read actual results with
`window.nexusGallery.status()`. The one-time final framebuffer capture is
reported separately from the selective physics readback.

### Independent rigid-body environments

Set `NexusPhysicsSettings::environment_count` and add `NexusEnvironment(index)`
to bodies outside environment zero. Each environment has the same number of
bodies, colliders and impulse joints. Author all of them before the first fixed
tick. Joint entities still reference ordinary Bevy body entities, and both
endpoints must belong to the same environment. Body and collider reservations
count the entire batch. The pair reservation is a per-environment hint for a
shared allocation. Material-point coupling and reduced-coordinate joints use
one environment. An explicitly attached `NexusEnvironment(0)` also selects
sealed authoring for a single world. To insert free bodies after startup in
a single-world app, omit the environment component and use the existing
incremental topology rules.

Insert the settings before the app starts and register the body authoring
system in `Startup`.

```rust
use bevy::prelude::*;
use bevy_nexus3d::{NexusCollider, NexusEnvironment, NexusPhysicsSettings, NexusRigidBody};

fn batch_settings() -> NexusPhysicsSettings {
    NexusPhysicsSettings { environment_count: 2, body_capacity: 4, ..default() }
}

fn setup(mut commands: Commands) {
    for index in 0..2 {
        let world = NexusEnvironment(index);
        let x = 8.0 * index as f32;
        commands.spawn((
            NexusRigidBody::Fixed,
            NexusCollider::cuboid(Vec3::new(3.0, 0.5, 3.0)),
            Transform::from_xyz(x, -0.5, 0.0),
            world,
        ));
        commands.spawn((
            NexusRigidBody::Dynamic,
            NexusCollider::ball(0.5),
            Transform::from_xyz(x, 3.0, 0.0),
            world,
        ));
    }
}
```

`NexusObservedPose::environment` identifies the environment of a sampled body.
`NexusInteractions::request_pick_in` restricts a ray to one environment. The
ordinary `request_pick` chooses the closest hit across the batch.

```sh
cargo run -p bevy_nexus3d --release --features gallery --example many-pyramids-batched
cargo run -p bevy_nexus3d --release --features gallery --example revolute-joints-batched -- --environments 20 --environment 5
```

The defaults are 40 pyramid environments and 2,000 revolute environments.
Set `--environments N` and `--environment I` to select a smaller prefix and an
inspection environment by zero-based index. In the browser use e.g.
`revolute-joints-batched/?environments=20&environment=5`. An explicit inspection
index also scopes Shift-drag picking. The HUD and receipts report both the
active environment count and the selected index. For a supplemental Pyramid
floor sample, pass `--inspect floor` or `?inspect=floor` alongside the ordinary
probe options.

### Explore the upstream rigid scenes

The catalog includes the portable, single-world rigid scenes from both upstream
dimension registries. Every route has a matching Cargo example. For instance,
run the original 63,000-cube `boxes` scene with:

```sh
cargo run --locked --release -p bevy_nexus3d --features gallery --example boxes
```

[Many Pyramids](examples/scenes/many_pyramids.rs) contains 80 stacks across
two banks in one world. [Box Pile](examples/scenes/box_pile.rs) remains the
separate 4,000-body stress scene.

### Package the gallery

Install the shader toolchain below, the `wasm32-unknown-unknown` target,
and `wasm-bindgen-cli` 0.2.129. From the workspace root, package both
dimensional adapters and serve their shared index.

```sh
sh crates/bevy_nexus3d/web/package-gallery.sh dist/nexus-gallery
python3 -m http.server 8765 --bind 127.0.0.1 --directory dist/nexus-gallery
```

Open `http://127.0.0.1:8765/` for all 68 scenes, including the
27 portable upstream rigid scenes, two robots, two batched scenes and the
complete stress catalog. Search by name or description
and filter by category or dimension. Each simulation links back to your
catalog position and offers a keyboard-accessible scene switcher.
Each card and player links to its Rust scene module at the packaged Git
commit. Packages built from an exported source tree link to `bevy-0.20.1`.
The default package shares one downloadable WASM module among the pages
in each dimension. To package
an individual WASM bundle per scene, choose the `standalone` profile. A
separate output directory lets you keep both packages.

```sh
sh crates/bevy_nexus3d/web/package-gallery.sh dist/nexus-gallery-standalone standalone
python3 -m http.server 8765 --bind 127.0.0.1 --directory dist/nexus-gallery-standalone
```

Both profiles run the same scene source at the same URLs. To switch
profiles in place, run the packager again with the same output directory.
It keeps the existing gallery until both builds and bundle generation
succeed, then installs the new pages and removes obsolete generated
bundles. A directory symlink can point to the package. Concurrent builds
take turns publishing to the resolved directory. Files outside the
generated gallery paths are preserved. Each scene also has an individual
Cargo example.

The [gallery previews](web/previews/) are downscaled WebP images from real
Bevy framebuffer captures. A crop can show the contact region while the
running scene retains its full camera view. To add a scene, register its standalone
Cargo example and shared gallery dispatch, add its route in
`web/package-gallery.sh` and card in `web/gallery-index.html`, and put
a HUD-free capture at `web/previews/<scene-slug>.webp`. The switcher
reads names and categories from those catalog cards.

The [public gallery](https://veoveoai.github.io/nexus/) is published from the
qualified shared package. With GitHub Actions selected as the repository's
Pages source, run these commands from the qualified source checkout. They
attach its existing package to a release and dispatch the Pages workflow
from the default `bevy-0.20.1` branch.

```sh
source_commit=$(git rev-parse HEAD)
tag=bevy-gallery-$(git rev-parse --short=7 "$source_commit")
archive=/tmp/bevy-gallery.tar.gz
COPYFILE_DISABLE=1 tar -C dist/nexus-gallery -czf "$archive" .
gh release create "$tag" "$archive" --repo VeoveoAI/nexus --target "$source_commit" \
    --prerelease --latest=false --title "Bevy gallery $tag" --notes "Qualified shared gallery package."
gh workflow run bevy-gallery-pages.yml --repo VeoveoAI/nexus --ref bevy-0.20.1 -f release_tag="$tag"
```

The [Erosion example](examples/scenes/erosion.rs) shows mixed water and sand
particles, one-way MPM geometry and fixed-tick emission through public types.
Select a `NexusMpmBoundary::Stick` or `::Separate { friction }` on a fixed
or, with initial velocity, a `NexusRigidBody::KinematicVelocity` entity.
To sample MPM positions and regions, configure
`NexusMpmSettings::particle_measurements` and request an observation for an
exact tick. Regions use stable append slots and optionally count particles
below a world-space plane. The capacity is 16 named positions and 4 regions
per observation. Use `--particle-measurements off` (or
`?particle-measurements=off`) to run a gallery probe without those transfers.


## Native reference

The original 64-box and hinge reference uses `NexusPlugin`, `NexusScene`,
`NexusBox` and the `NexusController` playback controls.

Nexus requires [cargo-gpu](https://github.com/Rust-GPU/cargo-gpu) 0.10.0 and its shader toolchain. The commands run from the Nexus workspace root.

```sh
cargo install cargo-gpu --version 0.10.0 --locked
cargo gpu install --shader-crate crates/nexus_rbd_shaders3d --auto-install-rust-toolchain
cargo run --locked --release -p bevy_nexus3d --features reference --bin nexus-bevy-reference
```

Space toggles Play/Pause, N advances one tick, R resets, and 1/2 select the jointed stack or reserved cuboid scene. In the reserved scene, I adds a box, D removes box 1, and U replaces box 100. The reference draws the scene in a Bevy window.

Pass `--probe jointed-stack` or `--probe reserved-slots` after the Cargo `--` to run the finite reference and emit a `NEXUS_BEVY_REPORT` JSON line. The window must be able to open on the native desktop.
Add `--screenshot /path/to/capture.png` to capture the completed native window.
The probe emits `NEXUS_BEVY_PROGRESS` JSON lines during the run and asks for
denser hinge observations in `jointed-stack`. Leave its window visible so the
probe can verify the final presented frame and capture it.
The GPU impulse hinge uses separate anchor and arm colliders. Nexus's impulse joints do not apply Rapier's joint contact suppression setting.

Check the adapter and its reference application with:

```sh
cargo clippy --locked -p bevy_nexus3d --features reference --all-targets --no-deps -- --deny warnings
cargo test --locked -p bevy_nexus3d --features reference --lib
cargo check --locked -p bevy_nexus3d --features reference --bin nexus-bevy-reference --target wasm32-unknown-unknown
```

## Browser reference

Use `wasm-bindgen-cli` 0.2.129, which matches the locked Rust dependency.

```sh
rustup target add wasm32-unknown-unknown
cargo install wasm-bindgen-cli --version 0.2.129 --locked
cargo build --locked --release -p bevy_nexus3d --features reference --bin nexus-bevy-reference --target wasm32-unknown-unknown
wasm-bindgen --target web --no-typescript --out-name nexus_bevy_reference --out-dir dist/nexus-bevy \
  target/wasm32-unknown-unknown/release/nexus-bevy-reference.wasm
cp crates/bevy_nexus3d/web/index.html dist/nexus-bevy/
python3 -m http.server 8765 --bind 127.0.0.1 --directory dist/nexus-bevy
```

Open `http://127.0.0.1:8765` in a WebGPU-capable browser. The page controls the Bevy app and reports its actual runtime state. The browser probe can read `window.nexusReference.status()` to capture tick-tagged poses, rendered instance projections, pair counters, selected GPU handles, and timing data.
