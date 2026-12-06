# Planar Nexus for Bevy 0.20.1

The [Dam break](examples/scenes/dam_break.rs) uses 80,000 water particles and five
rigid boundaries. The [Joint lattice](examples/scenes/joint_lattice.rs) connects
4,096 rectangles with 8,064 welded joints. [Dynamic insertion
(2D)](examples/scenes/dynamic_insertion_2d.rs) adds up to 20,000 balls and squares
to a running scene in fixed-tick batches.
[Compound colliders (2D)](examples/scenes/compound_colliders_2d.rs) drops 4,000
U-shaped bodies with three rectangle colliders each.

Add the fork to your app's `Cargo.toml` with the exact Bevy 0.20.1 pin.

```toml
[dependencies]
bevy = "=0.20.1"
bevy_nexus2d = { git = "https://github.com/VeoveoAI/nexus.git", branch = "bevy-0.20.1" }
```

Commit your app’s `Cargo.lock` to retain the resolved Nexus revision. The app uses the crates.io releases of
`khal` and `vortx`. Before the first build, follow the shader toolchain setup
below from the root of a Nexus checkout matching the lockfile revision. For local development,
replace `git` and `branch` with `path = "../nexus/crates/bevy_nexus2d"`, adjusted to
your checkout.

Add `NexusPhysicsPlugin` after Bevy's render plugins and configure the device
with `nexus_wgpu_settings()`. Use independent root entities carrying
`NexusRigidBody`, a planar `NexusCollider`, and their initial `Transform`.
Create colliders with `NexusCollider::rectangle(half_extents)` or
`NexusCollider::ball(radius)`. `NexusCollider::shape` stores the dimensions.
The optional `local_translation` and `local_angle` are relative to the body
origin. Free scenes support deterministic packet order for reserved
body additions and removals. The first fixed tick seals scenes with
`NexusJoint` or `NexusFixedJoint` entities, compound bodies, or rigid MPM boundaries. Place particle emission systems in
`NexusFixedInput` within `FixedUpdate` and send `NexusParticleBatch` messages
addressed by emitter entity.

Use a `NexusJoint` on its own entity to connect two body entities with local
anchors. Choose `NexusJointKind::Fixed`, `::Revolute { limits }`, or
`::Prismatic { axis, limits }`. Prismatic axes use Bevy’s `Dir2`. Add
`NexusPhysicsSettings::joint_capacity` for the scene’s total impulse joints.
The [first slider in Prismatic Joints](examples/scenes/prismatic_joints_2d.rs)
shows an authored axis and signed travel bounds. For a fixed joint, the simpler
`NexusFixedJoint` continues to accept two local anchors.

Compound roots can carry an inline collider and own direct `ChildOf`
entities with `NexusCollider` and a unit-scale local XY `Transform`.
The child transform composes with the collider-local translation and
angle. Without an inline collider the root needs at least one collider
child. Set `collider_capacity` separately from `body_capacity` and author
the entire compound before the first fixed tick. A shared Mesh2d uses the
same local geometry and one live GPU pose per body.

Attach `NexusVisual` and an ordinary `Mesh2d` to use the GPU pose material.
The material owns its own `MeshTag` and binding. Other mesh entities can
use standard `ColorMaterial` or a custom material independently. Use
`NexusPhysicsStatus::observe` for the latest pose selection or
`observe_at` to request a future tick before submission.
Enable the optional `gpu-timing` feature to sample solver GPU passes in your app.
The gallery includes it and provides the same [H and D diagnostics controls](../bevy_nexus3d/README.md#composable-rigid-bodies)
on native and Web.
Left drag pans and the wheel zooms. Hold **Shift** and drag with the **left
mouse button** to pull a dynamic body at the point you clicked. In material
examples the gesture steers a circular tool through the particles. Release
the button or Shift, press Escape, or leave the canvas to let go. Space pauses
or resumes, and N advances one fixed tick while paused.

To implement this in an app, add `NexusInteractionPlugin` after the physics
plugin. Convert the cursor to a world point with `Camera::viewport_to_world_2d`
and pass the `Vec2` to `NexusInteractions::request_pick`. On a movable hit,
spawn `NexusPointSpring::from_hit(hit, target)`, update `target` as the
pointer moves, and despawn the spring to release. For material interaction,
spawn `NexusParticleTool { target, radius }` and update its world-space
target. Its fixed-step center and velocity are available from
`NexusInteractions::particle_tool_status()`.
[Interaction design](../bevy_nexus3d/DESIGN.md#opt-in-gpu-picking-and-point-springs)

From the Nexus checkout root, install the Rust GPU compiler with
`cargo gpu install --shader-crate crates/nexus_rbd_shaders2d --auto-install-rust-toolchain`.
See the [3D adapter prerequisites](../bevy_nexus3d/README.md) for the
matching `cargo-gpu` and `wasm-bindgen-cli` versions.

```sh
cargo run --locked --release -p bevy_nexus2d --features gallery --example dam-break
cargo run --locked --release -p bevy_nexus2d --features gallery --example joint-lattice
cargo run --locked --release -p bevy_nexus2d --features gallery --example dynamic-insertion-2d
cargo run --locked --release -p bevy_nexus2d --features gallery --example compound-colliders-2d
```

Add `-- --probe-ticks 1,60,120 --fixed-per-frame 4 --screenshot /tmp/nexus-2d.png`
to run the same app at finite checkpoints. The probes emit
`NEXUS_GALLERY_REPORT` JSON with exact ticks, a shared-device check, draw capture,
and bounded observation bytes. The dam reports the extrema and the 99th
percentile bin of the particle front. The lattice reports two fixed pins
and the poses of a named pair of neighboring bodies. Dynamic insertion
reports body counts and named pose samples at `--probe-ticks 1,2,3,799,800`.
Add `--sample walls` or `sample=walls` on the web to sample the three
fixed body origins. The example reserves 20,016 body slots and 160,000
collision pairs up front. The upstream viewer can grow its pair reservation
on demand.
Compound colliders reports 4,003 bodies, 12,003 colliders, a 40,000-pair
reservation and four named body-origin samples. Try
`--probe-ticks 1,2,60,240,600` to measure its falling rows and early contacts.

[Polyline](examples/scenes/polyline.rs) drops 30,000 squares, capsules,
seeded convex polygons and balls onto the upstream folded terrain. It
reserves 200,000 pairs. Its visible rounded stroke follows the solver's
0.4 m radius around each segment.

```sh
cargo run --locked --release -p bevy_nexus2d --features gallery --example polyline -- --probe-ticks 1,2,3,15,30,60,120,240,300,600
```

Prepare a `NexusCollisionGeometry` once for each convex polygon or fixed
polyline. Use `NexusCollider::shared(geometry)` and clone the descriptor
to reuse it. `NexusCollider` and `NexusColliderShape` implement `Clone`.
Shared-geometry worlds seal at the first tick. The gallery's
`collision_geometry` status reports the actual shared packing counts.
Bevy visual meshes remain independently authored.

The [portable gallery catalog](../bevy_nexus3d/README.md#package-the-gallery)
includes all 11 upstream single-world planar rigid examples. Run a standalone
scene with the same gallery feature and its route name. The original
[Fixed Joints](examples/scenes/fixed_joints_2d.rs) uses 160,000 balls across
64 grids. Joint Lattice retains the smaller stress fixture.

Browser build and checkout instructions use the same gallery page.

```sh
example=dam-break
destination="dist/nexus-gallery/${example}"
cargo build --locked --release -p bevy_nexus2d --features gallery --example "${example}" --target wasm32-unknown-unknown
wasm-bindgen --target web --no-typescript --out-name nexus_gallery --out-dir "${destination}" \
  "target/wasm32-unknown-unknown/release/examples/${example}.wasm"
cp crates/bevy_nexus3d/web/gallery.html "${destination}/index.html"
python3 -m http.server 8765 --bind 127.0.0.1 --directory "${destination}"
```

Use `?probe-ticks=1,60,120&fixed-per-frame=4` to obtain identical checkpoint
requests from a WebGPU-capable browser. The page provides
`window.nexusGallery.status()`.

The [gallery packager](../bevy_nexus3d/README.md#package-the-gallery)
builds all planar and 3D examples under one local index.


The [Hourglass](examples/scenes/hourglass.rs) demonstrates an opt-in particle
measurement with a below-plane count. [Sand](examples/scenes/sand_2d.rs)
uses fixed and kinematic one-way boundaries. Sand, Elasticity and Elastic
Cut each use the registered upstream 490,000-particle populations.
