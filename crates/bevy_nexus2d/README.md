# Planar Nexus for Bevy 0.20.1

The [Dam break](examples/dam_break.rs) uses 80,000 water particles and five
rigid boundaries. The [Joint lattice](examples/joint_lattice.rs) connects
4,096 rectangles with 8,064 welded joints. Install the
[Nexus shader toolchain](../../README.md#prerequisites) before building.
For a consuming app, set the local dependency path to your checkout.

```toml
[dependencies]
bevy = "=0.20.1"
bevy_nexus2d = { path = "../nexus/crates/bevy_nexus2d" }
```

Add `NexusPhysicsPlugin` after Bevy's render plugins and configure the device
with `nexus_wgpu_settings()`. Use independent root entities carrying
`NexusRigidBody`, a planar `NexusCollider`, and their initial `Transform`.
Author `NexusFixedJoint` entities with planar local anchor positions. The
first fixed tick seals rigid topology. Place particle emission systems in
`NexusFixedInput` within `FixedUpdate` and send `NexusParticleBatch` messages
addressed by emitter entity.

Attach `NexusVisual` and an ordinary `Mesh2d` to use the GPU pose material.
The material owns its own `MeshTag` and binding. Other mesh entities can
use standard `ColorMaterial` or a custom material independently. Use
`NexusPhysicsStatus::observe` for the latest pose selection or
`observe_at` to request a future tick before submission.

From the workspace root, install the Rust GPU compiler with
`cargo gpu install --shader-crate crates/nexus_rbd_shaders2d --auto-install-rust-toolchain`.
See the [3D adapter prerequisites](../bevy_nexus3d/README.md) for the
matching `cargo-gpu` and `wasm-bindgen-cli` versions.

```sh
cargo run --locked --release -p bevy_nexus2d --features gallery --example dam-break
cargo run --locked --release -p bevy_nexus2d --features gallery --example joint-lattice
```

Add `-- --probe-ticks 1,60,120 --fixed-per-frame 4 --screenshot /tmp/nexus-2d.png`
to run the same app at finite checkpoints. The probes emit
`NEXUS_GALLERY_REPORT` JSON with exact ticks, a shared-device check, draw capture,
and bounded observation bytes. The dam reports the extrema and the 99th
percentile bin of the particle front. The lattice reports two fixed pins
and the poses of a named pair of neighboring bodies.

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

The [six-example gallery](../bevy_nexus3d/README.md#package-the-six-example-gallery)
packages these two examples and the four 3D examples under one local index.
