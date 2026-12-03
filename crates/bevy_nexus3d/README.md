# Nexus for Bevy 0.20.1

`bevy_nexus3d` runs Nexus physics for entities in a Bevy 0.20.1 app.
Spawn a body and collider with `Commands`, choose a mesh and material for its
appearance, and drive gameplay in `FixedUpdate`. The plugin shares Bevy's
WebGPU device and queue. Nexus owns the live poses used for drawing.
[Adapter design](DESIGN.md)

For an app outside the Nexus workspace, check out this fork and add the adapter
to your app's `Cargo.toml`. Adjust the path for your checkout.

```toml
[dependencies]
bevy = "=0.20.1"
bevy_nexus3d = { path = "../nexus/crates/bevy_nexus3d", features = ["mesh"] }
```

The consuming app resolves its own lockfile. Its WebGPU dependencies are
available from crates.io. Install the shader toolchain below before building.

## Composable rigid bodies

Add `NexusPhysicsPlugin` after Bevy's render plugins and use
`nexus_wgpu_settings()` in `RenderPlugin`. Spawn bodies with `NexusRigidBody`,
`NexusCollider`, and their initial `Transform`. Schedule systems that spawn
or remove bodies in the `NexusFixedInput` set of `FixedUpdate`. Bevy's
`Time<Fixed>` controls the simulation frequency. Use
`NexusPhysicsStatus::observe` for asynchronous observations of up to four
entities, tagged with the actual physics tick.

Enable the `mesh` feature in an application to display physics entities
with `NexusVisual`, `Mesh3d`, and ordinary Bevy material handles. This path
uses Bevy GPU mesh preprocessing. Body transforms remain GPU-resident.
The examples use the separate `gallery` feature for window and probe tooling.
In [Dynamic insertion](examples/dynamic_insertion.rs) one fixed-update system
spawns a batch of balls and boxes. In [Box pile](examples/box_pile.rs) a
startup system uses the same components to create the entire stack.

After installing the shader toolchain below, run either example from the
workspace root.

```sh
cargo run --locked --release -p bevy_nexus3d --features gallery --example dynamic-insertion
cargo run --locked --release -p bevy_nexus3d --features gallery --example box-pile
```

Use `-- --probe-ticks 1,2,3,999,1000 --fixed-per-frame 4 --screenshot /tmp/dynamic.png`
for a finite native Dynamic insertion run. The examples emit a
`NEXUS_GALLERY_REPORT` with actual checkpoint receipts, selected poses,
health, timing, and the final captured window size. The probe pauses at each
checkpoint and resumes after receiving the corresponding asynchronous observation.
Box pile additionally reduces body-origin bounds on the GPU.

To run either example in a browser, set `example` to its Cargo example name.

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
