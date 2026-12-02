# Nexus for Bevy 0.20.1

`bevy_nexus3d` connects Nexus 3D rigid bodies to Bevy's WebGPU device and queue. Add `NexusPlugin` after Bevy's render plugins, configure the device with `nexus_wgpu_settings()`, and use `NexusScene` and `NexusBox` to describe a world. `NexusController` accepts playback commands and bounded observations. See [the design](DESIGN.md) for the scene, scheduling, GPU ownership, and lifecycle contracts.

For an app outside the Nexus workspace, add `bevy_nexus3d` as a path dependency
from a checkout of this fork at the desired commit. A consuming workspace uses
its own Cargo patches and lockfile. To reproduce the qualified Khal and Vortx
sources, copy the six active `[patch.crates-io]` entries into the consumer's root
manifest and verify the resolved sources in its `Cargo.lock`. [Nexus workspace manifest](../../Cargo.toml)

## Native reference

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
