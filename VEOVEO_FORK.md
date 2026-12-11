# Veoveo Nexus fork

Upstream: https://github.com/dimforge/nexus

Base revision: `5a3ebf40cfbe67a61d1326ac01bf3abba18c8ba2`.

The optional `bevy_nexus3d` and `bevy_nexus2d` workspace crates target
**Bevy =0.20.1**. Both share Bevy's WebGPU device and queue and use the app's
fixed clock. Bodies and joint endpoints have Bevy entity identities. Applications
can project selected GPU state back to the CPU at a recorded physics tick.
[3D adapter](crates/bevy_nexus3d/DESIGN.md) and [planar adapter](crates/bevy_nexus2d/DESIGN.md)

Bevy dependencies live in those two crates. The fork exposes Nexus's GPU
coloring convergence flag for interval checks and accepts explicit local
collider poses during incremental insertion. Dense scenes can raise the
Topo-GC round budget independently of the solver color reservation.
The simulation pipeline can
submit from a synchronous Bevy render system. Existing async callers and the
Bevy runtime use the same built-in solver submission implementation. TileLang
and other custom drivers use the async API. Bevy stores the built-in pipeline
without a custom driver. It can coexist with a viewer using an app-local async
driver in the same Cargo dependency graph. Appending continuum
particles preserves the live buffers for coupled rigid boundaries.

The packed multibody shaders use stepped iteration and bounded ancestry reads
to satisfy browser WGSL barrier validation. The original Kiss3d examples remain
the reference for scene topology, physical settings and behavior at matched ticks.

The [browser gallery](crates/bevy_nexus3d/README.md#package-the-gallery)
packages 68 scenes with one shared WASM module per dimension by default.
The [robot examples](crates/bevy_nexus3d/README.md#robot-assets) load model
descriptions and meshes through Bevy's asset system on desktop and web.
The `standalone` profile packages a bundle per scene. Each scene retains its
own Cargo example and its gallery URL in either profile.
