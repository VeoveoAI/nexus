# Veoveo Nexus fork

Upstream: https://github.com/dimforge/nexus

Base revision: `c94e14bd1a8a20408a1fb159364b57a5347c0198` (Nexus 0.7.0).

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
Bevy runtime use the same submission implementation. Appending continuum
particles preserves the live buffers for coupled rigid boundaries.

The packed multibody shaders use stepped iteration and bounded ancestry reads
to satisfy browser WGSL barrier validation. The original Kiss3d examples remain
the reference for scene topology, physical settings and behavior at matched ticks.
