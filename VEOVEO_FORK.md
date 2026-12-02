# Veoveo Nexus fork

Upstream: https://github.com/dimforge/nexus

Base revision: `c94e14bd1a8a20408a1fb159364b57a5347c0198` (Nexus 0.7.0).

This fork adds an optional `bevy_nexus3d` workspace crate for **Bevy =0.20.1**.
Its owner is [the adapter design](crates/bevy_nexus3d/DESIGN.md). It shares Bevy's
WebGPU device and queue with Nexus, keeps live poses on the GPU for drawing,
and exposes explicit fixed-tick controls and bounded observations.

Bevy dependencies stay in the adapter. Existing Nexus physics modules and the
Kiss3d viewer retain their independent responsibilities. Older Bevy versions
have no compatibility support. The sole core API addition exposes the existing
GPU coloring convergence flag for interval qualification without changing solver
behavior. The packed multibody dynamics shaders use explicit stepped iteration
and the existing GPU indexing helper for a bounded ancestry mask. This avoids
compiler-generated exits that fail browser WGSL barrier uniformity checks while
preserving each lane's work and the solver's synchronization. Historical
Wgsparkl source is used as a research reference.
