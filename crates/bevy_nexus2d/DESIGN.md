# Planar Nexus for Bevy 0.20.1

The planar package operates Nexus 2D on the device and queue supplied by
Bevy. It records each app fixed iteration after deferred commands. The
packet uses the elapsed fixed-clock delta for that iteration. A change
to the configured timestep applies from the next iteration, even during
catch-up. Body poses use planar positions and angles.

Free rigid-body scenes reserve one slot per body and use one rectangle
or ball collider on each body root. The `NexusCollider::rectangle` and
`NexusCollider::ball` constructors select a `NexusColliderShape`.
Collider dimensions are in world units and independent of visual scale.
The optional planar collider-local translation and angle compose with the
body origin. Both start at zero. Mesh geometry or visual scale do not
change that collider-local pose. The Dynamic insertion example bakes the
static collider offsets into its wall meshes so mesh and collision geometry
share a body origin.
Adding or removing a complete body at a fixed boundary updates the reserved
GPU state in place. The adapter checks the whole packet before mutation.
Replacing live physical properties is rejected. A removed collider or
Transform ends that physical incarnation. Reattaching it in a later
tick adds a new body. An exact observation reports the body incarnation
sampled at its tagged tick even if the entity is edited during mapping.

A scene with startup joints or MPM boundaries seals its rigid topology
on the first tick. A changed body or joint is checked against the sealed
descriptors. Incomplete unrelated helpers and transient edits that leave
the same effective topology are allowed. Particle append is capacity
checked before mutation. A particle population remains live when its
emitter entity disappears.
Reservations are captured once at plugin startup.

Use ordinary Mesh2d entities. The Nexus presentation material reads the
solver's pose buffer using stable MeshTag slots. It leaves standard
ColorMaterial available for ordinary independent 2D visuals. The material
uses Bevy's WESL shader modules. Particle presentation reuses Nexus's
GPU conversion and Bevy's Core2d schedule. Each participating Core2d view
draws the same particle population inside its extracted camera viewport,
including the viewport depth range. Particle populations are shared across
the planar views. Physics and drawing do not
map whole pose or particle buffers.
Nexus owns the material binding and tag for each NexusVisual entity. Free
scenes share one reserved pose buffer. The render world patches each moved
or retired Nexus-owned Bevy mesh tag before mesh batching on the same frame
as the GPU slot edit. The main world consumes only changed body slots for
tag reassignment. Until extraction acknowledges them, those render tags
remain authoritative. A remapped survivor keeps the same entity and
material. The particle and rigid rendering passes leave independent
materials and tags alone. An invalid pose tag clips a retired visual even
before its main-world material binding is removed.

An observation is an asynchronous copy tagged with the exact submitted
tick. It can contain up to four selected body poses. Optional surge-front
measurement uses a GPU histogram and exact extrema, with a declared bin
width and explicit handling of nonfinite and out-of-range positions.
The finite app checkpoints acquire one final framebuffer screenshot
independently of the selective physics observations.
An exact observation reserves one future tick and a selection. The runtime
queues its copy before advancing past that tick, even if a previous
observation still occupies the staging buffer.

Planar gallery apps use the same optional diagnostics HUD and sampled GPU
solver timing as the 3D gallery. The shared design specifies the clock,
status fields, and HUD-free qualification capture. [Gallery diagnostics](../bevy_nexus3d/DESIGN.md#next-milestone-for-the-bevy-api)
