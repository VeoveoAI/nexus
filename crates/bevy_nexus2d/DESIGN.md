# Planar Nexus for Bevy 0.20.1

The planar package operates Nexus 2D on the device and queue supplied by
Bevy. It records each app fixed iteration after deferred commands, with
one sealed rigid-body and joint topology and batched particle emissions.
The packet uses the elapsed fixed-clock delta for that iteration. A change
to the configured timestep applies from the next iteration, even during
catch-up. Body poses use planar positions and angles. After the first tick,
the adapter checks changed entities against the sealed authored body and
joint descriptors. Changes to actual membership or physical descriptors
stop the runtime with an explicit error. Incomplete helper entities and
transient authoring that leaves the same effective topology are allowed.
Removing a required component, including Transform, from a sealed body
changes its membership. Particle append is capacity checked before mutation. A particle population remains live
when its emitter entity disappears.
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
Nexus owns the material binding and tag for each NexusVisual entity.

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
