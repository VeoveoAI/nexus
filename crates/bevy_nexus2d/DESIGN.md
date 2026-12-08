# Planar Nexus for Bevy 0.20.1

Planar examples share the spatial adapter's interaction contract. A world
point selects the live dynamic body under the cursor, including a compound's
parent. The grab point supplies planar force and angular impulse. In material
scenes a pointer-controlled circular boundary lets the user push particles.
The gallery uses the same gesture and release rules in both dimensions.

The planar adapter shares the spatial adapter's contract for per-particle
materials, fixed-tick emission, fixed and velocity-driven kinematic one-way boundaries and
opt-in particle measurements. A planar body has one angular velocity around
the view's Z axis. The upstream Hourglass defines its neck at world Y = 0,
so two exact counts below that plane measure net particle transfer between
the chambers. [Material point examples and application API](../bevy_nexus3d/DESIGN.md#material-point-examples-and-application-api)

Planar and spatial MPM use the same browser WebGPU submission policy. An
untimed tick with no active particle tool records all substeps in one encoder.
The solver, coupled boundaries and selected observations keep their tick order.

The planar package operates Nexus 2D on the device and queue supplied by
Bevy. It records each app fixed iteration after deferred commands. The
packet uses the elapsed fixed-clock delta for that iteration. A change
to the configured timestep applies from the next iteration, even during
catch-up. Body poses use planar positions and angles.

Free rigid-body scenes reserve one slot per body and use one rectangle
or ball collider on each body root. The `NexusCollider::rectangle` and
`NexusCollider::ball` constructors select a `NexusColliderShape`.
Collider dimensions are in world units and independent of visual scale.
Collider-local translation and angle start at zero. Inline colliders compose
that pose with the body origin. A compound root may also own direct
`ChildOf` entities with `NexusCollider` and a local unit-scale planar
`Transform`. The child transform composes before the collider-local pose.
A root can use an inline collider, collider children, or both. A compound
has one body pose and independent authored collider slots. A dynamic root
needs at least one positive-density collider. The Dynamic insertion example
bakes its static collider offsets into the meshes. The Compound colliders
example merges three rectangles into a shared Mesh2d and uses the GPU
body origin for all three parts.
Adding or removing a complete body at a fixed boundary updates the reserved
GPU state in place. The adapter checks the whole packet before mutation.
Replacing live physical properties is rejected. A removed collider or
Transform ends that physical incarnation. Reattaching it in a later
tick adds a new body. An exact observation reports the body incarnation
sampled at its tagged tick even if the entity is edited during mapping.

A scene with startup joints, collider children or MPM boundaries seals its
rigid topology on the first tick. The adapter checks child removal,
reparenting or component replacement against the sealed descriptors before
submitting that tick. Mutable writes to a child `Transform` do not resync
its physics; only explicit `Transform` replacement refreshes its authored
local pose. Incomplete unrelated helpers and transient edits that leave
the same effective topology are allowed. Roots remain unparented. A fixed or
velocity-driven MPM boundary retains one inline collider. Particle append is capacity
checked before mutation. A particle population remains live when its
emitter entity disappears.
Body and collider reservations are checked separately before GPU mutation.
`collider_capacity` defaults to `body_capacity`. Reservations are captured
once at plugin startup. Free-body updates remain proportional to changed
entities, and unchanged fixed ticks do not traverse collider hierarchies.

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

The WASM adapter opts into the rigid solver's bounded asynchronous scheduling
feedback while keeping pair and color allocations fixed. It follows the same
[feedback rules](../bevy_nexus3d/DESIGN.md#rigid-solver-scheduling-feedback)
as the spatial adapter. Native fixed reservations leave this feedback off.

Planar gallery apps use the same optional diagnostics HUD and sampled GPU
solver timing as the 3D gallery. The shared design specifies the clock,
status fields, and HUD-free qualification capture. [Gallery diagnostics](../bevy_nexus3d/DESIGN.md#next-milestone-for-the-bevy-api)
Ordinary browser playback uses the shared one-timestep virtual delta cap.
Explicit fixed-per-frame and finite probes use their existing clocks.

The Compound colliders example follows `rbd_compound2.rs`. It inserts the
floor and right and left walls, then authors 200 rows of 20 U-shaped bodies
with an inline base and two direct collider children in upstream order.
The reservations are 4,003 bodies, 12,003 colliders and 40,000 pairs. Exact
probes name the bodies at `(column, row)` coordinates `(10, 0)`, `(10, 1)`,
`(10, 100)` and `(10, 199)`.

A `NexusCollisionGeometry` is an owned, validated immutable Parry shape
shared by cloning a collider descriptor. `NexusCollider` and
`NexusColliderShape` implement `Clone`. The primitive cases stay inline.
Shared geometry requires a sealed startup topology. Surface meshes/polylines
are fixed colliders. The preflight rejects unsupported shapes, invalid
geometry and capacity violations before building the solver state. The
finalized `RbdState::from_rapier` path uploads local vertices and indices as
read-only storage, shares ranges by Parry allocation identity, and keeps
the transform and contact state per collider. It records packed and
referenced shape counts and logical element counts once at startup.
Both terrain examples reserve 200,000 pair candidates for fixed-budget
execution.

The Polyline gallery example ports the upstream fixed 40-point terrain
and 30,000 falling bodies. Immutable polyline and seeded convex geometry
can be prepared once and shared by authored colliders. The finalization
path reuses backing vertex and index data while per-collider pose and
contact state remain separate. Geometry-backed scenes seal at startup
and validate missing, unsupported or invalid geometry before simulation.
The same authored local coordinates supply the Bevy terrain and object
meshes. The initial orthographic view includes the full spawn column and
the terrain trough and endpoints. Pan and zoom remain available for
inspecting contacts. The default box, capsule, hull and ball observations sample
`(column, row)` coordinates `(50, 0)`, `(51, 1)`, `(49, 2)` and `(52, 3)`.
Planar and spatial grabbing share the [selection and fixed-step interaction contract](../bevy_nexus3d/DESIGN.md#opt-in-gpu-picking-and-point-springs).

## Portable rigid-body catalog

The planar gallery covers the 11 single-world rigid scenes from
[`all_examples2.rs`](../examples2d/all_examples2.rs) at upstream
`5a3ebf40cfbe67a61d1326ac01bf3abba18c8ba2`. The Balls, Boxes, Boxes & balls,
Pyramid, Primitives, Spherical Joints, Prismatic Joints and Fixed Joints
examples add to the existing Dynamic insertion, Compound and Polyline routes.
The existing Joint Lattice remains a separate example from the upstream
stress registry. Fixed Joints authors the ordinary upstream array of 64
50-by-50 grids rather than the 64-by-64 stress lattice.

Apps author ordinary immutable `NexusJoint` components with two remappable
Bevy entities, planar local anchors, and a typed fixed, revolute or prismatic
joint. Revolute and prismatic joints support optional limits. Prismatic
axes use Bevy’s normalized planar `Dir2`. A planar revolute joint supplies the upstream
“Spherical Joints” grid constraint. One joint entity describes one impulse
joint. `NexusFixedJoint` continues to author a fixed joint with two local
anchors. Joint components are normalized to one descriptor at the first
fixed boundary. Missing endpoints, a joint to itself, two joint components on one entity,
and invalid anchors or limits fail before GPU topology is committed.
As with body topology, an unchanged replacement or a transient command
coalesces within one fixed boundary.

Each example retains the upstream iteration order, world-space transforms,
local anchors, shape generators and launch settings, and reuses actual
Bevy geometry and material handles across the population. Exact checkpoints
identify representative bodies and connected pairs. Reservations include
fixed pair-storage headroom where measured demand requires it. Native and
browser launches share each scene's authoring systems and the standard
gallery controls, diagnostics, and pointer-grab plugin.

Large starting contact graphs can require more Topo-GC search rounds than
the reserved solver palette. Planar settings expose the same optional
`solver_coloring_round_floor` as the spatial adapter, sampled at startup.
The ordinary budget and palette allocation are preserved by default. The
Pyramid scene uses a 256-round floor because its first fixed tick begins
with 160,000 pair candidates. Dense bin examples can also need a wider
palette after the bodies land. Balls reserves 63 colors, Boxes 63 with
a 128-round floor and 450,000 pair slots, and Boxes & Balls 63 with a
64-round floor. The shared diagnostics report the configured palette and
actual scheduled rounds.

On WASM, planar Topo-GC uses the same GPU-guarded positive dispatches as
the [spatial adapter](../bevy_nexus3d/DESIGN.md#browser-topo-gc-dispatches).
Each active round covers the actual GPU contact range, including polylines
and composite shapes, even with a stale or zero host feedback count. The
GPU convergence and skipped-constraint audits retain their existing meaning.

The browser uses the shared
[exact LBVH sort grids](../bevy_nexus3d/DESIGN.md#browser-radix-sort-dispatches).
The two dimensions retain the same sort order and native dispatch path.
The shared [hub dispatch plan](../bevy_nexus3d/DESIGN.md#browser-mass-splitting-dispatches)
also retains the live GPU hub topology, including when the slot pool fills.
The [contact-list grids](../bevy_nexus3d/DESIGN.md#browser-grids-for-contact-lists)
also distinguish the analytic candidates from the deferred Polyline and
convex work lists and cover each current GPU extent independently.



The planar tick audit checks three independent conditions in the existing
GPU pass. It compares the broad-phase candidate count to its reservation,
checks the Topo-GC convergence flag, and measures the active constraints
sent to the last, unsolved bucket. That bucket's count is the difference
between the last two exclusive bucket ends. A confirmed coloring can still
send constraints to the unsolved bucket if its colors exceed the solver
palette. The audit retains each condition's first failing tick and the peak
unsolved count since startup. Exact and periodic observations copy the
28-byte health record along with any requested body or particle samples.
An observed failure stops further submissions and reports the earliest
invalid tick and all reasons that first failed on that tick. Empty ticks
advance the audit clock only. Inert rigid worlds still track pair demand
and skip color checks because their solver does not refresh those buffers.
The fixed planar reservations keep the audit bound to the same GPU storage
for live free bodies and sealed compound, joint or MPM worlds with rigid
contacts. The check adds no GPU dispatch or CPU constraint readback.

## Planar stress gallery

The gallery stress routes reuse the renderer-independent recipes and collision
class assignment from the pinned Dimforge stress registry. Bevy owns the
authoring systems, entities, presentation and launch controls. The original
viewer retains its own conversion and simulation loop. Both paths preserve the
recipe's body and joint order, full widths, transforms, velocities, density,
Y-up gravity of −10 and the square-root friction coefficients with Multiply
combination. Jointed neighbors and explicit exclusions retain the original
round-robin class masks, including their effects on other members of a class.

The Wrecking Ball 4k pilot starts with the floor, then the 100×40 staggered
wall and a heavy moving block. Exact snapshots name the floor, projectile,
impact-row brick and upper brick. Its ordinary body updates and camera controls
use the public adapter. Stress routes reserve fixed pair and color budgets for
qualification and publish the effective capacity and any failed interval.
A reservation beyond the device's supported pair storage is rejected before
building the scene's GPU state. The 400×100 Wrecking Ball uses a 512-round
coloring floor with 63 solver colors and 220,000 pair slots. Metal at 256
rounds left active contacts unsolved at the first tick. The direct matched
512-round control cleared the convergence and skipped-contact checks through
tick 120 with the same palette and pair capacity.

The full planar stress catalog adds the 50-, 100- and 200-row pyramids,
three sizes of seeded Box Rain, the 320×320 and 512×512 welded lattices,
and the 400×100 Wrecking Ball. All use the same Bevy authoring systems and
startup-only recipe ownership. The original 64×64 gallery entry remains
available. Each new route keeps its native Cargo example, shared web entry,
four named physics samples and a versioned Rust source link to its recipe
configuration and Bevy authoring.
