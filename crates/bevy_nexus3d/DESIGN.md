# Bevy Nexus 3D adapter

## Robot assets

The optional robot loader reads URDF and MJCF through Bevy's AssetServer.
URDF and MJCF describe articulation, collisions, and link-local visual
references. The loader resolves includes and references relative to the
document's Bevy asset source on native and WebAssembly. Bevy's glTF loader
owns GLB decoding, mesh and StandardMaterial handles, and texture dependencies.
Visuals use Bevy's mesh and material components. All primitives on a rigid
link follow one Nexus body through the existing GPU pose path. Separate
material regions do not require extra bodies or per-frame CPU pose readback.

The gallery packages one static GLB per reusable link visual, in the link's
coordinate system. Offline conversion preserves the manufacturer's OpenArm
material regions and the Menagerie A1 trunk UVs and image. The gallery's
GLB references are for Bevy consumption. Original robot packages remain
the interchange sources for other robotics tools.

Rapier converts parsed links, inertials, joint frames, limits and MJCF
position actuators. The robot spawns as a sealed set of ordinary Nexus body,
collider and multibody joint entities before the first fixed tick. Robot
metadata supplies explicitly imported mass properties and initial scalar
joint state. OpenArm uses separate convex collision meshes for picking
with self-collisions disabled. Unitree A1 uses its authored primitive
collision geoms, home keyframe and position actuators. A bounded floor
represents its scene's plane. Visual detail cannot change physical inertia,
picking shapes or joint topology.

The gallery requests the robot in Bevy's startup schedule and waits for the
asset and its recursive dependencies after Bevy's asset tracking systems.
It reads the retained load state so a completion or failure remains visible
even if the corresponding message has expired. The camera and HUD are live
during loading while the fixed clock stays paused.

Robot applications send `NexusRobotMotorTarget` messages for existing motor
axes on imported joint entities. Fixed input records each request with its
tick. The render world validates the joint, axis and target against the
sealed articulation, then updates targets before stepping. Several changes
to one environment share one upload, and unchanged targets do not upload.
This updates motors without rebuilding the articulation or setting poses.

## Material point examples and application API

The registered MPM scenes in the two upstream example catalogs define the
gallery's material models, particle distributions, colliders, fixed-step
inputs and physical units. Each scene has a standalone Cargo entry point
and a stable gallery URL. The full gallery packages a WASM runner per
dimension by default, each with one diagnostics export. Pages reuse the
module for their dimension. The explicit standalone packaging profile
generates one bundle per scene. Both profiles use the same scene functions
and URLs. An application can construct the same physics with public
adapter types from a separate Cargo workspace.

An emitter submits a batch in the fixed input set. Each particle carries
its material, initial velocity, group and individual boundary friction into
Nexus. Each exact tick consumes its batches once, before that tick's solve.
Multiple materials and render groups share one GPU population. One-way
boundaries use `NexusMpmBoundary::Stick` or `NexusMpmBoundary::Separate { friction }`.
A velocity-driven boundary uses `NexusRigidBody::KinematicVelocity` with an
immutable `NexusInitialVelocity`. This mode requires one inline coupled
collider. Its velocity belongs to MPM, which writes the solved pose back to RBD. Nexus advances the body and supplies
its pose to rendering. A spatial triangle surface used for MPM preserves
the authored winding, orientation flags and collider-local pose. Its visual
mesh uses the same triangles.

Applications can request compact measurements at a specified physics tick.
Selected particles and bounded GPU reductions support measurements such as
beam-tip deflection, passage through an opening and displacement of a
material group. Each result identifies the tick, selected population and
mapped byte count. Drawing, interacting with the camera and viewing the
diagnostics HUD all work with observations disabled.

On browser WebGPU, the built-in MPM pipeline records an untimed tick in one
command encoder when the particle tool is inactive. It still dispatches every
configured substep in order with the same grid and particle index buffer
swaps. Tick parameters are uploaded before recording and coupled body pose
writeback and observations follow submission. Timing samples keep their
per-substep pass boundaries and resolves. The moving particle tool keeps its
per-substep upload and submission because each dispatch needs a different pose.
Native execution and captured compute graphs use their existing paths.

Sparse-grid sort on browser WebGPU uses bounded direct launches for
neighbor-header lookup and the copies between active block headers and prefix
sum storage. Each lane strides over the actual GPU active count, including
blocks beyond the launch width. Empty grids perform no per-block writes.
Block activation, particle transfers and native grid selection keep their
existing indirect dispatches.

Both dimensions build embedded SPIR-V from the shared `src_rbd_shaders` and
`src_mpm_shaders` trees. Host build scripts track those directories so an
incremental build re-embeds the kernels when their source changes. MPM also
tracks the rigid shader directory because its coupled-boundary shaders use
that code.

The WebGPU adapter uses Bevy's device and queue on every supported platform.
The upstream TileLang rigid-body runtime has its own execution and viewer
integration. It adds no Python or TileLang dependency to Bevy applications.
Both Bevy dimensions store `BuiltInNexusPipeline` in the render world. An
application enabling the upstream `custom-solver` feature elsewhere may still
use a thread-local async driver with the upstream `NexusPipeline`.

Applications use `NexusPhysicsPlugin` to author physics on Bevy entities and
drive the solver with the app's fixed clock. The [gallery API](#next-milestone-for-the-bevy-api)
describes that contract for bodies, visuals, joints and particles. The
original `NexusPlugin` runs the 64-box and hinge reference with generation-based
reset and playback controls. The sections from GPU ownership through reference
diagnostics describe that first integration.

## Responsibility and dependency boundary

`bevy_nexus3d` integrates Nexus rigid-body physics with **Bevy exactly 0.20.1**.
Its Cargo dependency is pinned with `=0.20.1`. Older Bevy releases have no
compatibility branches, shims, feature flags or test matrix.

The adapter is an optional workspace crate over `nexus_rbd3d`. Nexus's solver, its other consumers
and its Kiss3d viewer do not depend on Bevy. The initial physical model is Nexus
3D rigid bodies through its WebGpu backend, both natively and in the browser.
Nexus's direct Metal, CUDA and CPU backends are not interchangeable selections
for this shared-device rendering path. wgpu may itself use Metal on macOS.

Bevy owns application entities, input, cameras and rendering. Nexus owns live
physical poses, velocities and constraints. Rapier builders describe Nexus input;
they do not promise Rapier's complete runtime API, queries or event semantics.
The adapter exposes only operations it implements against Nexus and reports an
explicit error for unsupported operations.

## GPU ownership and execution

The renderer creates one wgpu instance, adapter, device and queue. The adapter
initializes khal's `WebGpu::from_device` using those Bevy handles. Required
features and limits are configured before device creation and checked against
the selected adapter. Initialization failures are visible application errors.
There is no second simulation device or automatic CPU simulation fallback.

One runtime owner serializes Nexus state mutations. Main-world input describes
authored scene changes and bounded tick requests; render-world processing consumes
each request once, tagged with scene generation and request sequence. GPU work is
ordered on the shared queue:

1. Apply supported scene/control changes at a tick boundary.
2. Encode and submit the requested fixed physics steps.
3. Convert final body-origin poses and body-local visual offsets into the
   adapter-owned instance buffer on the GPU.
4. Draw those instances in Bevy after the conversion submission.

Separate command buffers are allowed. The contract does not require borrowing
Bevy's internal command encoder through khal. Initialization/finalization and
readback remain asynchronous on WASM; the page never uses blocking `block_on`
to wait for a browser GPU future. Native and browser paths preserve the same
physical tick and command semantics.

The adapter preserves Nexus's pipeline initialization, capacity management and
error reporting responsibilities. Its one-cuboid-per-body contract uses a fixed
broad-pair allocation sized for all unordered pairs under the declared body limit,
plus one sentinel slot. Cuboid pairs use the direct narrow phase and a single
manifold slot per pair. Hinge constraints occupy separate impulse-joint storage.
The fixed coloring iteration budget is checked separately. The adapter reads
Nexus's broad pair counter and Topo-GC convergence flag on the GPU after each
submitted tick. A GPU accumulator retains the first invalid tick, before later
steps can overwrite either counter. A periodic compact readback reports that
interval result alongside selected poses. An overflow or an unconverged flag
invalidates the interval and stops advancement.

Nexus initializes its complete rigid-body shader suite, including packed
multibody dynamics kernels that this fixture's impulse hinge does not dispatch.
The fork preserves the kernels' workgroup barriers. Lane-strided iteration and
ancestry-bitmask reads use existing shader-safe primitives to avoid implicit
invocation exits ahead of a barrier. This preserves work assignment and
arithmetic order. Browser qualification validates the translated WGSL under
normal WebGPU validation.

## Time, pause and reset

Physical time is an integer tick and a configured fixed step duration, independent
of rendered frames. Requests contain a bounded number of ticks. Play requests
bounded advancement; pause stops new advancement; step advances exactly one tick
when ready. Pending work is bounded, and backgrounding does not accumulate
unbounded catch-up. A completed tick means submitted physics work with an explicit
observation completion boundary when CPU consumers require measured results.

Reset starts a new scene generation and reconstructs the authored initial state.
Old commands and readbacks cannot apply to the new generation. Reset is not a
claim of full solver checkpoint/resume or cross-device bitwise determinism.

Reset immediately retires the previous authored snapshot along with its
generation. The main world captures the new generation's authored entities in
Bevy's `Last` schedule after deferred commands from `Update` and `PostUpdate`
have been applied. It captures even an unchanged scene on reset. Publication
is conditional on the captured generation still being current. The renderer
waits for that publication before constructing the new physical scene.
This ordering also supports applications that enable Bevy's native pipelined
rendering. The reference application runs without pipelined rendering.

## Identity, topology and commands

Durable scenario identifiers are separate from Bevy `Entity` values. Mappings bind
scenario IDs and live entities to Nexus environment/body handles and current GPU
indices. Render descriptors retain body-local visual transforms. They are rebuilt
when scene generation, supported topology changes or buffer allocations invalidate
their indices or bindings. CPU instance arrays are not cloned each rendered frame.

Authoring changes and live commands are distinct. A CPU `Transform` populated by
an observation must not be mistaken for a teleport command. Dynamic physical
poses are never continuously overwritten from an unchanged authored scene.

The jointed scene bakes its impulse joints when the scene is built. Its topology
is fixed until reset. Live insertion and removal are rejected before mutation.
Nexus's GPU impulse joints do not suppress collision between connected bodies.
The reference separates its anchor collider from the arm's plane of rotation,
while keeping their joint frames at the same pivot.
The separately selected reserved scene allows live cuboid insertion and removal
through the rigid-body state's reserved slots. It disallows joint authoring and
applies Nexus's swap-remaps to surviving bodies without resetting physical state.
Each scene declares a hard body limit. Insertions exceeding the reserved capacity
are rejected before mutation. The application identifies the selected scene and
its capabilities in the controls and diagnostics.
Despawn/removal requests are processed even on a frame with no physical tick;
the adapter cannot leave a silently active, invisible orphan body. If a direct
entity despawn makes reconciliation impossible, advancement stops with an explicit
lifecycle error until a reset. Reset clears both physical and render mappings.
Remove-and-reinsert in one frame is distinguished by entity generation/request
identity rather than deleting a fresh handle through a stale removal event.

## Drawing and CPU observations

GPU conversion reads final `body_poses`, not an assumption that Nexus's
pre-solver collider poses already represent the final step. It composes the
authored local visual transform exactly once. The instance buffer has the usages
needed for compute writes and drawing and remains under the adapter's control;
no normal CPU prepare/upload path overwrites its computed contents.

Ordinary drawing does not download the full pose array. CPU consumers request a
bounded set of body observations, returned asynchronously with generation, tick,
body identity and error status. Each sample carries up to four physical poses
and corresponding converted render instances. Its health payload is 28 bytes
and each selected body adds 96 bytes. The adapter compares the sampled GPU
transform with the CPU composition of body and local poses. It distinguishes
missing selections from observations invalidated by an entity replacement.
Readback failures are not valid empty results.
Selection and camera tracking use these deliberate projections; an on-screen
GPU movement does not imply a current CPU `Transform` or bounding box.

The small reference scene disables inappropriate CPU frustum culling for its
GPU-moved batches. That setting is not a scalable culling algorithm. Readback
counts/bytes and their purpose are observable so rendering cannot accidentally
grow a hidden full-world pose download.

## Reference application and diagnostics

The native and browser reference application uses a ground, 64 dynamic boxes and
a motorized hinge, fixed step duration 1/60 second, and a 600-tick run budget.
It exposes Play, Pause, Step and Reset, displays actual runtime state/tick/error,
and permits inspecting selected bodies. The native application can run an
unattended finite scenario and emit a structured report; the browser exposes the
same diagnostics for a real-browser probe without inventing simulation results.
The browser page publishes its status and command API after WASM initialization
succeeds. The reported phase indicates when the simulation is ready.

Reports identify the engine/configuration, selected backend, scene generation,
submitted and observed ticks, selected body measurements, readback bytes, lifecycle
outcomes and available timings. CPU encode/submit duration, GPU timestamps,
readback latency, rendering and cold pipeline compilation remain distinct.
Unavailable measurements are labeled unavailable rather than inferred. Native
success does not qualify Chrome shader validation or execution.

On devices with enabled timestamp queries, the reference samples tick 1 and
60-tick boundaries. Physics time sums Nexus's timed compute passes from that
tick. Pose conversion and the custom draw pass have separate timing samples.
Each readback is asynchronous and tagged with its tick. Timed runs can use
additional compute pass boundaries compared with unsampled browser steps.
Draw and conversion reports retain raw query endpoints and the timestamp period.
Reversed and all-zero endpoints have no valid duration. Equal nonzero endpoints
indicate a duration below the exposed timer resolution.

The native finite probe can also request one PNG of its completed window.
The app waits for Bevy's asynchronous captured image and reports the encoded
file's path, dimensions, byte count, scene generation and tick. This deliberate
full-frame capture is separate from the bounded physical observation stream.
The finite jointed probe requests additional inspections about every 15 submitted
ticks to resolve the hinge's angular trajectory. The observations identify their
actual ticks and the extra transfer bytes appear in the readback metrics.
The interactive reference keeps its regular 60-tick interval.

The native finite probe emits progress on phase, observation, final draw, clock
and capture changes. After the last observation, it gives the window and clock
queries up to 10 seconds to produce evidence tagged with the final tick. A
missing final draw or clock tag ends the probe with an explicit error. A returned
query that reports inadequate clock resolution still counts as a returned sample.
The PNG request has its own 10-second deadline once the final draw is available.

## Verification boundaries

Deterministic component tests cover request sequencing, pause/step/reset, stale
generation rejection, mapping lifecycle and unsupported-operation errors.
Native GPU integration and browser probes exercise actual Nexus motion,
contacts, the hinge motor, render ordering and GPU-to-CPU observations. They
record exact source and artifact identities. A tiny scene establishes
interoperability, not throughput, physical accuracy for a new domain or capacity.

## Next milestone for the Bevy API

The first gallery milestone uses six examples from the fork's upstream base
(`c94e14b`). These are targets for the next adapter design and implementation.
The two examples in each gallery category exercise different application code.

### Bevy conventions used by consumers

The API follows the source shipped in Bevy 0.20.1 at `a0577b5`. Physics input
systems use the app's fixed clock. One render frame may contain zero or several
fixed iterations, and each iteration retains its own deferred entity commands.
[Bevy's fixed-timestep physics example](https://github.com/bevyengine/bevy/blob/v0.20.1/examples/movement/physics_in_fixed_timestep.rs)

Immutable physics descriptors allow replacement and removal to be observed
reliably. A body supplies its required initial transform. Apps use Bevy entities
to identify participants, including joint endpoints.
[Immutable components](https://github.com/bevyengine/bevy/blob/v0.20.1/examples/ecs/immutable_components.rs)
and [entity relationships](https://github.com/bevyengine/bevy/blob/v0.20.1/examples/ecs/relationships.rs)

Static scene composition can use Bevy Scene Notation (`bsn_list!`) and a startup
spawn system. Procedural geometry and runtime batches can use `Commands` with
shared mesh and material handles. The dimension selects the normal Bevy camera
and mesh components. Bevy-composed shaders use the 0.20 WESL import syntax.
Standalone WebGPU compute modules can use plain WGSL.
[3D scene](https://github.com/bevyengine/bevy/blob/v0.20.1/examples/3d/3d_scene.rs),
[2D meshes](https://github.com/bevyengine/bevy/blob/v0.20.1/examples/2d/mesh2d.rs)
and [0.20 migration guide](https://bevy.org/learn/migration-guides/0-19-to-0-20/)

The 2D examples use a sibling `bevy_nexus2d` package backed by Nexus's 2D
solver. Its authoring API uses planar positions, joint anchors and angles.
The 3D package uses 3D positions, axes and rotations. Both packages expose the
same fixed-step and observation semantics. Application code selects its
dimension as a Cargo dependency. Particle materials, emitter batches and
rigid-boundary coupling belong to the physics integration. A renderable
population draws from Nexus's position buffer and can share one entity and
material across many particles.

Each simulation owns one Nexus state. A scene consisting of independent
primitive bodies uses its RBD sub-state for reserved-slot insertion and removal.
A scene with joints or rigid-particle coupling builds its topology from Bevy
entities before the first step. Later particle batches can extend the live
population. Changing a sealed joint topology produces an error before mutation.
The Bevy render system can submit a step through Nexus synchronously on the
host. The GPU executes it asynchronously. Completion of a selected observation
has its own tick and readback result. Existing async Nexus callers use the same
implementation for submission.

### Selected examples

| Category | Upstream example | What a Bevy application must be able to express | Check against upstream |
|---|---|---|---|
| Rigid bodies | [3D Dynamic insertion](../examples3d/rbd_dynamic3.rs) | Spawn balls and cuboids in a fixed-update system. The plugin batches additions and preserves the running world. | Add 100 bodies every two simulated steps up to 50,000 additions. Compare tick-tagged counts, including frames with multiple fixed updates. |
| Rigid bodies | [3D Joints (multibody)](../examples3d/rbd_joints3.rs) | Connect entities using local anchors, joint axes, limits and motor settings. Model multibody links explicitly. | Match the fixed, prismatic, revolute and spherical assemblies. Sample actuator motion, joint limits and anchor errors against upstream. |
| Material point method | [2D Dam break](../examples2d/mpm_dam_break2.rs) | Author a water column, particle material, rigid boundaries and an obstacle in a 2D app. | Preserve the initial distribution and 25 solver substeps. Compare particle count and surge-front position at matched ticks. |
| Material point method | [3D Sand emitter](../examples3d/mpm_emitter3.rs) | Drive an orbiting emitter from fixed simulation time and submit particle batches to a GPU-resident population. | Match the 1,800-particle batch every ten simulated steps and the first skipped emission. The upstream loop checks the 250,000 threshold before adding a whole batch, reaching 250,200. |
| Stress | [3D Box pile (4k)](../examples3d/stress_scenes/box_pile.rs) | Spawn 4,000 seeded, individually rotated boxes with the same body, collider and visual components used for ordinary scenes. | Preserve seed 12345, sizes and initial poses. Compare pile bounds and sampled poses. Measure frame time and pose-readback bytes. |
| Stress | [2D Joint lattice 64x64 (4k)](../examples2d/stress_scenes/joint_lattice.rs) | Connect 2D bodies with fixed impulse joints and apply the upstream collision-group filters. | Match 4,096 bodies, two pinned corners and 8,064 joints. Compare pin positions and sampled joint-anchor error under load. |

Start with Dynamic insertion and reuse that public API for Box pile. Write each
as a standalone consumer of the plugin. The app owns its camera, mesh and
material handles, input, and fixed clock. Bodies and colliders compose with
ordinary Bevy entities and an initial `Transform`. Rendering consumes simulated
poses on the GPU. Gameplay systems can opt into tick-tagged pose observations for
selected entities. A body can also exist without a visual.

The plugin exposes system ordering for fixed-step inputs. It captures deferred
spawns, despawns and property changes supported by the scene for the intended
physics tick, including when several fixed updates precede one render. A separate
lifecycle check removes a body and verifies that the survivor entities still
resolve correctly. Application code addresses joint endpoints by Bevy entity.
The plugin owns solver handles, device access, buffer allocation and render-world
synchronization. One emitter entity can control a population of GPU particles.

The new fixed-tick input path uses the app's `Time<Fixed>` and seals a packet in
`FixedPostUpdate` after `FixedUpdate` deferred commands apply. Each packet carries
the fixed tick number and the elapsed fixed-clock delta, even when it has no
body changes. Changing the configured timestep inside a fixed iteration
takes effect on the next iteration, including during catch-up. The runtime
consumes the packets in sequence and applies each packet's body changes before
its solver step. Insertion and removal observers mark entity incarnations that
need capture. An initial capture finds entities authored before observer
registration. Later insertions do not walk all surviving bodies. If the consumer
falls behind the declared packet capacity, the producer enters an explicit error
state, preserving the already-sealed packets and rejecting further physics
authoring through the plugin's input set. The app still owns its clock.
The contact friction model is sampled per packet. A system in
`FixedUpdate` can set `NexusPhysicsSettings::friction_model` for that
iteration. Other settings remain startup configuration. The runtime
applies the request before stepping rigid contacts, including in coupled
scenes, without replacing live body state. The core resets contact storage
and warmstarts when the model changes. Multibody contacts continue using
Coulomb. The historical Box Pile benchmark steps tick 1 with Coulomb and
changes to Simplified before tick 2.

Initially a fixed or dynamic body has one ball or cuboid collider and an optional
visual. Its initial world pose comes from its authored root `Transform`; body
entities cannot be parented. Solver poses
remain GPU-owned. Existing bodies use explicit supported edits. Mutating a
transform component directly does not teleport a body. The original reference
application retains its own 60 Hz play, pause, step and reset behavior.

The fixed-tick runtime accepts ball and cuboid colliders with explicit local
poses. Their physical dimensions are independent of visual scale. Body mode and collider components are
immutable ECS components. Replacing either component with different physical
properties on a live entity is rejected before its tick applies. A complete
despawn and a new entity are separate operations. Removing a required
physical component, including the initial Transform, removes the authored
body from the next sealed packet. In a free scene this retires its solver
slot. In a sealed scene it rejects the physical topology change. A remove
and replacement within the same fixed iteration are coalesced to the
effective authored state, including for immutable joint descriptors.

The optional standard-mesh integration uses `Mesh3d` and Bevy material handles
on entities with `NexusVisual`. Applications enable it with the `mesh` feature.
A GPU compute pass updates the world matrix in
Bevy 0.20.1's mesh preprocessing input after both host uploads and the
render-graph sparse scatter. The compute pass is encoded in Bevy's root
render graph before mesh preprocessing in any camera pass. It uses the
same graph submission as the sparse scatter so the GPU executes them in
order. The plugin recomputes the body-to-mesh index map
when topology or visual allocation changes. The Bevy draw and material pipeline
uses the result. Pose data stays on the GPU. Visual local transforms compose
with the body pose and the mesh scale. These visuals disable main-world frustum
culling because the main-world transform holds an authored pose. The path
requires GPU mesh preprocessing, which includes Bevy's preprocessing-only mode
on Chrome. It does not support previous-frame effects that require authoritative
mesh motion vectors.

The fixed-tick runtime audits collision-pair capacity and contact coloring in
queue order. It checks coloring only when the current state uses the contact
solver. Pair capacity is still checked for a nonempty inert scene. It keeps the first failing tick until the next bounded asynchronous
readback reports it. The same readback can carry a selection of up to four
entity poses. Empty ticks are recorded in the audit clock. A resolved sample
identifies its tick and the selected entities that disappeared during mapping.
Applications can enable body-origin bounds on observations. A compute
reduction inspects every active pose and adds 32 bytes of bounds and validity
data to the same observation. It leaves the full pose buffer GPU-resident.

`solver_coloring_round_floor` can raise the bounded Topo-GC round budget
at startup. It leaves the solved color palette, bucket allocation, and
constraint solve schedule unchanged. Without a floor, the solver keeps its
existing round budget based on the current color reservation. The round
budget is the maximum of two, the current color reservation and the floor.
Once the existing early-exit flag confirms a completed coloring, remaining
candidate work is gated by an empty GPU grid. The effective budget is part of the
RBD graph key. Fixed scenes keep their existing health check and queue
submissions. The gallery reports the scheduled round budget from the host
without extra GPU reads. It does not report the number of completed rounds
or imply convergence from the scheduled budget.

### Rigid solver scheduling feedback

Pair and palette reservation policy does not have to control scheduling.
`RbdCapacities::scheduling_feedback` opts a fixed-reservation world into the
same bounded asynchronous counter copy used by adaptive worlds. It neither
resizes the contact and multibody slabs nor adjusts the palette or Topo-GC
round budget. The planar adapter, the spatial adapter and the standalone
reference enable it on WASM. Native fixed-reservation paths keep it off.
Adaptive worlds continue to gather feedback for resizing.

The next step can use the last completed pair count to choose fused solver
dispatches, and bucket sizes to choose per-color workgroup counts or fuse a
sparse late-color range. These are work-distribution hints: kernels cover
the actual GPU counts even when those hints lag. Before the first result, use
the reserved pair count and GPU indirect grids for the colored solver. An inert fixed world does not
start a map. A changed palette discards old bucket hints and invalidates an
outstanding palette sample. Changed workgroup hints invalidate recorded solver
graphs. One outstanding compact readback bounds copy and map work. No body
pose leaves the GPU for scheduling.

### Browser Topo-GC dispatches

The browser dispatches the same bounded Topo-GC rounds with a positive host
workgroup count. The reset, warm-start seed, first-round clear, advance and
finalize operations keep their original order. The clear and advance kernels
already publish a per-round GPU grid. Its X word is also a read-only uniform
for the browser's step and conflict kernels. They return before traversing
contacts when that word is zero. This guard is stable throughout both
dispatches. The separate convergence word can still change as the round
runs, and the health audit reads it unchanged. The first round validates
warm-start seeds even if no new colors are selected. The finalizer still
directs unresolved contacts to the unsolved bucket.

Active rounds stride over the current GPU contact bound, including deferred
shape pairs and all environments. The most recent compact scheduling feedback
can size the 1D launch. A bounded positive fallback handles startup, failed
or absent feedback, and growth between samples. Neither the hint nor the
launch count limits coverage. The hint selects between eight and 256
workgroups. On budgets of 63 rounds or fewer, rounds after the first eight
use eight workgroups to limit idle launches. Larger configured budgets use
the initial grid for every round. This uses the existing per-world grid buffer,
adds one uniform binding and preserves the eight-storage-buffer requirement.
Native execution keeps its indirect round dispatches and existing graph
capture behavior. Pair capacity, the solved palette and the configured
round budget do not change.

### Browser radix sort dispatches

For the browser LBVH, the host provides the same live single-batch
collider count it uses to fill the GPU sort-count buffer. The radix passes
launch exact workgroup counts from that known extent. Padded collider
storage stays allocated and untouched. A flattened batched sort launches
from its known full flattened length, as its initialization writes active
records and sentinels for every allocated slot. Sorts with only a GPU
single-batch count still use the existing indirect path. Sorting and
stable equal-key order use the same buffers, shaders and pass order.
Native dispatches are unchanged.

### Browser mass-splitting dispatches

Browser mass splitting uses bounded positive direct grids. The GPU keeps
authority over the hubs that reserved space. Its existing grid preparation
dispatch publishes a 16-byte plan with the accepted hub and slot counts.
When demand exceeds the pool, the plan finds the real end of the accepted
slots so a rejected hub cannot make an unassigned tail live. The split and
per-slot kernels stride over the live ranges. The launch size is shared by
the host and GPU and depends on the allocated pool, from eight to 32
workgroups. Averaging computes a uniform loop count from that size and the
live hub count. Every lane reaches the same barriers and an empty hub list
performs no reduction. The existing per-hub mapping and lane reduction
order stay the same. The browser path uses one stable plan instead of two
indirect grids, with no new submission, CPU readback or solver substep.
Native dispatches and the eight-storage-buffer limit remain in place.

### Browser grids for contact lists

The browser can launch already-strided contact-list kernels directly.
Analytic narrow phase uses the broad-pair hint. The deferred contact
producer uses that same broad-pair hint, while the deferred consumer uses
its separate PFM hint. Constraint adjacency count and scatter, Topo-GC
finalization, and bucket count and scatter use the sum of both hints.
The prior counters are clamped independently to their list capacities.
They choose bounded positive workgroup counts. Each kernel still loops
over its current GPU list, including after sudden contact growth or a
missing feedback sample. The narrow-phase contact plan and the scratch
indirect grids remain available to other consumers.

Deterministic worlds retain indirect launches for the three atomic
append stages that can change record order when the launch shape changes:
deferred contact production, constraint adjacency scatter, and bucket
scatter. The contact extent does not come back to the CPU on the same
tick. Native and external low-level callers keep their existing dispatch
paths. Single-slot-only kernels stay indirect until they support a
safe strided launch. An empty GPU bound performs no physical writes.

### Articulated-contact capacity

For reduced-coordinate multibodies, `multibody_contact_capacity` requests
the startup contact-constraint slab size. Nexus can raise the actual slab
to meet its per-assembly reserve. The adapter uses the finalized capacity
and does not resize it in the fixed-tick path. Each rigid solver step lays
out multibody contact constraints once before its substeps. The scan
publishes the total required slots from the unclamped counts, and every
substep reuses the same layout. An observation reports peak required slots
over all recorded ticks, the actual slab size, and the first tick whose
demand exceeded it. The demand includes the normal and friction slots for
each point. It is independent of the number of constraints left after
clamping. Overflow marks the physical interval invalid through the usual
asynchronous audit. The existing post-step dispatch accumulates these values
only for active multibodies and adds 12 bytes to a bounded observation.
Plain rigid worlds and impulse joints keep the existing audit dispatch and
readback size. The contact audit fixture compares a small slab and an
adequate slab against the same reduced-coordinate link and box contacts.
The detailed gallery HUD and its status snapshot show the requested and
effective capacities, sampled peak demand and first overflow tick when
the active world has an articulated contact audit. The same observation
supplies these values on native and WASM without another GPU readback.

The composable runtime owns one NexusState per Bevy world. Its rigid-body
sub-state supports reserved incremental ball, box and capsule operations in
free, single-collider scenes. A scene with initial joints, one-way MPM
boundaries, or compound colliders uses the Nexus Rapier finalization path.
Body slots come from the finalized body handle map. That topology is sealed
on the first tick and rejects later physical edits before submission.

A compound body root can carry an inline `NexusCollider` and can own
additional direct `ChildOf` entities with `NexusCollider` and a local
`Transform`. With no inline collider the body root needs at least one
eligible collider child to participate. The root must remain unparented.
Each child local rigid transform composes with its collider's local pose.
The child Transform must have unit scale. Shape dimensions are authored
explicitly. A child Transform supplies its initial local pose, just as a
body Transform supplies its initial world pose. Mutable Transform writes
do not resynchronize physics. Removing, reparenting, or replacing a
collider child is checked against the sealed descriptor. One-way MPM
boundaries use the inline single-collider form.

A sealed scene preflights body and collider counts separately. The optional
startup collider limit defaults to the body reservation for single-collider
applications. The Nexus converter sizes its collider buffers from the
finalized authored colliders. Each compound has one body slot and can use a
single ordinary Bevy mesh authored in the same local coordinate frame.
Neither a root nor its collider children acquire a CPU transform from the
GPU. The compound example merges the three U pieces into one shared mesh
and checks 10,005 bodies and 30,005 colliders against the authored scene.

All scene paths use the same solver, presentation, and observation
interfaces. Joint endpoint entity fields participate in Bevy entity
remapping. The public Rapier descriptor preserves its supported frames,
axis masks, limits, and motors. Before creating a sealed physics scene the
adapter rejects disabled joints, contact suppression, and custom joint
softness because Nexus's GPU conversion does not implement those descriptor
options. Rapier's default contact and softness settings are accepted.
Apps can attach their own ECS data to the joint entity.

Nexus's synchronous finalization and step submission methods integrate with
the Bevy render schedule. They submit work to the existing device queue.
Pose observations remain asynchronous. The upstream async methods delegate to
the same operations. Particle batches are fixed-tick inputs with emitter
identity and a bounded population, and may use authored one-way rigid
boundaries. Group colors and deformation reach the renderer through the
upstream GPU particle presentation preparation pass.
The optional endpoint observation copies the first and last live particle
positions. For an exact request, an application can also name up to sixteen
append slots and four ranges. A range reports its finite count, bounds and
optional count on one side of a plane. Each planar slot occupies eight
readback bytes, each spatial slot sixteen and each range thirty-two. Nexus's
grid sorting uses a permutation of particle IDs, preserving the original
append-slot identities in these observations.

The runnable examples can pause their own fixed clock at requested checkpoint
ticks. They discard that frame's remaining overstep and wait for the exact
tick's observation before resuming. The final checkpoint waits for a Bevy
window screenshot. The framebuffer transfer qualifies presentation and is
reported separately from physics pose and health bytes.

Exact observations reserve one future tick and entity selection at a time.
Render-world consumption can reach the reserved tick while a previous mapping
is pending. It queues the exact copy before consuming any later tick. Once the
copy is submitted, stepping can resume while that staging buffer maps.

Both dimensional runtimes share sampled solver timestamps at tick 1 and
every 60 ticks when the query buffer is idle. A result identifies the actual
tick and number of returned passes. The pass reservation is bounded by 2048,
as in the upstream viewer. When the reservation is reached, the result
reports the pass count and marks the complete sum unavailable. CPU submission
time and example clock and wall-frame intervals are measured separately.

Gallery app setup installs one diagnostics HUD for both dimensions and
platforms. It is visible by default and H toggles it without changing
physics or the sampling cadence. The HUD and structured gallery diagnostics
use one snapshot. A rolling wall-frame mean and FPS come from actual app
frame intervals, including while paused and with manual simulation time.
They enter a warming state until two intervals have been measured. The HUD
updates text at most four times per second. The browser provides an
accessible text alternative without using browser frame callbacks to time
the simulation.

Bevy diagnostics count actual main-world frames and FixedUpdate iterations
per frame. They include Bevy's entity count, the CPU wall interval around
Update, and the latest render-world CPU wall interval from ExtractCommands
through PostCleanup in the Render schedule. Render timing excludes
main-world extraction and GPU completion. Authored, submitted and
observed tick differences show the application-to-render backlog and
age of the last observation.

The snapshot identifies the selected wgpu adapter and whether Nexus has
submitted work using Bevy's verified shared GPU handles. Counts include
active bodies, active colliders, impulse and articulated joints, and particles.
Both dimensional adapters obtain collider counts from Nexus without mapping
GPU data. The fixed clock rate,
submitted tick, configured reservations and solver substeps, latest observation health and
transfer bytes have separate fields. CPU time is the measured host interval
of the latest submitted tick, including topology edits, encode and submission.
The cumulative host time is also recorded. GPU time is the sampled sum of solver
compute passes in milliseconds and includes its tick or an unavailable
reason. Neither represents utilization. The HUD uses existing diagnostics
and issues no physics observations of its own.

Finite probes suppress the HUD before requesting the scene framebuffer
capture and restore the user's visibility preference after capture. The
same diagnostics snapshot remains in status and checkpoint receipts.
UI dependencies are enabled by the gallery feature. The adapter's
composable physics and the original reference do not require this HUD.

Interactive gallery apps use Bevy's camera controllers. In 3D, left drag
pans, right drag orbits, and the wheel zooms. The controller starts at the
authored view and target depth and preserves the scene's Y-up or Z-up axis.
The camera orbits at its view-center depth without hit tests on GPU-owned
bodies. In 2D, left drag pans and the wheel changes the authored view scale.
The browser focuses the canvas when clicked. The HUD leaves pointer input
available for camera navigation.

Space pauses or resumes the virtual clock. N feeds exactly one fixed
timestep to Bevy's ordinary fixed loop while paused. It discards accumulated
fixed overstep for that request, so a slow or manually timed render frame
does not advance extra ticks. The virtual clock stays paused. Finite probes
keep control of their own clock and ignore interactive playback commands.

Ordinary interactive browser gallery apps set `Time<Virtual>::max_delta` to
one configured fixed timestep (1/60 s at startup). Bevy uses its normal fixed
loop and retains sub-tick overstep, but a slow browser frame or tab resume
can contribute at most one timestep of virtual time. Playback slows below
60 frames/s instead of sealing a batch of catch-up ticks. Native gallery
playback, explicit `fixed-per-frame` runs and finite probes retain their
existing clocks. Consumer apps and the standalone reference choose their
own pacing. Wall-clock diagnostics still measure real elapsed time.

The joints example can select its limited revolute assembly for observation.
It samples the fixed base and both platforms, with no changes to authored
bodies or joints. For each consecutive pair, compute the relative rotation
in the parent's frame and wrap twice the arctangent of its Z and W
quaternion components to a signed angle. The first joint joins the base's
local (0, 0, 6) anchor to the first platform's origin. The second joins the
first platform's origin to the second platform's local (0, 0, -6) anchor.
Their world-space anchor distances and the two signed angles qualify the
authored limits of ±0.2 radians.

Both gallery profiles use the same HTML page template and local index. Each
entry reports live statistics from the in-canvas diagnostics through the
same browser status interface. The packager stages both dimensions and all
generated files before publishing to the destination. The destination root
may be a directory symlink. The packager resolves it once before staging
and serializes publication by the resolved directory. An in-place profile
switch retires the obsolete JS and WASM pairs identified by the previous
generated pages. The generated gallery entries and bundle paths are
reserved for the packager. Other destination files are preserved.

The fork opens on its Bevy integration branch. Its GitHub Pages project site
serves the shared gallery at the project root. A maintainer attaches the
qualified gallery directory as a gzip-compressed tar archive to a release
tagged at its source commit. A manually dispatched Pages workflow publishes
that release's archive. This lets the public site serve the same WebAssembly
modules and previews that ran in qualification. Scene and asset URLs stay
relative so the package also runs on a local server.

The examples navigator uses lightweight previews derived from the actual
Bevy framebuffer for each published scene. The catalog can be browsed,
searched and filtered without starting WebGPU. Scene pages retain their
stable URLs, query parameters, live diagnostics, focusable canvas and
input controls. Each player links back to the catalog and offers direct
scene switching. Returning to a browse session restores its selection
and scroll position. The player can show the scene preview while its
runtime initializes, and exposes failure state and navigation if startup
fails. The browser loads the selected simulation on demand. Shared builds
reuse the cached module for that dimension, and leaving a simulation
releases its document and live runtime. Both packaging profiles include
the navigator and the same previews.

Each catalog card and player links to the Rust scene module used by that
example. Published links point to the fork at the gallery's source commit,
so readers can inspect the Bevy setup and systems for the version they ran.

### Opt-in GPU picking and point springs

Each adapter exposes physics selection in world coordinates. A Bevy app adds
`NexusInteractionPlugin`, sends a query through `NexusInteractions`, and
creates a `NexusPointSpring` from a movable hit. The API works with a world
point in 2D or a ray in 3D. Applications can supply these directly. In the
gallery, the active Bevy camera converts the pointer position to world space.

A query intersects live GPU collider poses and collider-local geometry. A
compound child selects its owning body. A spatial query selects the nearest
surface, including fixed geometry that blocks the ray. A planar query gives a
movable body under the cursor priority over the background. A bounded GPU
reduction returns one asynchronous result with the sampled tick, world point
and body-local anchor. The adapter checks the sampled body's incarnation
before it accepts the hit. Moving another body into the same solver slot
cannot transfer a grab to it.

The app updates the spring's world-space target. Each fixed input packet
carries the target for its own tick. The force depends on displacement and
velocity at the anchor and has a configurable maximum. Free bodies receive a
linear and angular impulse. An articulated link receives a force and torque
through the multibody solver, alongside gravity and authored forces. Joints
continue to constrain the motion. Releasing the spring preserves the
velocity the simulation has reached.

Both galleries reserve Shift + primary drag for physics. In 3D the target
moves in a camera-facing plane through the hit. Button or modifier release,
Escape, and loss of pointer or window focus end the gesture and cancel a
pending pick. Pause holds the simulation steady. Single-step consumes one
fixed input packet.

Material-point examples use the gesture to move a visible circle or sphere
with one-way contact. The tool supplies its position and velocity to the
fixed-step solver. Existing boundaries retain their state, and the material
particles stay in GPU buffers. While the tool is inactive there is no extra
contact dispatch. While the pointer is idle there is no selection dispatch
or readback.

### Shared immutable terrain geometry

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

The Trimesh example ports the upstream seeded hulls, primitives and fixed
triangulated heightfield. Immutable collision geometry is prepared once and
shared by ECS collider entities. Changes to that shared geometry require
new authored geometry and an unsealed scene. The finalized GPU conversion
reuses immutable shape backing data while each collider retains its own
body, placement and mutable contact state. Collision geometry and Bevy
mesh assets remain separate. The app derives both from the same authored
vertices, and reports the distinct reused shapes.
The default selected bodies are the cylinder at `(layer, x, z) = (0, 0, 0)`,
box at `(1, 0, 0)`, ball at `(4, 0, 0)`, and hull at `(5, 1, 1)`.

The Pyramid example follows the 50-layer upstream `rbd_pyramid3.rs`.
It authors a fixed floor followed by 42,925 cuboids in ascending layer,
row and column order. It reserves 42,926 bodies and 170,000 collision pairs
and uses the ordinary single-collider path. It schedules up to 128 coloring
rounds while keeping the existing 63-color reservation and solver palette.
Successive layers preserve
the upstream 2.5 m spacing and 1.25 m inset. One shared cube mesh and a
small palette present the stack. The exact probes name cubes at
`(layer, row, column)` coordinates `(0, 25, 25)`, `(1, 25, 25)`,
`(25, 37, 37)` and `(49, 49, 49)` and request GPU body-origin bounds.
The example starts with Simplified friction as in the pinned viewer.
The standard gallery diagnostics and
controls apply to both native and WASM builds.

### Standalone pendulum and prismatic chains

[Multibody Pendulum](../examples3d/rbd_multibody_pendulum3.rs) starts
with one fixed root at the origin and 20 dynamic links centered at
`(2n, 0, 0)` for `n = 1..20`. The links keep their original disabled
collision groups. Each joint is a reduced-coordinate Z-axis hinge with
child anchor `(-1.6, 0, 0)`. The root's parent anchor is its origin and
the other parent anchors are `(1.6, 0, 0)`. The scene includes no floor,
motors, or hinge limits. Exact observations select `pendulum-root`,
`pendulum-link-1`, `pendulum-link-2`, and `pendulum-tip`. The root and
two nearby links permit anchor-separation and relative hinge-angle checks.
The tip records the swing of the full chain.

[Prismatic Joints](../examples3d/rbd_joint_prismatic3.rs) retains the
upstream grid of 12,000 chains and 120,000 impulse joints. In upstream
loop order, the indices `(m, l, j)` range over `20 × 20 × 30`, with each
anchor at `(4j, 20l, 12m)`. The ten links of each chain are one meter
apart along positive Z. Consecutive links use the normalized axes
`(1, 1, 0)` and `(-1, 1, 0)` alternately. The parent anchor is its origin,
the child anchor is `(0, 0, -1)`, and the signed travel limits are
`[-2, 0]` meters. Exact observations select `prismatic-anchor` and
`prismatic-link-1`, `prismatic-link-2`, and `prismatic-link-3` in the first
chain. Evaluate travel in the current parent's frame and measure the
perpendicular separation of the two world-space anchors independently.

The optional `inspect=tail` gallery selection keeps the four-body limit.
For Pendulum it observes `pendulum-link-17` through `pendulum-link-19`
and `pendulum-tip`. For Prismatic it observes `prismatic-tail-anchor` and
`prismatic-tail-link-1` through `prismatic-tail-link-3` in the last chain
at `(116, 380, 228)`. Selection is made once during authoring and does
not change the scene or the solver.

Both examples use the public `NexusJoint` and ordinary Bevy meshes and
materials. Articulation and impulse descriptors are authored before
the first step, and live positions stay on the GPU. The examples reserve
21 and 132,000 bodies respectively. Pendulum uses the upstream initial
4,096 collision-pair slots. Prismatic starts with a fixed 36,000-pair
reservation in Bevy, the capacity reached by the upstream viewer as it
grows the initial 4,096 slots. These examples start with Simplified
friction as in the pinned viewer. Playback, camera controls, exact sampled
observations, and presentation diagnostics follow the common gallery path.

Before expanding the gallery, run each example from the public crate API on
Bevy `=0.20.1`. Compare authored settings and named measurements against an
upstream reference run, recording numerical tolerances and native and Chrome
results separately. Exercise the installation from a clean consuming project.
If an example needs private solver access or a gallery-only workaround, fix the
public API and rerun the examples that share it.

### Portable rigid-body catalog

The gallery covers the 16 single-world rigid scenes from
[`all_examples3.rs`](../examples3d/all_examples3.rs) at upstream
`5a3ebf40cfbe67a61d1326ac01bf3abba18c8ba2` and the corresponding
[11 planar scenes](../bevy_nexus2d/DESIGN.md#portable-rigid-body-catalog).
The spatial additions are Balls, Boxes, Boxes & balls, Primitives, Many
Pyramids, Keva Tower, Spherical Joints, Fixed Joints, and Revolute Joints.
Joints, Prismatic Joints, Multibody Pendulum, Compound Colliders, Dynamic
Insertion, Pyramid, and Trimesh retain their existing public routes.
Box Pile remains a separate example from the upstream stress registry.
Native importers, TileLang comparison and other stress registry entries
are outside the single-world catalog. The batched gallery runs two
additional upstream rigid scenarios.

The gallery authors the original single-world populations, shape seed,
local collider geometry, rigid-body origins, joint graphs, and initialization
order through the public Bevy components. GPU poses position standard
Bevy meshes through the existing Nexus presentation. Shared procedural
meshes and collider descriptors keep per-object data compact. Joint scenes
retain authored impulse or multibody constraints and keep real endpoint
IDs for exact observation. New entries use the same fixed clock, inspector
and controls as existing scenes. The package links to the substantive
Rust source and qualifies the route with a genuine scene capture.

The pinned upstream viewer runs its first sync before simulating a scene.
Its spatial registry sets Simplified friction during that sync. The 16
registered spatial rigid ports therefore initialize Simplified friction and
have no setup system that writes it on subsequent ticks. Box Pile keeps the
separate historical stress fixture's Coulomb first step and Simplified
subsequent steps. Material-point examples keep their own settings.

Many Pyramids starts with 429,600 pair candidates across both banks and
exhausted the default Topo-GC rounds at tick 1 in Chrome. This scene opts
into the same independent round floor as Pyramid while retaining its
declared pair and solver palette reservations.

The full Boxes bin reserves 1,000,000 collision pairs for the late settling
interval. Its other solver settings match the spatial rigid catalog.

### Runtime contact palette changes

The core `RbdState::set_max_colors` accessor can request a new solve palette
after finalization. The next solver submission applies that setting to both
the GPU color bucket allocation and its shared stride before dispatch. Resize
paths preserve solver state. Recorded submissions keep their original bucket
and stride allocations; CUDA completes submitted work before replacing those
addresses. Unchanged settings retain their
ordinary no-resize path, and any graph compiled against an older allocation is
invalidated. Bevy's gallery continues to configure its palette at startup.

### Batched rigid-body environments

One `NexusPhysicsPlugin` can step multiple independent RBD environments
on the shared device from the same fixed-clock packet. Set
`NexusPhysicsSettings::environment_count` before plugin finish, and put
`NexusEnvironment(index)` on each rigid body outside the default environment
zero. Bodies still use ordinary Bevy entities, transforms, meshes, colliders
and entity-based `NexusJoint`s. A body's transform remains in presentation
world coordinates. Two environments may overlap visually without colliding.

The adapter finalizes batched topology at the first fixed tick. Explicitly
authored environment zero uses the finalized path even for a one-environment
scaling control. Each
environment must have equal nonzero body and collider counts and the same
number of impulse joints, as required by Nexus's packed solver. Joint
endpoints must be distinct bodies in the same environment. Invalid batch
indices, joint membership, uneven topology and allocations outside the
declared reservations fail before GPU topology creation. Batched mode
supports impulse joints and sealed rigid colliders. Material-point coupling
and reduced-coordinate joints require a single environment. Live physical
topology edits and environment reassignment are rejected after finalization.
Unchanged ticks do not traverse every body, joint or environment on the host.

The body and collider reservations count the whole authored population.
The pair reservation is the per-environment sizing hint used by Nexus for
one flat GPU slab, with total capacity equal to the hint times the environment
count. A clipped GPU allocation is reported. Progress and health counters
report whole-batch totals. Batched topology audits the unsolved-contact bucket
at every fixed tick with two reads of the GPU's color-major exclusive endpoints.
Their difference counts active skipped contacts across all environments. The
existing health dispatch records the peak total and first spill tick, with no
extra dispatch, host traversal or per-environment readback; an invalid interval
fails closed when observed. The adapter resolves each Bevy entity through
its environment-local host handle to the actual interleaved GPU pose slot.
The same slot table drives presentation, bounded exact observations and
spring forces. Observed poses and grab receipts report their environment.
Ray picks may search all environments or one explicit environment. The
scoped GPU dispatch reads only that environment's interleaved colliders.
Picking and observations transfer only compact results, and do not mirror
the body's pose on the CPU each frame.

Many Pyramids (Batched) and Revolute Joints (Batched) use the upstream
40 and 2,000 environments. The pyramid recipe has 3,661 bodies per
environment, including one floor and two 60-layer pyramids. The revolute
recipe has 41 bodies and 40 impulse joints per environment. Their native
and web launch options select a reproducible prefix of environments and an
environment for named observations. The HUD and exact receipts identify
the number of active environments and the environment being inspected.
The optional Pyramid floor probe replaces the final sampled apex with that
environment's fixed floor while retaining the ordinary four-body selection.

### Spatial stress gallery

The stress examples share the pinned upstream renderer-independent scene
recipes and collision class assignment. The Bevy examples author public
rigid-body, collider, initial-velocity and entity-based impulse joint
components. They retain body and joint order, full collider widths,
normalized initial rotations, Z-up gravity of −10 and the square-root
friction coefficients with Multiply combination. Running from startup
starts with Coulomb on tick 1 and applies the viewer's Simplified setting
from tick 2. Bevy builds reusable meshes and materials for the same local
shapes and uses the standard gallery controls.

Ragdolls on Cloth (24k) authors one floor, 9,216 plates and 1,440 seeded
ten-part ragdolls. The plates use 18,240 spherical impulse joints, with
four pinned corners. Each ragdoll adds nine spherical impulse joints
with anchors expressed in each part's local frame. The original round-robin
collision classes exclude jointed neighbors using masks, including their
effects on other members of a class. Exact checkpoints identify a pin,
center plate and one ragdoll's torso and head. A supplemental selection
observes both outer pins and adjacent center plates.

Stress examples use fixed pair and color reservations against an independent
adaptive upstream witness. Physical failures remain visible and a reservation
above the shared device's pair limit fails before GPU allocation. A single
environment can opt into the same skipped-contact interval check as batched
worlds. It extends the existing compact health receipt by 16 bytes and uses
the same GPU step audit dispatch. The check skips inert contacts and works
alongside the articulated-contact capacity audit when that audit is active.

Spatial stress routes also include both brick rings, Brick Walls, Pyramids
(500k), Box Pile (32k), Jointed Drop and Box Columns. The existing 4k Box
Pile URL remains available. The launch settings reserve a fixed pair slab
for the scene's actual workload, independently of the conservative
adaptive viewer's AABB estimate. Large scenes are authored at their full
stock size and report device or physical interval limits through the same
diagnostics as smaller scenes. They reuse the same handful of GPU mesh
assets and do not mirror body or joint state to the host during a frame.
Brick Ring (110k) uses a 512-round coloring floor with 63 solver colors and
1,000,000 pair slots. Metal at 256 rounds left active contacts unsolved
at tick 2. The direct matched 512-round control cleared the convergence
and skipped-contact checks through tick 120 at the same palette and pair capacity.
