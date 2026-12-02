# Bevy Nexus 3D adapter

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
explicit error for unsupported operations. MPM, Axionomy, imported robots,
standard-material PBR, shadows and large-scene culling are outside this initial
rigid-body adapter contract.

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

Qualification evidence and status live in Veoveo's dated records and plan/checklist.
This design does not claim a hosted Veoveo service, deployment, or accepted result.
