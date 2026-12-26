# Migration History

Finished, dated records moved out of `MIGRATION_PLAN.md` to keep both files
below the repository's 100 KiB limit. The text is unchanged except for links
between the two files, so "current" and "pending" describe the date of each
record. `MIGRATION_PLAN.md` holds the current status, gates, and open items.

## CoM state migration: test-first and speed recovery (2026-10-08)

**Target:** publish each link's CoM position and linear
velocity together, while retaining its original model/link orientation axes
and world angular velocity. `root_states` refers to the **base link's** CoM,
not the whole robot's. Keep scalar-last quaternions, canonical ordering, live
buffers and one atomic masked reset. Leave the URDFs unchanged. **Current
checkpoint (2026-10-11):** MuJoCo CPU, Warp and VSim implement this convention.
Native-frame tests establish the common interface, not matching contact
physics or policy transfer. Quiet-host measurements and follow-up diagnosis
are complete. The VSim reset overhead is accepted; full MuJoCo task/step
performance qualification remains open. See the
[diagnosis and next checks](#reset-cost-and-physical-equivalence-diagnosis-2026-10-11);
do not infer a speed pass from correctness.

The original target included recovering the VSim cost introduced by the velocity fix;
passing the ordinary 5% regression gate alone will **not** establish recovery.
Do not trade correctness, reset freshness or other engines' speed for a better
VSim number. This is a state-interface migration, not reward tuning or a change
to the physical robot. The protocol and historical checkpoints below retain that
original target; the acceptance decision below supersedes further reset-recovery
work for this migration.

### Small, discriminating correctness suite

Add one shared fixture in `tests/unit_tests/test_body_com_state.py`: a small
floating two-link mechanism, with nonzero base and child CoM offsets, a moving
hinge, rotated nonspherical inertias, and canonical body order different from
native order (including a root that is not canonical slot zero). Use analytic
forward kinematics from known fixture constants, not production transform
helpers or the adapter's cached offsets. Run the same four contracts on CPU,
Warp and licensed VSim; keep these integration tests out of colocated suites.

| Contract | Independent check | Bug excluded |
| --- | --- | --- |
| CoM pose with model axes | Analytic link pose gives `p_COM = p_origin + R_model c`; compare model rotation matrices, plus native CoM position as a separate cross-check. Test immediately after setup and reset. | Origin mistaken for CoM; whole-robot CoM substituted for base CoM; principal-inertia axes exposed as link orientation; wrong canonical body mapping. |
| Articulated CoM velocity | Nonzero root linear/angular velocity **and joint velocity**; compare analytic point velocity with central differences of prescribed nearby kinematic poses. Also inspect cached state after a real step. | Missing joint contribution; incorrect MuJoCo `cvel` reference; mixed position/velocity points; stale state. |
| Atomic reset and physical placement | Simultaneously change root position/orientation/velocity and joints. Independently inspect native model origins and attached geometry using `p_origin = p_COM - R_model c`. Exercise empty, single, noncontiguous and full masks, plus the root-only API. | Matching read/write errors that cancel in a round trip; old orientation used on reset; geometry moved; unselected environments changed; a hidden integration step. |
| Link-mass DR and CoM identity | Prescribe identical physical poses and velocities under nonuniform startup link-mass scaling. Individual link CoM state stays unchanged; independently mass-weighted whole-robot CoM changes. | Tree/subtree CoM confused with link CoM; stale mass-dependent native reference; hard-coded nominal total mass. |

The velocity oracle is `v_COM = v_origin + omega_world × (R_model c)`.
For moving joints, obtain `v_origin` from independent articulated kinematics,
not the rigid-assembly identity alone. Differentiate prescribed poses without
stepping physics so integration error and acceleration cannot mask a bad
transform. Choose finite-difference spacing/tolerance in advance, verify
convergence above the float32 noise floor, and retain tight native-oracle
tolerances. Compare rotations rather than quaternion signs. Deliberately wrong
origin/CoM and model/inertial-axis substitutions must fail the corresponding
tests; no blanket tolerance widening or new expected failures.

Extend existing coverage rather than duplicate it:

- `test_backend_admission.py`: retain rigid-assembly consistency, free fall,
  masked isolation and persistent aliases. A coherent origin-based state also
  passes that rigid-assembly equation, so it is not proof of CoM semantics.
- `test_root_velocity_frames.py`: retain Go2's offset root, both reset APIs,
  angular increments and cached readback; add independent native CoM position
  **and model-origin placement** checks. Retain CPU reset-liveness coverage.
- `test_legged_backend_contract.py`: move the Jacobian oracle's evaluation
  point to the body CoM, not just the name of its assertion.
- `test_root_velocity_observation.py`: read world CoM velocity independently,
  then rotate by model/link axes. MuJoCo `BODY` with local output uses inertial
  axes; it is not a drop-in replacement for the current `XBODY` local oracle.
- Task/evaluation checks: explicitly preserve geometric foot points, initial
  collision placement and clearance. Update base-height/velocity observations,
  tracking rewards and `system_cog` without applying a CoM offset twice. Reuse
  contact routing, world-force/static-support and slip tests; rotated inertias
  must not rotate contact forces into the wrong axes. Record expected semantic
  changes instead of claiming old rewards/checkpoints are numerically identical.

### Performance acceptance: two references, one physical workload

Retain the original M0 artifacts under `logs/physx_migration/m0_20261006/`.
The sparse-reset reference was 225.34 us before the fix versus 252.23 us after
it; full-task slowdown was 1.59–1.70%. These historical numbers motivate the
target, but are not a substitute for comparable fresh captures.

Use three separately fingerprinted versions: **F**, fast pre-fix VSim (timing
reference only, not correct public-state evidence); **S**, current corrected
origin-state implementation; and **C**, the CoM-state candidate. Do not revert
the user's worktree to collect F or S. Freeze copies outside the working tree.

Before recapturing, make the benchmark express initial conditions and reset
requests in a fixed *physical model-origin* convention, encoding public state
only at its input boundary. Compare independent native model poses/velocities,
joint state, geometric foot positions, applied inputs and the reset schedule.
Record physical evidence outside timing. Keep production state refreshes and
resets inside timing; do not hide required conversions in benchmark setup.
Control references must produce equivalent physical inputs throughout the
timed task trajectory, not merely start at the same printed root position.

The current comparator checks raw `root_states` and exact config equality;
these are insufficient across a convention change. Introduce explicit physical
workload metadata and narrowly audited representation differences, with tests
that accept equivalent re-encoding but reject changed geometry, timestep,
torques or reset masks. Keep harness/asset fingerprint checks: use the **same
frozen revised harness** for all three fresh captures, not an override accepting
incompatible old JSON. Preserve old evidence unchanged.

- Primary cells: Go2Trot, 4,096 environments, 100 Hz control/physics, seed 7,
  DR off, one Torch thread, one native VSim environment set; backend step,
  full task with empty masks, full task with staggered timeouts, and sparse
  atomic reset. Keep the empty-mask reset call in every version.
- Predeclare 18 independent F/S/C process triplets: three cycles of all six
  execution orders. Use 100 warmup calls and three timed batches per process;
  start with the calibrated 300 step/task calls and 5,000 reset calls per batch. Increase short
  batches consistently across versions before freezing the protocol. No other
  GPU work or native builds during captures. Profile separately from timing.
- Report per-cell absolute microseconds, `C/F`, `C/S` and paired-process
  bootstrap 95% intervals. Demonstrated full recovery requires the upper
  interval for `C/F` to be <= 1.00; improvement over S requires the upper
  interval for `C/S` to be < 1.00. An interval straddling 1 is inconclusive,
  even if the point estimate looks good. Equal speed can remain inconclusive
  under this deliberately strict recovery test; do not label a 5% pass as
  full recovery. Do not pool workloads or count timed batches as independent.
  If inconclusive, design another fixed capture rather than sampling until a
  passing interval appears.
- Retain the existing 5% no-regression gate on every engine, including MuJoCo
  CPU (256 environments) and Warp (4,096), with real before/after captures under
  the same revised workload. Exercise DR correctness separately; do not mix
  DR overhead into the nominal speed-recovery comparison.

### Reviewable checkpoints

1. **Test design and baseline (this checkpoint):** agree the contracts above,
   audit existing oracles and rerun the focused current-convention tests.
   No runtime migration or speed-recovery claim yet.
2. **Independent tests and frozen workload:** implement the asymmetric fixture,
   native/analytic checks and physical-equivalence benchmark metadata. Prove
   the oracles on the existing convention, archive F/S sources and calibrate
   the workload before migration. Final paired captures wait for all three
   versions so execution order can be balanced.
3. **CoM interface migration:** update MuJoCo CPU/Warp first, then VSim, with
   reset inputs and affected consumers; change the public-point assertions deliberately.
   No compatibility switches or long-lived xfails. Run focused, full portable,
   colocated and GPU suites, then compare same-physical-state task outputs.
4. **Recovery and handoff:** capture F/S/C using the frozen protocol; profile
   and optimize only if needed. Repeat correctness after optimization. Present
   correctness and both performance comparisons; keep unresolved recovery or
   other-engine regressions visible. Update the public contract and developer
   guidance when the migration actually lands, not ahead of implementation.

Pre-migration validation: the existing admission and root-frame tests were rerun
on 2026-10-08: CPU 7 passed, Warp 7 passed (existing MULTICCD warnings), licensed
VSim 7 passed. These prove the origin-state baseline only.

### MuJoCo checkpoint (2026-10-08)

The MuJoCo implementation added the four asymmetric-fixture contracts above,
including independently checked collision placement, moving-joint derivatives,
root-last canonical ordering and nonuniform link-mass DR. All four CPU cases
failed before the implementation and pass afterward (artifacts:
`logs/physx_migration/com_state_20261008/`). CPU/Warp publish `xipos`, translate
tree-referenced `cvel` to each link CoM, and keep `xquat` model axes. Both root
commit APIs translate requested CoM position/velocity using the **new**
orientation. Root readback reuses the canonical base-body row rather than
reassembling a second root state. Warp initializes native derived state before
publishing setup buffers.

At that checkpoint, whole-robot CoM evaluation and mini-cheetah collision
clearance avoided double offsets and recorded the state reference point in
artifacts. The fidelity comparator rejected mixed reference points; other
cross-engine comparisons were not qualified while VSim still used origins.
Unchanged config values described MuJoCo base-CoM height/velocity, so old
checkpoints were not claimed numerically equivalent. The VSim migration and
F/S/C speed-recovery campaign were still pending (continuation below).

Consumer audit: Go2's foot CoMs coincide with model origins; Go2Trot and
mini-cheetah oscillator rewards use contacts/joints/phase rather than geometric
foot positions. Mini-cheetah foot CoMs are 24 mm above model origins, so the
fidelity collision-center offset was adjusted explicitly. Generic foot-height
and slip metrics now refer to foot CoMs. Humanoid base CoM is 151.7 mm above
its origin; initialization, height targets and height-based termination require
deliberate task review/retuning. No automatic task-parameter offsets or policy
compatibility layer were introduced in this backend checkpoint.

Validation for this MuJoCo checkpoint:

- Portable suite: **366 passed, 105 deselected, 1 existing xfailed**; colocated
  `gym` **35 passed**, `learning` **6 passed**. Full Ruff and `git diff --check`
  pass. The portable gate includes the CPU train/checkpoint smoke tests.
- Warp: **38 passed**, including all four new CoM contracts; 21 existing
  MULTICCD unsupported-pair warnings. The first attempt to initialize setup
  with a complete host forward pass exposed 340 constraints at Go2's temporary
  zero pose versus `njmax=256`. Setup now initializes kinematics only, before
  the task's first reset; the configured constraint capacity is unchanged.
  Failed and passing captures are retained under
  `logs/physx_migration/com_state_20261008/`.
- Licensed VSim: **50 passed**, no warnings; its runtime implementation and
  origin-based semantics were not changed in this checkpoint.
- The revised benchmark records all native MuJoCo `qpos/qvel` values before
  and after each batch, with explicit model-origin physical reset recipes,
  fixed inputs/reset masks and unchanged source-fingerprint checks. A short
  four-profile before/after correctness run passed the predeclared equivalence
  tolerances on CPU (256 environments) and Warp (4,096): CPU maximum initial
  `qpos` difference **1.47e-6**, final `qpos` **1.47e-6**, final `qvel`
  **3.01e-6**; Warp initial native state matched exactly, final `qpos`
  **1.53e-5**, final `qvel` **3.37e-4**, with exact sparse-reset state. These
  are maximum absolute native-coordinate differences across all environments,
  **not performance evidence**. Reports are
  `logs/com_state_migration_20261008/physics_{cpu,warp}_comparison.json`.
- The five-process timing capture was stopped after unrelated concurrent
  VLGym sweep jobs caused large timing changes. Those jobs were left untouched.
  **No MuJoCo performance pass or VSim speed recovery is claimed.** Invalid
  captures and quiet-host rerun commands are recorded in
  `logs/com_state_migration_20261008/INVALID_TIMING.md`; source baseline is
  was frozen at `/tmp/qgym-com-before-raUPxp` (since removed; reconstructed
  references are recorded below). Complete the clean 5% CPU/Warp gate
  before promoting this checkpoint, then the VSim F/S/C recovery campaign
  after its matching implementation.

### Unified CoM checkpoint (2026-10-11)

VSim now publishes native link CoM positions and velocities together, retaining
MODEL orientations for public quaternions and link-attached contact forces.
One articulation-state getter fetches all link CoM transforms/velocities and
joint states; the separate MODEL-transform getter supplies model axes. The
redundant velocity getter and per-link `omega × offset` conversion are gone.
Root state reuses the canonical base row. Initial floating-base placement and
both reset APIs translate requested CoM position to MODEL position using the
requested orientation; velocity is already in VSim's native CoM convention.
The SDK documents `transform_type` as getter-only: setters always take MODEL
poses, so using native CoM velocity does not eliminate reset-position conversion.
See `EnvironmentGroup.create_articulation_kinematic_state_command` in the local
SDK API reference (`thirdparty/vlearn/docs/vlearn-docs/html/api.html`).
No new host/device copies, mask-index conversions or native reset calls were
introduced. URDFs and task tuning remain unchanged.

All four asymmetric contracts now also run on VSim. The eight focused VSim
CoM/root-frame cases failed before the fix and pass afterward; the complete
licensed suite passes **54 tests**, including fixed/floating base, contacts,
DR, reset isolation and liveness. Evidence: `logs/com_migration_vsim_{red,green,full}.xml`.
One deliberately bit-exact assertion exposed preexisting VSim rounding:
getters alone are stable, but native `compute_kinematics()` changes poses and
velocities by roughly 0.06–0.30 micro-units without any setter, on both old
and new implementations. Only recomputed VSim body/root isolation uses a
`1e-6` absolute bound; joints and CPU/Warp isolation remain exact and all
analytic/native CoM tolerances are unchanged. Probe evidence:
`logs/com_migration_native_roundoff.md`.

The final sequential gates pass: **374 portable tests** (one existing xfail),
**38 Warp tests**, **54 VSim tests**, **35 colocated gym tests** and **6 learning
tests**, plus Ruff. Warp retains its 21 known MULTICCD warnings. JUnit evidence
is in `logs/com_migration_{portable_full,warp_full,vsim_full,gym,learning}.xml`.
The comparison notebook also passes Marimo's static parsing, cell compilation
and dependency-graph validation; its high-level check CLI stalled, and no
rendered-notebook validation is claimed.

Consumers now use direct per-world, applied `backend.link_mass` weighting for
whole-robot CoM position/velocity, including mass DR. Temporary backend-type
branches and zero-offset transforms were removed. Geometric foot points still
subtract their local CoM offset. New unapplied-action artifacts and their
comparison notebook explicitly require CoM metadata; regenerate unlabelled or
origin-based captures rather than silently comparing different points. Old
policies and humanoid height/end-effector settings remain unqualified until
deliberately reviewed. A common state convention is not contact-model parity.

At this checkpoint the user had two concurrent jobs on this host. Validation
was kept small and sequential; **large performance captures were held**. The benchmark reads
independent native VSim MODEL transforms, CoM velocities and joint state outside
timing, just as it reads native MuJoCo `qpos/qvel`. Its explicit F/S/C reset
encoding preserves one physical model-origin workload, including spinning
resets; it never treats F's incorrect public velocity as an oracle. Config,
input, reset-mask and source fingerprints remain checked.

New frozen references and the unchanged deferred 18-triplet recovery/5% gates
are documented in `logs/com_state_migration_20261011/PROTOCOL.md`. The rebuilt
pre-CoM MuJoCo files match the retained Oct 8 baseline hashes exactly. Current
snapshot paths are `/tmp/qgym-com-origin-W8k4Ug` (S),
`/tmp/qgym-com-fast-PZKuYh` (F), and
`/tmp/qgym-com-mujoco-before-xpFkSx` (MuJoCo reference). No licenses or vendor
binaries were copied. The final candidate is frozen at
`/tmp/qgym-com-candidate-frozen-harness-UZIFnw` (C2), with the exact F/S harness.

Tiny four-environment F/S/C2 comparisons pass all five physical workloads:
backend step, task step without resets, task timeout scheduling, sparse backend
reset and sparse task reset. Initial native states match exactly; final native
velocities and joints also match exactly. The largest final transform-component
difference is `2.98e-8`, in the sparse backend reset. The short timeout workload
does not actually reach a timeout, so it is not evidence of timeout-reset parity.
Strict source/config/input checks and the predeclared tolerances were retained.
Failed license-path starts and an initial harness-mismatch comparison remain
documented in the protocol; neither was accepted as evidence.

These comparisons are correctness-only: one process pair per workload correctly
reports `insufficient_pairs` for performance. Consequently,
**VSim speed recovery and clean CPU/Warp performance gates remain pending**.

### Quiet-host timing follow-up (2026-10-11)

Host-level process and GPU checks confirmed the training/sweep jobs had ended:
roughly 49 GiB RAM and 14 GiB VRAM were available. Desktop/editor services remain;
their GPU activity is recorded, not described as a completely idle GPU. Captures
run sequentially and stop if another Python or GPU compute workload appears.

The first full-size calibration exposed a benchmark confound: physical reset
encoding happened **after** task construction, but construction itself performs
one real physics step. Thus matching recorded initial states did not establish
matching solver/contact history. The revised harness encodes the same physical
pose/twist before construction, records both physical and actual runtime configs,
and validates that only the declared reference-point encoding differs. Native
VSim COM transforms now supplement MODEL transforms and COM velocities. Production
backends and physical-comparison tolerances are unchanged. Failed calibration
artifacts remain under `logs/com_speed_20261011/calibrate/`; they are not speed
passes or proof of a backend bug.

Batch calibration retains 5,000 sparse-reset calls for VSim/CPU but reduces Warp
to 150 calls in **both** cohorts: 5,000 Warp resets took about 39 seconds per batch,
far above the approximately one-second target. Warmup, three measured batches,
independent-process counts, balanced order, and acceptance thresholds are retained.
No old calibration timings are reused in the revised campaign.

The corrected-startup VSim discriminator (4,096 environments, 100 warmup calls,
three 300-step batches) passes with **bitwise-identical native initial and final
states** across F/S/C, including all MODEL/COM transforms, velocities and joint
states. This isolates the startup-history confound for that workload; it does
not establish every long task trajectory. The single triplet is calibration
only, not statistical performance evidence. Source-frozen artifacts and the
subsequent fixed campaign live under `logs/com_speed_startup_20261011/`.

The full VSim campaign completed all **72 triplets** (18 independent comparisons
per workload), with every physical/config/source check passing. Positive changes
below mean slower; intervals are process-paired 95% bootstrap intervals.

| Workload, 4,096 environments | C versus fast mixed-reference F | C versus corrected origin S |
| --- | --- | --- |
| Backend step | +0.50% [+0.24%, +0.90%] | +0.26% [-0.14%, +0.52%] |
| Task step, empty reset mask | +0.74% [+0.40%, +1.05%] | -0.93% [-1.13%, -0.71%] |
| Task step, scheduled timeouts | +0.66% [+0.29%, +0.90%] | -1.23% [-1.51%, -1.11%] |
| Sparse backend reset | +9.11% [+8.33%, +9.47%] | -2.33% [-2.99%, -2.11%] |

Thus all three stepping workloads pass the 5% gate, but **sparse resets fail it**.
The strict full-recovery gate is not met for any workload. Relative to S, task
stepping and resets improve; isolated stepping shows no statistically resolved
improvement. Median sparse-reset latency is F **231.2 us**, S **258.1 us**, and C
**251.9 us** per call. These are simulation/reset measurements with DR disabled,
not full PPO throughput or learning-quality results.

MuJoCo CPU (256 environments) completes five valid pairs each for backend stepping
and sparse resets. Paired latency falls **28.45%** [28.25%, 28.89%] and **32.03%**
[31.25%, 33.58%], respectively; both pass the 5% gate. However, both task-stepping
variants fail the unchanged final native-state tolerance (`qpos` maximum absolute
coordinate difference `0.0533536`). Their timings are **incomparable**, not passes;
the failed artifacts are retained and further repetitions of those cells are
skipped by the predeclared gate. No overall CPU task-performance pass is claimed.

Warp (4,096 environments) completes five valid sparse-reset pairs: latency falls
**0.74%** [0.55%, 1.28%], passing the 5% gate. All three stepping workloads fail
native final-state comparison and remain unqualified. Diagnostics across all
three measured batches distinguish coordinates: CPU's worst task difference is
**0.053354 rad** at native joint 9; Warp's backend-step difference is
**0.00029734 rad** at native joint 9. Warp task cases instead have maximum root
quaternion-component differences of **0.64555** and **0.49322**; these are not
distances or angles. CPU initial translation differs by at most **1.465e-6 m**
(within the declared float32 bound), whereas Warp's recorded initial `qpos/qvel`
match exactly. Do not attribute all later divergence to visible initial rounding.
The cause of those MuJoCo trajectory differences remains open.

The campaign finished in **142.2 minutes**: 87 valid comparisons, five physical
qualification failures, and 20 subsequent repetitions skipped by the predeclared
gate (112 planned comparisons). It was not stopped based on timing outcomes.
The detailed tables, physical diagnostics, provenance and artifact recovery notes
are in `logs/com_speed_startup_20261011/RESULTS.md`. Valid raw JSON is preserved
byte-for-byte in verified gzip archives; failed captures remain intact. The
worktree's 143 captured source fingerprints match the final frozen candidate.
Credential-free source/assets for all four cohorts are preserved in that result
directory's `source_archives/`, with archive digests and verified source hashes.

Final post-capture validation: **378 portable tests**, **35 colocated gym tests**,
and **6 learning tests** pass, with one existing xfail and 109 default-suite
deselections. Full Ruff, touched-file formatting and `git diff --check` pass.
The benchmark startup encoding changed; production backends did not change in
this timing follow-up. Prior CPU/Warp/VSim contract evidence above remains
separate from these performance/trajectory qualifications. At this checkpoint,
VSim reset recovery and full MuJoCo task/step performance sign-off remained open;
the later acceptance decision is recorded below.

### Reset-cost and physical-equivalence diagnosis (2026-10-11)

Follow-up probes use the archived cohorts and preserve the failed campaign
captures and tolerances. No production backend changes were made. Artifacts are
under `logs/com_diagnosis_20261011/`.

**VSim:** the remaining reset cost is adapter conversion/readout work, not another
native reset call, mask compaction, CPU transfer, or DR resampling. With 4,096
worlds and 40 selected resets, current reset latency is about 252 us. Temporarily
substituting the historical readout saves about 12.4 us; additionally precomputing
the fixed MODEL reset position saves about 7.5 us, reaching 232 us versus the
historical 230–232 us. Independent native MODEL/CoM poses, velocities and joints
remain bitwise identical between candidate ablations. These are attribution
probes only: historical readout violates the public CoM contract, and caching is
valid only for this fixed reset pose. Splitting the getters while preserving the
full contract did not improve latency. The CoM offset rotation/subtraction and
additional all-link CoM readout/assembly are the optimization targets; a sparse
reset currently pays for full-world conversion and refresh. Details and separate
profiler evidence: `vsim/FINDINGS.md`. These within-process ablations do not
replace the independent-process performance gate.

**MuJoCo CPU:** both rejected task profiles are explained by initial-coordinate
rounding: up to 1.465 um in x and 2.447 nm in z after float32 CoM encoding/grid
placement and float64 native-offset subtraction. The original final difference
of 0.053354 rad at `RR_hip_joint` is reproduced. Setting only the candidate's
native initial/reset translations to the reference values, then forwarding,
makes every recorded position, velocity, applied torque, phase and contact count
bitwise identical across all 256 worlds and 300 steps. This also holds with all
76 scheduled timeout resets. It establishes numerical amplification of the
initial mismatch, not a changed physical model or PD controller. The axes were
not isolated separately. Details: `cpu/RESULTS.md`.

**MuJoCo Warp:** backend stepping and both task profiles already fail this
trajectory gate between repeats of the same build. A fresh-process candidate
control also diverges from identical integration inputs and phase state. More
directly, repeated native `mjw.forward` calls at fixed positions, velocities,
warmstart, applied forces, controls, activation, time and sleep state produce
different constraint-row ordering and small acceleration/force differences,
despite an identical contact-geometry multiset. This demonstrates native
floating-point/reduction and constraint-order non-repeatability without the
CoM adapter in the loop. The contact-rich closed-loop workload amplifies those
differences; its tight long-horizon maximum-error gate cannot distinguish a
migration regression from the baseline repeatability floor. Details:
`warp/RESULTS.md`. This does not prove every possible migration effect absent.

Next qualification should match native initial/reset states exactly and include
same-build controls, retaining independent short-horizon CoM/velocity/reset
contract tests. Do not retroactively accept rejected timings or loosen their
tolerances. This follow-up establishes causes rather than implements fixes.
The subsequent decision below accepts the VSim reset overhead; MuJoCo task/step
performance sign-off remains open.

Post-diagnosis validation: 378 portable tests pass (one existing xfail), 41
colocated tests pass, and focused CoM/reset checks pass on CPU (15), Warp (8),
and VSim (8). Ruff and `git diff --check` pass. An initial direct pytest launch
was rejected by VSim's required-launcher guard; the supported
`scripts/run_vsim_tests.sh` rerun passes. JUnit artifacts, including that initial
invocation, are retained in the diagnosis directory.

### Acceptance and handoff (2026-10-11)

The measured VSim sparse-reset overhead is **accepted by the maintainer** for
this CoM migration: +9.11% [+8.33%, +9.47%], about 21 us/call, versus the
historical fast implementation. VSim stepping remains within the 5% threshold.
Stop reset optimization here; retain correct CoM positions/velocities, model-axis
orientations and complete state refreshes. This is an explicit acceptance of a
measured regression, not a performance pass or proof of full speed recovery.
Keep the comparator's general 5% threshold and the failed historical reports
unchanged. Future regressions should be measured against this accepted CoM
implementation once its source revision is frozen.

MuJoCo task/step performance qualification remains separate follow-up work:
exact native initial/reset matching for CPU, and same-build repeatability
controls for Warp. Their rejected timings are still not accepted evidence.
Humanoid initialization/height settings, affected foot metrics and older policies
also need deliberate review; this handoff does not retune tasks or claim policy
equivalence.

## Main promotion preparation (2026-10-03)

The candidate is QGym's `bigred` branch at `ebcfd8b9`, plus the preparation
changes described here. The target is `LampLighterLab/QGym:main` at `f0424249`.
BigRedGym's classroom-only pruning is outside this promotion. Keep the research
evaluators, campaign/profiling tools, VSim launcher, and root developer guidance.
Existing mini-cheetah reward weights and the adaptive pendulum learning-rate
schedule are retained; this preparation does not change training or physics.

Preparation enables the portable CI gate on `bigred`/`cdx`, adds manual runs,
and makes file-size checks cover the full push/PR range. The required `uv.lock`
is explicitly exempt from the 100 KiB limit in CI and pre-commit. Cloud
notebooks now default to QGym `main` and use frozen installation without an
unlocked fallback. SDK setup instructions and the VSim launcher explicitly
select their locked optional dependencies. A focused zero-interval threading
regression restores coverage for the CSV writer's timer-free loop.

Fresh validation:

| Check | Result |
| --- | --- |
| Portable suite | 309 passed; one existing strict deployment-parity xfail |
| Colocated `gym` / `learning` | 32 / 6 passed |
| MuJoCo Warp | 31 passed; existing MULTICCD fixture warnings |
| Licensed VSim | 47 passed |
| Unitree SDK / threading | 17 passed, including the new zero-interval case |
| Fresh frozen install without vendor sources | Passed; portable suite also passed in that clone |
| Ruff / wheel and source-distribution build | Passed |
| CI configuration | YAML/shell checks and 12 file-size scenarios passed locally |

Unitree checks used the pinned SDK and real Cyclone DDS 0.10.2 in an isolated
temporary environment, with no robot connection or changes to the working
environment. Hosted CI still excludes the optional backend/SDK groups.

The portable suite exercises CPU PPO updates, checkpoint reload, and resume.
Separate Warp/VSim smokes each completed two updates and resumed through update
three, with finite model, inference, and evaluation tensors. They used seed 7,
16 environments, 100 Hz policy/control/physics, 128 rollout samples, 64-sample
minibatches, and two optimizer steps per update. Artifacts are under
`logs/main_promotion_20261003/`; these small smokes establish execution, not
learning quality. The failed
[learning calibration](MIGRATION_PLAN.md#streamlining-regression-calibration)
remains unresolved.

### Merge handoff

`main` is not an ancestor of `bigred`. An isolated ordinary merge of the audited
`main` tip produced 11 content/add-add conflicts and five modify/delete conflicts
in legacy interfaces and tests. Main's relevant fixes are already represented
in the modern implementation. Resolving those conflicts with the existing
`bigred` files/deletions produced a tree **identical to `bigred`**, verified with
`git diff --cached --exit-code HEAD`. The fresh-install test above also ran on
that resolved tree.

After committing and pushing the preparation changes, reconcile `origin/main`
into `bigred`, preserving the modern implementations and intentional legacy
deletions, then promote through a normal PR. Recheck if either remote tip has
moved. Promotion to `main` remains a separate step; this preparation does not
change `main` or commit a merge.

Outstanding work remains separate: full-batch startup DR, deployment
residual-action observation parity (the explicit xfail), learning-quality
calibration, and the incomplete DR/transfer campaign. A passing source gate
does not close those research and deployment questions.

## Pendulum algorithm validation (2026-10-07)

Current control-learning implementations and their pendulum coverage:

| Algorithm / variant | Registered task and runner | Pendulum learning evidence |
|---|---|---|
| `PPO2` | `pendulum` / `OnPolicyRunner` | CPU swing-up and stabilization validated below |
| `SAC` | `sac_pendulum` / `OffPolicyRunner` | CPU swing-up/stabilization validated below with PPO2's physical task and rewards |
| SAC with PSD critic | `psd_pendulum` / `PSACRunner` / `DenseSpectralLatent` | Pending; shares the SAC update algorithm |
| `StateEstimator` | No registered task | Supervised state estimation, not a pendulum controller |

The PPO2 tuning followed scaling, initialization, reward weights, then
hyperparameters. All CPU comparisons used the user's 25 Hz control / 50 Hz
simulation settings, 256 environments, 4,096 samples per update (16 steps per
environment, or 0.64 s), full-rollout optimizer batches, 24 gradient steps,
and 200 updates. This is a separate profile from the failed 100 Hz
[learning calibration](MIGRATION_PLAN.md#streamlining-regression-calibration);
those earlier results remain failed evidence. W&B was disabled, and
PyTorch used one CPU thread per process.

Evaluation uses deterministic actions for 15 s, requiring `abs(wrapped_angle)
< 0.14 rad` and `abs(angular_velocity) < 0.5 rad/s` throughout the final 2 s.
The fixed suite contains a 17x17 angle/velocity grid over `[-pi, pi] x [-5, 5]`,
17 hanging starts at `pi +/- 0.1 rad` with zero velocity, and 17 near-upright
starts in `[-0.2, 0.2] rad` with zero velocity. Final checkpoint 200 is the
reported checkpoint; intermediate evaluations were diagnostic only.

Sequential seed-7 comparisons held initial network weights and rollout
geometry constant. Each row includes preceding changes:

| Change | Grid success at update 200 | Hanging success | Finding |
|---|---:|---:|---|
| Original rewards/scales, reduced CPU sample count | 14.9% | 0% | Learns to settle downward |
| Action scale 1 → 5 Nm; explicit sin/cos scale 1 | 18.0% | 0% | Initial torque clipping rises to 32.0% |
| Initial action standard deviation 1 → 0.5 | 24.9% | 0% | Initial clipping falls to 4.9%; scaling/init alone do not solve swing-up |
| Velocity penalty weight 0.1 → 0.001 | 0% | 0% | Swings up, but final equilibrium is biased by 0.150 rad; earlier checkpoints passed and are not substituted for the final one |
| Periodic equilibrium reward | 100% | 100% | Equivalent angles at 0 and 2pi now earn equal reward; updates 50/100/150/200 all pass |
| Adaptive actor LR ceiling 0.01 → 0.001 | 100% | 100% | Avoids the original first-update 100x learning-rate rise |

Observed scaled velocities initially span approximately [-1.40, 1.37] at the
1st/99th percentiles; sin/cos already lie within [-1, 1]. Network architecture,
weight initialization, uniform reset ranges, gamma=0.95, lambda=0.98, and
entropy weight remain unchanged. At swing-up energy near the bottom, the old
velocity term contributes about -3.82 versus +0.49 from the energy term.
Reducing that penalty permits the energy-building phase. Separately, the old
equilibrium reward used unwrapped angle despite periodic observations; its
full-revolution invariance now has focused regression coverage. An analytic
swing-up controller catches all 81 starts of a smaller reference grid at
these same physics/control settings.

The final settings were also trained through the ordinary `train.setup` /
`OnPolicyRunner.learn` initialization path, without replacing the initial
weights or reseeding the environment after construction:

| Seed | Grid / hanging / near-upright success | Final angle RMSE | Mean catch time |
|---|---|---:|---:|
| 7 | 100% / 100% / 100% | 0.0104 rad | 1.81 s |
| 17 | 100% / 100% / 100% | 0.0226 rad | 1.73 s |
| 27 | 100% / 100% / 100% | 0.0073 rad | 1.82 s |

All three runs pass every diagnostic checkpoint from update 50 onward.
Each final run collects 819,200 transitions; the pendulum config now declares
the tested 256-environment/4,096-sample geometry explicitly. This evidence is
for PPO2 on MuJoCo CPU and these three seeds; it does not establish PSD-SAC or
Warp/VSim learning quality. SAC's subsequent validation is recorded separately
below.

Artifacts remain gitignored under `logs/pendulum_tuning/`: per-run resolved
configs, source snapshots, checkpoints, evaluation trajectories, reward-term
distributions, and rollout mean/std/quantiles for observations, actions,
rewards, and returns. `task_config_seed{7,17,27}/summary.json` and
`validation_summary.json` contain the final scores. `learning_comparison.png`
shows the ablations; `policy_distributions.png` shows validation trajectories,
torque histograms, final angles, and weighted reward contributions. The local
`probe.py` and `plot_results.py` retain the experiment and plotting commands.

Validation: focused reward-invariance and pendulum training/resume tests,
the portable and both colocated suites, and Ruff pass. No PPO2 update math,
normalizer implementation, or physics backend was changed.

### SAC with the same physical task and rewards

`PendulumSACCfg` inherits PPO2's physical settings, scales, reset distribution,
and 10-second time limit. Observations, observation noise, and reward methods
and weights remain shared. Both act at 25 Hz with 50 Hz physics, observe
`[sin(theta), cos(theta), omega/5]`, and can apply +/-5 Nm. Environment population
and learner settings are SAC-specific; copying PPO2's optimizer geometry was
not an appropriate sample-efficiency comparison.

Reference settings were checked against primary implementations and results:

- [RL Zoo's published SAC Pendulum-v1 agent](https://huggingface.co/sb3/sac-Pendulum-v1)
  reports a 20,000-transition training budget and learning rate 1e-3. The
  [maintained configuration](https://github.com/DLR-RM/rl-baselines3-zoo/blob/master/hyperparams/sac.yml)
  retains those settings. That pendulum has different physics/rewards; its
  reported score is not this project's physical acceptance criterion.
- [Stable Baselines3 SAC](https://stable-baselines3.readthedocs.io/en/master/modules/sac.html)
  uses 256-sample minibatches, gamma 0.99, tau 0.005, and automatic entropy
  tuning. Its [policy implementation](https://stable-baselines3.readthedocs.io/en/master/_modules/stable_baselines3/sac/policies.html)
  uses 256/256 ReLU networks by default.
- [Spinning Up SAC](https://spinningup.openai.com/en/latest/algorithms/sac.html)
  explicitly maintains one optimizer update per new transition. The
  [SAC algorithms and applications paper, Appendix D](https://arxiv.org/pdf/1812.05905)
  also specifies 256-sample batches, 256/256 ReLU networks, gamma 0.99,
  target updates every gradient step, and tau 0.005; its general learning
  rate is 3e-4.

The reference-informed Q2 profile collects one transition from each of 16
parallel environments, then performs 16 optimizer steps with 256-sample replay
batches. It uses a one-million-transition replay capacity, 1,024 uniform-action
warmup transitions, gamma 0.99, Polyak retention 0.995, learning rates 1e-3,
and target entropy -1. Initial temperature 0.01 is adapted to Q2's dt-integrated
reward scale. The actor uses the existing `ChimeraActor` with two shared 256-unit
ReLU layers, its linear latent projection, and mean/log-std heads; critics use
256/256 ReLU networks. Log standard deviation is bounded to [-20, 2]. This is
an adaptation of the reference settings, not an exact SB3 implementation.
The selected final checkpoint is update 1,500: 24,000 learned transitions plus
1,024 warmup transitions, or 25,024 collected samples.

Correctness fixes are separate from that configuration:

- The actor's nested dictionaries now use `activations`; the former
  `activation` key was silently ignored by `create_MLP`.
- Target critics update after every gradient step, rather than once after an
  entire group of optimizer steps. With the original aligned profile and
  seed 7, restoring the old cadence yields 0/323 successful starts versus
  323/323 with the fix, at identical sample/update budgets.
- SAC preserves the final physical observation before reset and bootstraps
  across time limits. True failures remain terminal. Time-limit transitions
  retain their ordinary reward instead of being routed through failure reward
  masking. A regression covers pre-reset versus reset state and both end types.
- Checkpoints save target critics and restore temperature in place, preserving
  the optimizer's parameter reference. Temperature is created on the requested
  device, warmup respects action bounds, and local vitals are recorded.

Replay contents and RNG state are not checkpointed: resume rebuilds replay,
so it is not an exact continuation of sampling. Older SAC checkpoints lacking
saved target critics remain usable for inference but cannot fully resume.
The unit regression verifies identical next optimizer updates when a checkpoint
is given the same replay data and RNG state.

The same 323-start physical suite as PPO2 is used: deterministic actions for
15 s, with angle below 0.14 rad and speed below 0.5 rad/s throughout the final
2 s. Evaluation runs at the training policy frequency and uses clean
observations. Final checkpoints are chosen before evaluating the runs.

Earlier comparisons remain visible; none changes task physics or reward weights:

| Profile | Samples | Successful starts, seeds 7 / 17 / 27 | Finding |
|---|---:|---|---|
| PPO2-style collection/batches, SAC LR 1e-4 | 819,200 | 323 / 322 / 311 | Only 24 optimizer updates per 4,096 new samples; hanging swing-up can be slow |
| Same, actor/critic LR 3e-4 | 819,200 | 261 / 259 / 259 | Rejected; all hanging starts fail |
| Same baseline, initial alpha 0.001 | 819,200 | 0 / 246 / 323 | Rejected; substantially more squash saturation and inconsistent learning |
| Same baseline, initial std 0.65 | 819,200 | 319 / 319 / 318 | Matches initial physical torque spread more closely, but does not solve reliability |
| Baseline extended to update 400 | 1,638,400 | 323 / 323 / 323 | Works, but inefficient learner geometry remains |
| Reference-informed profile, before timeout correction | 25,024 | 323 / 323 / 0 | Seed 27 stabilizes at 0.239 rad, outside the physical gate |

The reference-informed profile already passed all starts at 9,024 samples for
seed 7, but that run temporarily regressed to a 0.149-rad equilibrium at
17,024 samples. Intermediate success does not replace the preselected final
checkpoint or establish reliability.

With corrected time-limit handling, all three seeds pass all 323 starts at the
preselected final checkpoint, using 25,024 samples and the ordinary production
config and initialization:

| Seed | Grid / hanging / upright success | Final angle RMSE (rad) | Mean catch time (s) | Applied torque near limit |
|---|---|---:|---:|---:|
| 7 | 100% / 100% / 100% | 0.0288 | 2.04 | 2.90% |
| 17 | 100% / 100% / 100% | 0.0552 | 2.10 | 2.73% |
| 27 | 100% / 100% / 100% | 0.0228 | 1.45 | 3.51% |

All three also pass at the preceding 17,024-sample checkpoint; only seed 7
passes all starts at 9,024 samples. This establishes learning for these three
seeds on MuJoCo CPU. Warp, VSim, and PSD-SAC are not covered. The earlier PPO2
checkpoints used a coarser evaluation schedule, so this is not a measurement
of either algorithm's minimum sample requirement.

A public-CLI resume of seed 7 from update 1,500 through 1,510 also passes all
323 starts (final angle RMSE 0.0757 rad). The portable gate passes 330 tests
with one existing expected failure; colocated gym and learning suites pass
32 and 7 tests respectively. Ruff passes.

Scaling diagnostics distinguish actuator clipping from tanh saturation.
On a common 17x17 observation grid with 128 stochastic draws per state, the
original nominal-std-0.5 comparison gives PPO2 2.37-2.39 Nm applied torque
standard deviation and 4.5-5.9% hard clipping, versus SAC 1.90-2.04 Nm and
zero hard clipping. SAC's near-limit fraction (|torque| > 4.9 Nm) rises from
roughly 3-4% to 14-18% in the rejected low-temperature trials. These fixed-state
probes are separate from closed-loop trajectory statistics. Initial reference
exploration instead starts with uniformly sampled bounded actions.

The final policies have zero hard actuator clipping. Their deterministic
evaluation trajectories spend 2.7-3.5% of samples above 4.9 Nm in magnitude.
On the broad fixed-state stochastic probe, the same policies instead have
49-57% near-limit actions: strong actions far from the goal are compatible
with successful swing-up. Saturation alone does not diagnose a bad policy.

Artifacts remain gitignored under `logs/sac_pendulum_validation/`: resolved
configs, source snapshots, checkpoints, per-term vitals, rollout observation /
action / pre-squash / Q statistics, and full evaluation trajectories. The local
`probe.py`, `evaluate_saved.py`, and plotting scripts retain the experiment
recipes. `action_scaling.json` records command/applied torque quantiles,
clipping, near-limit fraction, and the squash derivative; `action_scaling.png`
visualizes the initial comparison and rejected temperature trial.
`timeouts_distributions.png` shows the final learning curves, hanging-start
trajectories, torque distributions, final angles, and per-term rewards.
`validation_summary.json` records the final profile, all three seeds, and the
resume check; the corresponding raw trials are in `timeouts_seed{7,17,27}/`.

### Pendulum value calibration and bootstrap sweep (2026-10-08)

This campaign measures absolute critic calibration as well as deterministic
swing-up. PPO varies GAE lambda (`0`, `0.9`, `0.98`, `1`) and environment count
(`16`, `64`, `256`, `1024`) at fixed 4,096-sample rollouts, 4,096-sample optimizer
batches, 24 gradient steps, and 200 updates (819,200 fresh transitions).
Trajectory fragments are therefore 256, 64, 16, and four policy steps.

SAC does not use GAE; injecting a lambda setting would not change its updates.
Its environment sweep uses `4`, `16`, `64`, and `256` environments with one
collected step per environment and one gradient update per fresh transition.
Warmup is fixed at 1,024 transitions, followed by 24,576 learned transitions.
The resulting gradient bursts and warmup steps per environment differ with
population, so this is a data-collection/cadence experiment, not a SAC return-
horizon sweep. SAC's diagnostic lambda-return estimators are evaluation only.

Both algorithms retain the same pendulum physics, rewards, reset distribution,
25 Hz control and 50 Hz physics. Their original discounts remain 0.95 (PPO)
and 0.99 (SAC); raw value magnitudes are not comparable across algorithms.
Every cell uses seeds 7, 17, and 27. Network construction has an isolated seed
so environment-count-dependent RNG consumption cannot change initial weights.
PPO population changes trajectory length, state diversity, and temporal
correlation together. Defaults are not tuned during the experiment.

The initial audit found a PPO timeout bug: collection saved reset observations
as successors, the GAE helper bootstrapped time limits from the current state's
value, and timeout steps lost ordinary reward. Collection now saves the final
physical successor before reset. Timeouts retain ordinary reward and bootstrap
from that successor; genuine terminal transitions have no bootstrap. Both kinds
of episode boundary stop GAE propagation into the next episode. Hand-calculated
mixed-boundary tests and real pendulum collection tests reproduce the original
failure and verify the correction. Three additional paired controls execute the
pre-fix runner/reward/GAE source from commit `ea7dde7`, separately from the sweep.

Physical evaluation uses the same 323 starts and 15-second deterministic run as
the earlier validations, requiring the final two seconds within 0.14 rad and
0.5 rad/s. Checkpoints at 25%, 50%, and 100% of each fixed sample budget are
reported; the final checkpoint is selected in advance for value calibration.

Value probes freeze each final stochastic training policy on 40 common states.
Each state has 16 independent Monte Carlo reference continuations and 16 separate
target continuations. PPO references integrate ordinary rewards for 512 steps;
SAC references integrate `reward - alpha * log_probability` for 1,024 steps
with checkpoint temperature frozen. Episode limits are extended only for this
continuing-task evaluation. Neither reference uses a learned tail value.
The remaining discount multipliers are about 3.9e-12 and 3.4e-5, respectively;
these are multipliers, not absolute bounds on unbounded entropy rewards.

Predictions are compared with independent reference means using signed bias,
RMSE, explained variance, and reference standard errors. One-step TD residuals,
twin-Q disagreement, n-step and finite lambda returns, target variance, and
zero-tail controls accompany calibration. Explained variance can remain high
despite a large constant value offset. SAC target critics are explicitly loaded
for these diagnostics; inference-only loading otherwise restores only online Qs.

All 63 training runs and evaluations completed. Initial network parameters
match exactly within each algorithm/seed across every cell, including the
legacy controls. Training loss checks remain finite. Parameter finiteness is
checked at diagnostic intervals, not at every update.

For PPO, final critic RMSE against stochastic Monte Carlo values is below
(mean ± sample standard deviation across the three training seeds):

| Environments (fragment steps) | lambda 0 | lambda 0.9 | lambda 0.98 | lambda 1 |
| --- | --- | --- | --- | --- |
| 16 (256) | 0.0887 ± 0.0094 | 0.0852 ± 0.0059 | 0.0949 ± 0.0042 | 0.1019 ± 0.0124 |
| 64 (64) | 0.0917 ± 0.0065 | 0.0784 ± 0.0092 | 0.0950 ± 0.0088 | 0.0983 ± 0.0070 |
| 256 (16) | 0.0973 ± 0.0117 | 0.0709 ± 0.0048 | 0.0764 ± 0.0104 | 0.0745 ± 0.0117 |
| 1024 (4) | 0.0891 ± 0.0065 | 0.0784 ± 0.0082 | 0.0778 ± 0.0093 | 0.0724 ± 0.0060 |

All lambda-0.9 and lambda-0.98 runs pass all 323 physical starts, regardless
of population. Of all 48 PPO runs, 46 pass every start. Lambda 0 at 256
environments fails swing-up for seed 27: 214/323 total, 0/17 hanging starts,
and 17/17 upright starts. Its value RMSE is 0.1075 and stochastic MC mean
return is 0.4114, versus 0.0698 and 0.5503 with lambda 0.98 for that seed.
Lambda 1 at 16 environments misses one start in seed 7 (322/323); it settles
at 13.84 seconds, too late for the final-two-second requirement. The miss is
retained even though its final angle and velocity are within the limits.

Longer fragments and larger lambda therefore do not monotonically improve
critic quality. Four-step fragments work across all tested lambdas/seeds.
Lambda 0.9 has the lowest mean critic RMSE at 16, 64, and 256 environments;
lambda 1 is lowest at 1024. This small sweep does not establish a unique
optimum. The existing lambda-0.98 / 256-environment defaults remain unchanged.

SAC passes all 323 physical starts in every one of its 12 runs, but its critic
has a persistent negative soft-value offset. Population-level means are:

| Environments | Soft-value bias | Value RMSE | Explained variance | One-step TD RMSE |
| --- | --- | --- | --- | --- |
| 4 | -2.142 | 2.144 | 0.977 | 0.033 |
| 16 | -2.112 | 2.115 | 0.958 | 0.040 |
| 64 | -2.092 | 2.093 | 0.987 | 0.024 |
| 256 | -2.109 | 2.110 | 0.984 | 0.037 |

Mean soft Monte Carlo returns are 5.38–5.40, so predictions are about 39%
too low. The offset is much larger than the reported Monte Carlo uncertainty.
Good task performance, high explained variance, and small Bellman residuals
do not establish accurate absolute values. Changing environment count alone
does not remove this bias at the fixed 24,576-gradient-step budget.

Frozen-policy return targets nevertheless benefit from bootstrapping. The
table uses the reference PPO configuration (256 environments, lambda 0.98)
and SAC configuration (16 environments), averaging the three seeds. Each
entry compares the mean target's RMSE with an independent MC reference;
bootstrap uses online V for PPO and target soft V for SAC.

| Horizon | PPO bootstrap / zero-tail RMSE | SAC bootstrap / zero-tail RMSE |
| --- | --- | --- |
| 1 | 0.0627 / 0.5901 | 2.0958 / 5.4188 |
| 4 | 0.0347 / 0.5465 | 2.0237 / 5.3840 |
| 16 | 0.0144 / 0.3940 | 1.7856 / 5.1979 |
| 64 | 0.0006 / 0.0505 | 1.0830 / 3.5779 |
| 256 | 0.0006 / 0.0006 | 0.1565 / 0.5192 |

At PPO's 256-step horizon, gamma**256 is about 1.98e-6, so a learned tail
contributes almost nothing. Longer targets reduce bootstrap bias but raise
within-state sampling variance; the figures also report single-target RMSE
and variance, rather than only errors after averaging replicas. These are
frozen-policy estimator comparisons, not additional training ablations.

Slow SAC target convergence is one plausible mechanism for its offset. In an
idealized constant-reward state with exact online fitting, gamma 0.99 and
Polyak 0.995 contract target error by `0.995 + 0.005 * 0.99 = 0.99995` per
optimizer step. The e-folding time is about 20,000 updates; 24,576 updates
retain about 29% of an initial offset. This calculation does not establish
causality: changing policy/temperature, replay coverage, nonlinear fitting,
and twin-critic pessimism also affect the measured values. No target-rate or
training-budget tuning was added to this sweep.

The timeout controls all pass 323/323 starts before and after the correction.
Their old-to-corrected value RMSEs are 0.0786→0.0710, 0.0912→0.0884, and
0.0597→0.0698 for seeds 7/17/27. The correction is justified by the boundary
contract tests; these runs do not show a consistent RMSE improvement.

Artifacts and the frozen protocol are under
`logs/pendulum_bootstrap_20261008/`. `scripts/sweep_pendulum_bootstrap.py` runs
fresh worker processes; `scripts/pendulum_value_probe.py` implements the common
evaluation. The local `summarize.py` produces CSV/JSON tables and figures,
keeps legacy controls separate, and marks missing cells rather than filling
them with other seeds. Concurrent worker times are not comparative benchmarks.
`summary.json`, `cells.csv`, and `target_estimators.csv` contain all final
results. `ppo_value_heatmaps.png`, `ppo_target_heatmaps.png`, and
`sac_summary.png` show the main sweep; `bootstrap_horizons.png`
shows horizon sensitivity for fixed policies. Physical learning curves and
timeout controls are retained separately. `initialization_check.json` confirms
exact initial-network equality for all 63 cells.

Validation: 336 portable tests pass (95 deselected, one existing expected
failure), plus 43 colocated gym/learning tests; Ruff passes. Short corrected
PPO, legacy PPO, and SAC cells all complete training, checkpoint reload, physical
evaluation, and independent value probes.

### Go2Trot PPO minibatch alignment (2026-10-08)

Decision: retain the Go2Trot baseline of 32,768 samples per optimizer minibatch,
32 gradient steps per network, and 65,536 fresh transitions per update (16 steps
per environment at 4,096 environments). The RSL-RL-matched experiment below
regressed sample efficiency and yaw tracking. The base config is also restored
to its original 32,768-sample minibatches, 24 gradient steps, and 65,536-sample
rollout; Go2Trot retains its 32-step override.

The experiment used 24,576 samples per optimizer minibatch and 20 gradient
steps per network. These match RSL-RL 5.5.1's four minibatches and five epochs
when using 4,096 environments and its documented 24-step example. The matched
rollout collected 98,304 fresh transitions per update, or 24 steps per
environment. Task physics, rewards, observation/action scales, domain
randomization, networks, learning rates, and the 550-update budget were
unchanged. Observation normalizers were disabled. The experiment did not
address the separate normalization or actor-only adaptive-learning-rate findings.

With the matched geometry, the minibatch generator drew four complete
24,576-sample batches per shuffle. Twenty steps processed 491,520 samples per
network, using every fresh transition exactly five times. The retained baseline
uses a 65,536-sample rollout, 32,768-sample minibatches, and 32 steps:
1,048,576 sample presentations per network, with 16 uses each.

The paired validation uses seeds 7, 17, and 27 on MuJoCo Warp / RTX 5080,
4,096 environments, 100 Hz policy/control/physics, and 550 updates. Each seed
uses identical initial actor and critic weights across the two profiles. Final
checkpoint selection is fixed at update 550. That gives the new profile 50%
more fresh transitions. An additional comparison holds samples equal:
baseline update 450 versus new update 300, both 29,491,200 transitions.
Evaluation uses 100 environments across ten balanced commands, both basic
and randomized resets, five seconds per episode, and a 0.5-second settling
exclusion for tracking metrics.
Evaluation is deterministic, disables pushes, and retains configured physical
randomization. Native Warp evaluation was added after the initial CPU survival
regression; both backends' results are retained. Device RNG differences mean
CPU-versus-Warp comparisons do not isolate physics alone.

Before the runs, the acceptance screen requires finite model/loss tensors,
final-20-update mean training reward at least 90% of baseline, survival loss
at most five percentage points overall / ten points per command, and each
forward/lateral/yaw RMSE no greater than
`max(1.10 * baseline, baseline + 0.05)` in physical units. Survival accompanies
tracking because the latter is measured only until failure. Gait, actuator,
and per-term reward diagnostics are retained alongside the screen.

The initial optimizer-only comparison retained the 65,536-sample rollout:
two full minibatches per shuffle, a randomly omitted 16,384-sample remainder,
and 7.5 average uses per transition. All three seeds failed CPU survival checks.
Seed 7 improved final training reward from 5.729 to 5.869, but randomized-reset
survival fell from 98% to 87%. For seed 17, forward-0.5-m/s survival fell from
100% to 80%; for seed 27, forward-3-m/s survival fell from 100% to 60%.
The initial seed-7 failure prompted the full-rollout experiment. These failures
remain under `logs/go2trot_rsl_optimizer_20261008/`, including seed-7 diagnostic
checkpoints 0, 100, and 250.

The completed 98,304-sample rollout experiment also fails the declared
learning-quality screen. At update 550, native Warp randomized-reset results
are below; arrows denote baseline to matched geometry. The screen includes
both reset modes and individual commands, beyond the aggregate values shown.

| Seed | Survival | Forward RMSE (m/s) | Yaw RMSE (rad/s) | Native Warp screen |
| --- | --- | --- | --- | --- |
| 7 | 96% → 98% | 0.265 → 0.255 | 0.552 → 0.594 | Pass |
| 17 | 97% → 100% | 0.229 → 0.231 | 0.466 → 0.561 | Fail: yaw, both reset modes |
| 27 | 100% → 99% | 0.297 → 0.252 | 0.551 → 0.636 | Fail: yaw, both reset modes |

CPU evaluation reproduces the yaw failures for seeds 17 and 27. Seed 7 also
fails its CPU randomized forward-3-m/s survival check (100% to 80%). Final
training rewards retain 95.11%, 98.47%, and 99.38% of the paired baselines,
and all model/loss checks remain finite. Thus comparable aggregate reward and
high survival do not establish equivalent tracking or gait quality. Mean
native randomized contact-phase agreement falls from 63.82% to 59.25%; actuator
diagnostics show no consistent improvement across seeds.

Final-update comparisons use 54,067,200 fresh transitions for the new profile
versus 36,044,800 for baseline. At exactly 29,491,200 samples, every seed fails
the screen on both evaluation backends. Mean randomized forward RMSE rises
from 0.273 to 0.399 m/s on native Warp (CPU: 0.278 to 0.388 m/s). The matched
geometry still learns, but requires more samples for comparable forward
tracking and retains worse yaw tracking at update 550. Similar learning quality
is not established, so the baseline defaults are restored. Overlapping GPU
workloads make these runs unsuitable for comparative speed claims.

Resolved configs, checkpoints, finite-value checks, per-term training rewards,
evaluation trajectories, and reproduction scripts remain gitignored under
`logs/go2trot_rsl_rollout_20261008/`. `comparison.json` and
`comparison_warp.json` record the CPU and native Warp screens; their PNGs show
final-update curves and diagnostics. `same_samples.png` and
`same_samples_warp.png` show the equal-sample comparison. Initial actor/critic
weights and physical configs match exactly within each seed.

Validation after restoring the baseline: 330 portable tests pass (95 deselected,
one existing expected failure), plus 32 colocated gym tests and seven learning
tests. Ruff passes. The campaign's CPU/GPU execution smokes passed, and a
generator probe confirmed exactly 20 minibatches and five complete passes for
the experimental configuration.

## Rebase verification (2026-09-08)

Compared `cdx_freeze` with `cdx` and restored the reference Warp step,
keyboard dispatch, canonical viewer pose, yaw reward, constraint capacity,
VSim solver setting, and matching lockfile. The pre-rebase auto-stash contained
70 additional project files, including the missing friction fixture and the
SDK/streamlining work; those sources are recovered, with the stash retained
and archived vendor binaries/licenses excluded.

Validation: 309 portable tests passed with one existing expected failure,
31 Warp tests passed, 47 VSim tests passed, and 38 colocated tests passed.
Lock validation, Ruff, and package builds passed. Matching seed-7 pendulum
smokes at 100 Hz completed two updates and checkpoint reload/resume on both
GPU backends. These short smokes establish execution correctness, not learning
quality or a speed baseline. The prior failed
[learning calibration](MIGRATION_PLAN.md#streamlining-regression-calibration)
remains unresolved.

Reference-gait weights remain deliberate tuning differences: `reference_traj`
is 3.0 versus 0.5 in `cdx`, and `swing_grf`/`stance_grf` are each 1.5 versus
0.5. Their effect on trained policies has not been established by this audit.
The existing deployment residual-action clipping mismatch remains an expected
failure. The 16 optional Unitree integration tests were not run because the
native Cyclone DDS dependency is unavailable in the current environment;
the SDK fetch helper verified the configured source revision.

Commands, original diffs, recovery manifest, and test/training artifacts are
under `logs/rebase_audit/20260908/README.md`.
