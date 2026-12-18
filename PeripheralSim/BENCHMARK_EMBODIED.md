# ROSWorld embodied motor benchmark v2

The benchmark evaluates visually grounded physical manipulation of a keyboard
and mouse to accomplish official OSWorld tasks. It is not a GUI-agent benchmark
with a robotic execution wrapper. The policy must select physical contact
locations, motion direction, stroke depth, posture and release motions.

## Public boundary

Inputs are the full Eye and Top simulated-camera renders, fixed camera K/T
calibration, the robot's own joint/tool poses and contact-force sensors, recent
model-chosen motions and their measured robot results, and the task instruction.
Sensor floats in model text are rounded to six decimal places; audit logs retain
full precision. The model receives no target key coordinates, mouse pose,
software cursor query, DOM/accessibility tree, evaluator state or raw guest image.
The raw guest image updates the physical monitor texture and is retained for audit.

All four single/dual probe/Inspire embodiments expose `hand_contact_forces_N`
per arm: world-axis net force `[Fx,Fy,Fz]` in newtons for every enabled rigid body
under the composed Hand or Probe root. This includes the palm/base, thumb and all
finger segments, or the entire rigid probe. The same link forces are retained in
the physics-step trajectory. `fingertip_contact_force_N` remains the tracked-tip
sensor for compatibility; motion references still use that tip. Sensors are not
filtered by device: self and mutual contacts are included. Net forces may cancel;
they do not expose contact points, contacted-object identities or device/software
state. Historical trials retain their original observations and frozen code.

The only executable actions are `robot_step`, `wait`, and `done`. For the single-arm
rigid probe, `single-arm-probe-tip-v1` specifies world-axis relative probe-tip
translation and rotation plus duration: `skill`, `arm_delta`, `seconds`.
Native hands and dual probes retain their existing wrist/tip reference selection
and hand target vectors. Generic robot-only
IK/PD tracks these commands. It never selects a peripheral contact point, checks
whether a named key was pressed, chooses a GUI target, stops on a device event,
or supplies a release not explicitly commanded by the model.

Each response contains 1-8 explicit actions, each movement <= 0.08 m and rotation
<= 0.35 rad, each timed action 0.05-1.0 s, total duration <= 2.0 s, and summed
translation path length <= 0.24 m. The whole response is validated before any
segment executes. done must be last. One completed reply consumes one of the configured
model steps, including an invalid reply. This is a bounded open-loop motion
sequence followed by a fresh observation, not a built-in tap or click skill.

Neutral examples show relative approach, small down/up strokes, withdrawal,
physical lateral pushing and rotation around one's own tip. They contain no
scene-specific target coordinates or task solutions. Holding remains possible
if the model does not command a release. Camera capture and API waits pause
physics. Completed physical down/up gestures are replayed in the guest at their
measured simulation-time spacing; unintentional input is retained and scored.

## Evaluation

The current Eye camera is on the centreline at [0, -0.55, 0.33] m,
looking toward the monitor centre [0, 0.16, 0.33] m, with a 12.787305576715296 mm focal length.
Yaw and pitch are zero. A fixed -2.671295141994048 mm vertical aperture offset and
3840×2560 (3:2) raster keep screen, keyboard and mouse in the full render without
tilting or cropping. The screen top and keyboard bottom have approximately 2%
vertical margins. Camera trials using earlier geometry remain historical diagnostics.
The four probe/Inspire single/dual profiles use the same compact desk layout:
keyboard centre [0, -0.030, 0] m, mouse centre [0.31, -0.045, 0] m, and an unchanged
36-inch monitor panel. Its unoccluded projection covers approximately 39.5% of
the full Eye raster. Left dual-arm bases mirror the right base at X=-0.30 m;
odd-numbered arm joints negate the right neutral angles. The worker supports
independent and simultaneous generic motor commands for both arms.
The Inspire profiles have hand-specific frozen initial arm angles:
palms are horizontal and face down, fingers point toward world +Y, and palm
anchors are [0.22, -0.08, 0.30] m on the right and its X mirror on the left.
This pose follows the Allegro natural reference without enabling its online
reset IK or Skill controller. The probe initial joints remain unchanged.
Reported pinhole intrinsics include aperture offsets and match USD projection.
The right-side arm base is fixed at [0.30, -0.43, -0.20] m. Its task-independent
initial joint pose is solved offline and stored in the robot profile; reset only
sets those frozen joints. There is no online park, device alignment or release
helper. Height/contact diagnostics are retained separately from scored trials.

Use the selected single/dual probe/Inspire profile, fixed Eye/Top geometry, physics at 480 Hz, the selected
Full-40 or Lite-10 task set, a fresh VM per task, and one scored attempt per model/task.
Every API request explicitly asks for reasoning effort max. Record the provider's
effective returned effort when present; do not infer the provider's effort when absent.
Request parameters, responses, cameras, physical trajectories, device events,
timing receipts, code/config hashes, pre-score and final official score are saved.
Task success requires official post-score >= 1 for an initially unsolved task.
Normal execution and verified input delivery determine trial validity. Stage 1
input-pattern checks (including multi-key contact) are diagnostics only and
do not invalidate a completed task. Keyboard and mouse use are
reported separately; each task need not use both devices. Diagnostic
geometry-aware probes are outside scored attempts and never become policy inputs.

Keyboard and mouse edges use one native guest XTEST connection. The default
timing policy warns on absolute errors over 0.05 s and relative hold errors over
20%; malformed or unverifiable delivery receipts still fail validation. Reports
retain the actual timing policy, delivery verification, threshold compliance and
warning count separately, together with the complete guest timing receipts.

This public release exposes only generic motor control. It contains no peripheral
Skill-track configs or historical attempts. All four single/dual apparatus profiles use the generic motor policy worker.

## Interpretation

Positive evidence for embodiment is that a policy-chosen spatial trajectory
produces physical contact, device input and the intended task outcome. A valid
interface does not guarantee task success. Report task scores separately from
contact/keypress/mouse diagnostics; never treat counts of sampled movement events
as completed operations. A rigid probe tests arm/tool contact manipulation,
not dexterous grasping, walking or whole-body balance.

## Reliability and continuation (v2.1)

No client token limit is imposed. Max reasoning effort remains explicit.
Incomplete provider generations, including `content_filter` responses, retain
their full API artifacts and retry with 15/30/60-second backoff. Partial output
is never executed or counted as a completed model reply. Network failures use
the same unbounded backoff retries and never consume the configured completed-response
budget. Physics and the observation remain unchanged while retrying.
Historical frozen workers that wait in `provider_blocked` can use the external
`auto_retry_provider.py` controller to issue their existing `control.json` retry
command every 60 seconds. Record this user-authorized continuation policy
separately; retain the original frozen code, configuration and error artifacts.

Capture runs in an isolated subprocess with in-memory PNG encoding, checked
image integrity and no Flask debug reloader. Observation recovery never advances
physics or repeats physical input. Guest input uses durable unique delivery
receipts; uncertain delivery is queried rather than re-executed.

Cohort `--resume --output DIR` skips finished tasks, adopts verified surviving
runners and resumes interrupted tasks only when the original VM is still alive,
code and task identities match, and the action journal permits continuation.
Worker checkpoints retain budget, action segment offset, robot and peripheral
state, device-event state, controller targets and model history. Interrupted tasks
retain their Docker VM. A VM replacement, VM reboot or uncertain partial action
prevents automatic resume. Existing v2.0 trials lack these checkpoints and cannot
be retroactively made restartable. Separate video segments retain each process
lifetime. A live cooperative pause preserves the original PhysX solver state;
a cold worker restore cannot reproduce hidden PhysX solver caches exactly, and
is recorded as a continuation epoch.

## Dual-arm motor control (v2.2)

All four frozen single/dual probe/Inspire profiles are accepted by the
evaluation worker. Dual proprioception has `arms.left` and `arms.right`, each
with its own measured wrist/tip pose, active joint order, joint targets/limits
and tip force. No peripheral or software state is added to model observations.

A one-arm segment adds `arm: "left"` or `arm: "right"` to the existing
`robot_step` fields. A simultaneous segment uses:

```json
{"skill":"robot_step","arms":{"left":{"frame":"tip","arm_delta":[0,0,0.01,0,0,0],"hand_targets":[]},"right":{"frame":"tip","arm_delta":[0,0,0.01,0,0,0],"hand_targets":[]}},"seconds":0.3}
```

This is a neutral relative upward motion example for dual probes; hands must
supply their own measured active-joint targets (six per Inspire) instead of empty arrays. An `arms` mapping may specify one or both arms.
Selectors are mandatory for dual robots. Omitted arms retain their last motor
targets, including held contacts. Every arm/segment is validated before any
physics executes. Both controllers update in one shared 480 Hz physics loop.
Simultaneous duration counts once; the 0.24 m response path budget sums both
arm trajectories. Per-arm translation/rotation limits remain unchanged.

Keyboard/mouse sampling, gesture timing and Stage 1 integrity use one shared
device stream. Multi-key contacts and dragging remain visible in diagnostics,
without acting as task-success gates. Actual
per-arm joint/target traces, velocities and tip forces are saved. Checkpoints
retain both articulation states, joint identity and controller/drive targets;
restore rejects missing/mismatched arms. A cold restart still cannot recreate
unexposed PhysX solver caches exactly. Inter-arm physical collisions remain
enabled; a policy must select clearance and avoid mutual contact.

Dual native Inspire hands now use the versioned
[`dual-articulated-hands-v3` prompt](../docs/DUAL_HAND_PROMPT_V3.md).
It describes whole-hand per-link contact forces and keeps the selected index
finger as the tip pose/control reference. Single-arm native-hand and dual-probe
prompts retain their existing behavior. Historical trials retain their frozen prompts.

## Single-arm rigid-probe interface (single-arm-probe-tip-v1)

The finalized [single-arm probe prompt](../docs/SINGLE_ARM_PROBE_TIP_V1.md) is
selected automatically for a single `franka_probe` backend. It is maintained in
`probe_interface.py`, including its English text, Chinese review translation and
three neutral free-space examples. Native hands and dual probes do not use it.

The probe action parser accepts exactly `skill`, `arm_delta` and `seconds` for
`robot_step`. It rejects old `frame` and `hand_targets` fields rather than silently
reinterpreting historical commands. The controller always targets the measured
probe tip, with the existing world-axis rotation-vector and IK/PD semantics.
Motion and sequence limits remain unchanged. Model observations and nested action
feedback omit inherited hand fields and wrist control references. Full internal
robot state remains available in physics logs and checkpoints.

Model-facing text uses seconds and contains no simulation implementation details
or total decision budget. The external default is 100 completed replies.
Configuration, progress, checkpoint and result artifacts record the selected
prompt and action protocol versions. `system_prompt.txt` and `model_interface.json`
save the exact prompt and schema beside the API traces. A historical probe
checkpoint must resume with its original frozen interface, not this new parser.

## Model step budget (v2.5)

For cost reasons the paper results used 100 completed model replies per task,
which is also the default. We welcome evaluations with a larger budget; use
`--max-steps` to set it explicitly (the current implementation accepts 1–500).
The last permitted reply may finish its bounded action sequence; no further model step is
requested. Final official scoring still runs. If the task remains unsolved, it
is a task failure with `task_failure_reason=model_step_limit`, not an infrastructure
error. A task completed by its final permitted reply may still succeed.

Invalid action replies consume a step; transport failures do not. API attempts
and completed model steps remain separate counters. Both direct entrypoints,
batch launch and checkpoint restoration enforce the same hard ceiling.
Historical frozen runs retain their recorded budget and results; use their
original frozen code to resume them rather than relabeling their budgets. The
bundled dual-Inspire configuration snapshot specifies 150 steps; it is retained
unchanged as a historical artifact, not proof of the budget used in any paper run.
Record the actual run manifest and use `--max-steps 100` when reproducing a
100-step evaluation.

## Official task success (v2.4)

Official OSWorld task completion determines success. Touching or holding multiple
physical keys is allowed and does not fail a task. Input-pattern diagnostics are
retained independently, while unverified delivery or incomplete execution remain
infrastructure issues. The current default is 100 completed model replies;
larger configured budgets up to 500 are supported. Historical
reports retain their original fields; corrected summaries must label the new
rule and preserve the original report rather than overwrite evidence.

### Default articulation self collisions

All four benchmark embodiments enable articulation self collisions by default.
This applies to the single right arm and to both arms of every dual-arm profile.
Use the standard robot, embodiment and task configurations; separate self-collision
overlays are unnecessary. Camera calibration, desk layout and robot mounting
positions remain frozen. Record and verify the actual PhysX
`enabledSelfCollisions` attribute in run artifacts. Historical trial snapshots
retain their original settings and must not be rewritten.
