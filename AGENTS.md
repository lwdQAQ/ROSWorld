# ROSWorld evaluation intent

The user explicitly wants a benchmark of embodied operation, not a GUI agent
with robotic skills carrying out its decisions. The primary evaluation policy
must choose physical contact locations and robot motion, including release.

- Expose generic robot-only control primitives and bounded model-specified motion
  sequences. Do not expose press_key(key), screen-pixel mouse movement, GUI target
  region execution, or a controller that chooses device contact locations.
- Use full robot camera renders and own-body sensors. Fixed camera calibration
  is allowed; ground-truth key/mouse positions and software GUI/cursor state are not.
- Request max reasoning effort for every evaluated model and verify actual API
  requests. Record provider-returned effort separately when available.
- Provide neutral relative motion examples, including short down/up strokes.
  Do not embed task solutions or live target coordinates in the examples.
- Self-review and verify the information boundary, generic physical control,
  input timing, and model interface before spending API on full evaluation.
- Keep old attempts, Skill baselines and apparatus diagnostics separate from
  scored embodied trials. Freeze code/config and retain full trajectory/API artifacts.

See PeripheralSim/BENCHMARK_EMBODIED.md for the current implemented protocol.

## Final single-arm probe interface

- `franka_probe` with one arm uses `single-arm-probe-tip-v1` from
  `PeripheralSim/probe_interface.py`; the matching English and Chinese texts and
  neutral examples are the source of truth.
- Its model actions have only `skill`, `arm_delta`, and `seconds` for movement.
  The probe tip is fixed as the control reference. Do not restore `frame`,
  `hand_targets`, empty hand sensor fields, simulation implementation details,
  or the total decision budget in this model interface.
- Select by the resolved embodiment, not by a model-chosen mode or manually
  copied prompt. Native hands and dual probes retain their separate protocols.
- Run `python scripts/check_probe_interface.py` after interface changes.
  Keep old frozen trials and checkpoints on their original code.
