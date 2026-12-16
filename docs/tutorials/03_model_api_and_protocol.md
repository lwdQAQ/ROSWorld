# Tutorial 3: Model API, Control Protocol & Reference

This document summarizes the embodied observation/action interface, OpenAI-compatible API configuration, and environment variables.

## 1. Observation & Action Protocol

ROSWorld enforces a strict embodied information boundary (see [PeripheralSim/BENCHMARK_EMBODIED.md](../../PeripheralSim/BENCHMARK_EMBODIED.md) for the full specification):

| Component | Specification |
| --- | --- |
| **Physics** | Isaac Sim / PhysX at 480 Hz; camera capture & API waits pause physics |
| **Visual inputs** | Full workstation **Eye** camera (`3840 × 2560`) and overhead **Top** camera (`2560 × 1920`) |
| **Calibration** | Fixed pinhole intrinsics and world-to-camera extrinsics for Eye and Top |
| **Proprioception** | Robot joint angles, tool/wrist/finger poses, active hand limits, and per-link contact forces (no ground-truth key coordinates, mouse pose, cursor position, DOM, or raw guest screenshots) |
| **History** | Last 3 turns retain full Eye images and replies; older turns are compacted to lightweight text summaries (`dialogue-three-eye-text-history-v4`) |
| **Actions per reply** | 1–8 explicit actions (`robot_step`, `wait`, `done`), validated before execution; `done` must be last |
| **Motion limits** | Per action & arm: translation ≤ `0.08 m`, rotation ≤ `0.35 rad`, duration `0.05–1.0 s`; per reply: total duration ≤ `2.0 s`, total summed translation ≤ `0.24 m` |
| **Budget** | Default `100` completed model replies (configurable up to `500`); transport retries do not consume budget; illegal calls consume 1 step and execute nothing |

<p align="center">
  <img src="../figures/eye_observation.jpg" alt="Eye camera observation" width="48%" />
  <img src="../figures/top_observation.jpg" alt="Top camera observation" width="48%" />
</p>
<p align="center"><em>Example Eye (left) and Top (right) camera observations provided to the evaluated policy.</em></p>

### Single-Arm Rigid Probe (`single-arm-probe-tip-v1`)

Selected automatically for `--embodiment franka_probe` (see [docs/SINGLE_ARM_PROBE_TIP_V1.md](../SINGLE_ARM_PROBE_TIP_V1.md)):

```json
{
  "reason": "Move down slightly, lift back up, and pause.",
  "actions": [
    {"skill": "robot_step", "arm_delta": [0.0, 0.0, -0.02, 0.0, 0.0, 0.0], "seconds": 0.3},
    {"skill": "robot_step", "arm_delta": [0.0, 0.0, 0.02, 0.0, 0.0, 0.0], "seconds": 0.3},
    {"skill": "wait", "seconds": 0.2}
  ]
}
```

### Dual-Arm Dexterous Hands (`dual-inspire-wrist-v1`)

Selected automatically for `--embodiment dual_franka_inspire` (see [docs/DUAL_HAND_PROMPT_V3.md](../DUAL_HAND_PROMPT_V3.md) and `PeripheralSim/prompts/dual_inspire.en.txt`). Commands may target one arm (`"arm": "left"` / `"right"`) or both arms simultaneously (`"arms"`), supplying the 6 active Inspire joint targets per commanded hand:

```json
{
  "reason": "Move both wrists upward simultaneously while holding current finger targets.",
  "actions": [
    {
      "skill": "robot_step",
      "arms": {
        "left":  {"arm_delta": [0.0, 0.0, 0.01, 0.0, 0.0, 0.0], "hand_targets": [0.0, 0.0, 0.0, 0.0, 0.0, 0.0]},
        "right": {"arm_delta": [0.0, 0.0, 0.01, 0.0, 0.0, 0.0], "hand_targets": [0.0, 0.0, 0.0, 0.0, 0.0, 0.0]}
      },
      "seconds": 0.3
    }
  ]
}
```

## 2. OpenAI-Compatible API Configuration

Both `chat_completions` (`/v1/chat/completions`, default) and `responses` (`/v1/responses`) endpoints are supported via `--api-format` or `OSWORLD_API_FORMAT`. Every benchmark run explicitly requests maximum reasoning effort (`reasoning_effort: "max"` or `reasoning: {"effort": "max"}`).

### Environment Variables Reference

| Variable | Default | Purpose |
| --- | --- | --- |
| `OPENAI_API_KEY` | *(required)* | Bearer API key for the OpenAI-compatible endpoint |
| `OPENAI_BASE_URL` | `https://api.openai.com` | Base URL (`.../v1` or root URL) |
| `OSWORLD_MODEL` | *(required if `--model` omitted)* | Default model ID |
| `OSWORLD_API_FORMAT` | `chat_completions` | `chat_completions` or `responses` |
| `ROSWORLD_REASONING_EFFORT` | `max` | Benchmark reasoning effort policy (must be `max`) |
| `ROSWORLD_PROVIDER_REASONING_EFFORT` | *(unset)* | Optional provider-specific effort alias (e.g. `xhigh` for servers that name max effort `xhigh`) |
| `ROSWORLD_TEMPERATURE` | *(unset)* | Optional sampling temperature override (unset uses provider default) |
| `ROSWORLD_TOP_P` | *(unset)* | Optional nucleus sampling override |
| `ROSWORLD_REPETITION_PENALTY` | *(unset)* | Optional repetition penalty for vLLM/open-weight servers |
| `ROSWORLD_SPLIT_THINK_TAGS` | `auto` | `auto` splits `<think>...</think>` into `reasoning_content` when present; `1` forces splitting; `0` disables |
| `ROSWORLD_STRICT_PARSE` | `1` | `1` enforces the paper's strict JSON-only reply parser; `0` extracts the first JSON plan block with `parse_note` |
| `ROSWORLD_RETRY_ON_LENGTH` | `1` | Treat `finish_reason="length"` or runaway (>200k char) replies as retryable length-exhaustion errors |
| `ROSWORLD_CONTEXT_WINDOW_TURNS` | `0` | Optional sliding dialogue window cap for long-horizon (>100 step) runs (`0` = unbounded) |
| `ROSWORLD_API_IMAGE_FORMAT` | `jpeg` | `jpeg` compacts base64 camera images before upload; `png` sends raw PNGs |
| `ROSWORLD_MAX_IMAGE_BASE64_BYTES` | *(unset)* | Optional per-image base64 byte cap (e.g. `5242880` for 5 MB provider limits) |
| `ROSWORLD_STRIP_ASSISTANT_THINKING` | `0` | Set `1` to resend assistant text only in sliding windows (useful for providers with signed thinking blocks) |
| `ROSWORLD_VM_BASE_IMAGE` | `OSWorld/docker_vm_data/Ubuntu.qcow2` | Path to read-only OSWorld Ubuntu QCOW2 image |
| `ROSWORLD_MINIMAL_IO` | `0` | Set `1` to disable per-step checkpoints and `trajectory.jsonl` |
| `ROSWORLD_VM_HTTP_TIMEOUT_S` | `60` | HTTP timeout for guest VM bridge calls |
| `ROSWORLD_GOLDEN_VERIFY` | `1` | Verify initial VM screenshot against `configs/golden_vm_initial/` when present (`0` disables) |
