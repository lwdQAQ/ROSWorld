# Tutorial 2: Running Evaluations

Always source the host environment in your shell before running evaluations:

```bash
source scripts/host_env.sh
```

## 1. Run the Lite-10 Benchmark (10 Tasks)

Start with **Lite-10** (10 tasks, one per desktop application) using the single-arm rigid probe on GPU 0. This boots a fresh Ubuntu Docker VM per task, launches Isaac Sim, queries your model configured in `.env`, executes the returned physical robot motions, and scores the final desktop state with OSWorld's official evaluator:

```bash
.venv/bin/python PeripheralSim/run_benchmark.py \
  --embodiment franka_probe \
  --task-set lite10 \
  --max-steps 100 \
  --gpus 0 \
  --output runs/probe_lite10
```

> Want to test just a single domain first? Add `--domains os` (since Lite-10 has 1 task per domain, `--task-set lite10 --domains os` runs a single task).

When finished, inspect aggregate scores in `runs/probe_lite10/summary.json` and per-task reports in `runs/probe_lite10/<model>/<domain>_<uuid>/report.json` (`score_before`, `score_after`, `passed`, `valid_trial`, `model_steps`).

## 2. Run the Full-40 Benchmark (40 Tasks)

### Single-Arm Rigid Probe (`franka_probe`)

```bash
.venv/bin/python PeripheralSim/run_benchmark.py \
  --embodiment franka_probe \
  --task-set full40 \
  --max-steps 100 \
  --gpus 0 \
  --output runs/probe_full40
```

### Dual-Arm Dexterous Hands (`dual_franka_inspire`)

```bash
.venv/bin/python PeripheralSim/run_benchmark.py \
  --embodiment dual_franka_inspire \
  --task-set full40 \
  --max-steps 100 \
  --gpus 0 \
  --output runs/dual_inspire_full40
```

### Switching Embodiments

Pass any of the four robot embodiments to `--embodiment` (and optionally override `--model` or `--api-format chat_completions|responses` on the CLI):

| `--embodiment` | Hardware Assembly | Action Protocol |
| --- | --- | --- |
| `franka_probe` | Single Franka arm + rigid probe | `single-arm-probe-tip-v1` |
| `dual_franka_inspire` | Dual Franka arms + 6-DoF Inspire Hands | `dual-inspire-wrist-v1` |
| `franka_inspire` | Single Franka arm + Inspire Hand | `generic-motor-v2` |
| `dual_franka_probe` | Dual Franka arms + rigid probes | `generic-motor-v2` |

## 3. Parallel Multi-GPU Evaluation

To evaluate tasks in parallel across multiple GPUs on a single machine, pass comma-separated GPU IDs via `--gpus` (and optionally `--workers-per-gpu`, default `1`):

```bash
.venv/bin/python PeripheralSim/run_benchmark.py \
  --embodiment dual_franka_inspire \
  --task-set full40 \
  --max-steps 100 \
  --gpus 0,1,2,3 \
  --workers-per-gpu 1 \
  --output runs/dual_inspire_4gpu
```

Each GPU slot runs an isolated Docker VM + Isaac Sim process per task and pulls the next pending task automatically as each episode finishes.

Useful flags:
- `--detach` — run the benchmark coordinator in the background (logs to `<output>/coordinator.log`)
- `--minimal-io` — skip per-step checkpoint and `trajectory.jsonl` writes to reduce disk I/O
- `--audit-video` — render per-episode audit MP4 videos (off by default for speed)

## 4. Reproducing Exact Paper Settings

The default mouse configuration (`configs/assets/mice/wireless_compact.yaml`) uses a realistic 0.8 N micro-switch operating force. To reproduce the exact published paper configuration (0.27 N mouse switch), point `--config-root` to the frozen paper snapshots:

```bash
# Paper single-arm probe snapshot
.venv/bin/python PeripheralSim/run_benchmark.py \
  --embodiment franka_probe \
  --config-root configs/snapshots/single-probe-tip-v1 \
  --task-set full40 \
  --gpus 0,1,2,3 \
  --output runs/paper_single_probe

# Paper dual-arm Inspire snapshot
.venv/bin/python PeripheralSim/run_benchmark.py \
  --embodiment dual_franka_inspire \
  --config-root configs/snapshots/dual-inspire-wrist-v1 \
  --task-set full40 \
  --gpus 0,1,2,3 \
  --output runs/paper_dual_inspire
```

## 5. Resuming Runs & Direct Single-Task / Replay Execution

### Resume an Interrupted Suite

Re-run with `--resume` and the same `--output` directory to skip finished tasks and continue remaining ones:

```bash
.venv/bin/python PeripheralSim/run_benchmark.py \
  --embodiment franka_probe \
  --task-set full40 \
  --gpus 0,1,2,3 \
  --output runs/probe_full40 \
  --resume
```

### Run a Single Task Directly

Each Lite-10 domain has a readable job config under `configs/jobs/benchmark/<domain>.yaml` (and all 40 tasks are under `configs/jobs/full40/<uuid>.yaml`):

```bash
.venv/bin/python PeripheralSim/run_robot_osworld.py \
  --config configs/jobs/benchmark/os.yaml \
  --embodiment-profile configs/common/franka_probe.yaml \
  --api-format chat_completions \
  --reasoning-effort max \
  --control-mode motor \
  --max-steps 100 \
  --gpu 0 \
  --output runs/direct_os_task
```

### Replay Saved Physical Actions

Replay persisted physical actions from an earlier episode (or continue beyond step 100 up to `--max-steps 500`):

```bash
ROSWORLD_MINIMAL_IO=1 .venv/bin/python PeripheralSim/run_robot_osworld.py \
  --config configs/jobs/benchmark/os.yaml \
  --embodiment-profile configs/common/franka_probe.yaml \
  --gpu 0 \
  --replay-from runs/direct_os_task \
  --replay-only \
  --output runs/direct_os_task_replay
```

## 6. Inspecting Outputs & Trajectory Viewer

Every run directory contains:

- `summary.json` & `state.json` — live progress and aggregate success rates
- `index.html` — auto-refreshing HTML table of tasks and scores
- `<model>/<domain>_<uuid>/report.json` — `score_before`, `score_after`, `passed`, `valid_trial`, timing receipts, and termination reason
- `<model>/<domain>_<uuid>/simulation/` — Eye/Top JPEG frames, model responses, `device_events.jsonl`, `policy_actions.jsonl`, and `system_prompt.txt`

Launch the built-in web viewer to inspect trajectories step by step:

```bash
ROSWORLD_RUNS_ROOT=./runs .venv/bin/python tools/trajectory_viewer_server.py --port 8080
```

Next: **[Tutorial 3: Model API, Control Protocol & Reference](03_model_api_and_protocol.md)**.
