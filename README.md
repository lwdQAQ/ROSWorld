<div align="center">

# ROSWORLD: When Digital Task Competence Meets Physical Execution

[简体中文 README](README_zh.html)

<p>
  <a href="https://miles629.github.io/">Caoyuan Ma</a><sup>1,2,*</sup> &middot;
  Wendi Liu<sup>1,*</sup> &middot;
  Zhimin Zhang<sup>3</sup> &middot;
  Muyao Niu<sup>1</sup> &middot;
  Yujie Lu<sup>1</sup> &middot;
  Zengxi Zhang<sup>1</sup> &middot;
  Ji Zhao<sup>4,2</sup> &middot;
  Shuai Dong<sup>5,4,2</sup> &middot;
  Wenpu Liu<sup>3,2</sup> &middot;
  Ziyue Wang<sup>3,2</sup> &middot;
  Wenzheng Chang<sup>2</sup> &middot;
  Taiqiang Wu<sup>6,2</sup> &middot;
  Weichu Xie<sup>3,2</sup> &middot;
  Yuqi Xu<sup>2</sup> &middot;
  Haiyuan Wan<sup>7,2</sup> &middot;
  Xuehui Wang<sup>2</sup> &middot;
  Jiaqi Wang<sup>2</sup> &middot;
  Wenqi Shao<sup>2,&ddagger;</sup> &middot;
  Yinqiang Zheng<sup>1,&dagger;</sup>
</p>

<p>
  <sup>1</sup> UTokyo &nbsp;&nbsp;
  <sup>2</sup> JD.COM &nbsp;&nbsp;
  <sup>3</sup> PKU &nbsp;&nbsp;
  <sup>4</sup> SII &nbsp;&nbsp;
  <sup>5</sup> FDU &nbsp;&nbsp;
  <sup>6</sup> HKU &nbsp;&nbsp;
  <sup>7</sup> THU
</p>

<p><sub>* Equal contribution &nbsp;&middot;&nbsp; &ddagger; Project leader &nbsp;&middot;&nbsp; &dagger; Corresponding author</sub></p>

<p>
  <a href="https://arxiv.org/abs/2611.27467">
    <img src="https://img.shields.io/badge/arXiv-2611.27467-b31b1b.svg?style=for-the-badge&logo=arxiv&logoColor=white" alt="arXiv">
  </a>
  &nbsp;
  <a href="https://arxiv.org/pdf/2611.27467v1">
    <img src="https://img.shields.io/badge/Paper-PDF-red.svg?style=for-the-badge&logo=adobeacrobatreader&logoColor=white" alt="Paper PDF">
  </a>
  &nbsp;
  <a href="https://miles629.github.io/ROSWORLD">
    <img src="https://img.shields.io/badge/Project-Website-255e45.svg?style=for-the-badge&logo=googlechrome&logoColor=white" alt="Project Page">
  </a>
</p>

<br>

<img src="docs/figures/overview.png" alt="Overview of ROSWORLD" width="96%">
<p><em><strong>Overview of ROSWORLD.</strong> A physically simulated robot workstation (Isaac Sim / PhysX at 480 Hz) is coupled to a live OSWorld Ubuntu desktop. The evaluated model observes workstation camera views and controls the robot to physically operate a keyboard and mouse; contact-generated input events drive the live VM and are scored by official OSWorld evaluators.</em></p>

</div>

## Abstract

Computer-use agents now solve most desktop tasks through direct software input, but a robot using the same computer must turn GUI knowledge into physical contact with a keyboard and mouse. We introduce **ROSWORLD**, a benchmark that couples a physically simulated robot workstation to a live OSWorld desktop, so that a robot and a desktop agent pursue the same goals under the same official evaluators. The evaluated model receives observations only from the workstation camera views and operates the peripherals through either a single-arm rigid probe or dual-arm dexterous hands. Across five frontier models and 40 tasks in ten applications, models that complete 31–39 tasks on the desktop complete at most 23 with the probe and 28 with the hands. Paired trajectory analysis shows that models adapt their interaction strategies toward keyboard input, yet physical execution frequently fails through missed presses, incorrect targets, and unintended contacts. ROSWORLD makes the gap between knowing what to do on a computer and physically doing it measurable.

### Key Highlights

- **Shared Digital Goals, Physical Execution**: 40 official OSWorld tasks across 10 desktop applications (`tasks/full40.json`, plus a 10-task `tasks/lite10.json` subset), evaluated with unmodified official OSWorld evaluators.
- **Strict Embodied Information Boundary**: Full workstation **Eye** (`3840 × 2560`) and **Top** (`2560 × 1920`) camera renders, fixed calibration, and robot proprioception/contact forces only—no key coordinates, mouse poses, cursor queries, DOM trees, or GUI skills.
- **Four Robot Embodiments**: Supports single-arm rigid probe (`franka_probe`) and dual-arm 6-DoF Inspire Hands (`dual_franka_inspire`) from the paper, plus `franka_inspire` and `dual_franka_probe`.
- **Standalone & Multi-GPU Runner**: Single-command evaluation for single-task runs, Lite-10 / Full-40 suites, lightweight multi-GPU parallelism (`--gpus`), resumable checkpoints, and frozen paper-reproduction snapshots (`configs/snapshots/`).
- **AnyDive Interactive Mode**: A separate browser frontend with text, voice and live interruption, including a RoboDojo dual ARX-X5 option. This mode is for interactive experience, not the paper benchmark.

---

## Tutorials

Detailed guides are split into modular documents under `docs/tutorials/`:

| Tutorial | Contents |
| --- | --- |
| **[1. Installation & Environment Setup](docs/tutorials/01_installation.md)** | Clone repo, install host Python 3.11 & Isaac Sim dependencies, prepare Docker/KVM & OSWorld `Ubuntu.qcow2`, and configure `.env`. |
| **[2. Running Evaluations](docs/tutorials/02_running_evaluations.md)** | Run Lite-10 / Full-40 across all 4 embodiments, use multi-GPU parallel scheduling (`--gpus`), reproduce paper snapshots, resume/replay, and view trajectories. |
| **[3. Model API, Control Protocol & Reference](docs/tutorials/03_model_api_and_protocol.md)** | Observation/action JSON schemas, single-arm probe vs. dual-arm Inspire protocols, OpenAI-compatible `chat_completions` / `responses` settings, and `ROSWORLD_*` env vars. |

### Quick Start

```bash
# 1. Install host environment (see Tutorial 1 for Isaac Sim & OSWorld Ubuntu.qcow2 setup)
source scripts/host_env.sh
bash scripts/setup_host.sh
cp .env.example .env  # fill in OPENAI_API_KEY, OPENAI_BASE_URL, OSWORLD_MODEL, ISAAC_SIM_PYTHON

# 2. Run the Lite-10 benchmark (10 tasks: 1 per application, single-arm rigid probe on GPU 0)
.venv/bin/python PeripheralSim/run_benchmark.py \
  --embodiment franka_probe --task-set lite10 --gpus 0 --output runs/probe_lite10

# 3. Run the Full-40 benchmark (e.g. dual-arm Inspire hands across 4 GPUs)
.venv/bin/python PeripheralSim/run_benchmark.py \
  --embodiment dual_franka_inspire --task-set full40 \
  --gpus 0,1,2,3 --output runs/dual_inspire_full40
```

### Modes, budgets and device configuration

The paper results used **100 completed model replies per task** for cost reasons; this is the default for new benchmark runs. We welcome evaluations with larger budgets: pass, for example, `--max-steps 300` (the current runner accepts 1–500). Report the actual budget and configuration. Historical artifacts are not rewritten: the bundled dual-Inspire snapshot contains a 150-step setting, so pass `--max-steps 100` when using it for a 100-step evaluation.

Select an entry point explicitly:

```bash
# Paper-style OSWorld evaluation; remaining arguments go to run_benchmark.py
bash scripts/run_mode.sh benchmark --task-set lite10 --embodiment franka_probe --output runs/example

# Interactive browser frontend; remaining arguments go to the AnyDive launcher
bash scripts/run_mode.sh anydive --config rosworld.yaml --port 8772
```

AnyDive requires its own Isaac Sim Python environment, a local OSWorld Ubuntu image, QEMU and desktop packages. From `integrations/anydive/rosworld/`, install `requirements.txt` into an Isaac Sim 5.1/Python 3.11 environment, then run `bash resources.sh vm` and `bash resources.sh desktop` (or set `ROSWORLD_IMAGE` and `ROSWORLD_PACKAGES` to existing resources). Set `ROSWORLD_PYTHON` to that interpreter, `OMNI_KIT_ACCEPT_EULA=YES`, and provide `OPENAI_API_KEY` or `ANYDIVE_KEY_FILE`; set an appropriate `OPENAI_BASE_URL` and model IDs in `rosworld.yaml`. Open `http://localhost:8772` (forward the port for a remote server). For a local model select `provider: local` and configure `ROSWORLD_MODEL_BASE_URL` and `ROSWORLD_MODEL_ID`.

Choose `execution.embodiment` in `integrations/anydive/rosworld/rosworld.yaml`: `franka_probe`, `dual_franka_inspire`, or `dual_x5`. For dual ARX-X5, install `requirements-x5.txt` and run `bash resources.sh x5` from that directory, or supply an already prepared `ROBODOJO_ROOT`. Alternatively start with `--config dual.yaml`. X5 is currently implemented in the interactive mode only; the paper benchmark runner does not claim an X5 protocol or score.

AnyDive uses a four-view stream, continuous simulation and interruptible actions, so its behavior and results are **not equivalent** to the paper benchmark. For longer sessions increase `interaction.max_steps`, `interaction.max_requests`, and, for the OpenAI-compatible provider, `openai.image_turns` in its YAML, subject to model context limits and cost. The local provider currently sends the current frame rather than this multi-turn image history. Defaults are 300 steps, 360 requests and 12 image turns.

For benchmark device parameters edit `configs/assets/keyboards/ansi104_compact.yaml` and `configs/assets/mice/wireless_compact.yaml`; for the interactive mode edit `integrations/anydive/rosworld/eye_profile.yaml`. These YAML files configure press/release travel, debounce and mouse DPI; `buttons.operating_force_N` optionally sets each keyboard key or mouse button's estimated quasi-static trigger force at the configured press travel. Omitting it preserves the original USD drive. These are simulated parameters, not measured hardware calibration; changing them invalidates direct comparison with a frozen paper setting. The paper snapshot uses the legacy 0.27 N mouse rather than the current benchmark default of 0.8 N.

Additional technical references:
- [Embodied Evaluation Protocol](PeripheralSim/BENCHMARK_EMBODIED.md)
- [Single-Arm Probe Interface (`single-arm-probe-tip-v1`)](docs/SINGLE_ARM_PROBE_TIP_V1.md)
- [Dual-Arm Dexterous Hand Prompt (`dual-inspire-wrist-v1`)](docs/DUAL_HAND_PROMPT_V3.md)
- [Third-Party Assets & Notices](docs/THIRD_PARTY.md)

---

## Citation

If you find ROSWORLD useful in your research, please cite our paper:

```bibtex
@misc{ma2026rosworld,
  title = {{ROSWORLD}: When Digital Task Competence Meets Physical Execution},
  author = {Caoyuan Ma and Wendi Liu and Zhimin Zhang and Muyao Niu and Yujie Lu and Zengxi Zhang and Ji Zhao and Shuai Dong and Wenpu Liu and Ziyue Wang and Wenzheng Chang and Taiqiang Wu and Weichu Xie and Yuqi Xu and Haiyuan Wan and Xuehui Wang and Jiaqi Wang and Wenqi Shao and Yinqiang Zheng},
  year = {2026},
  eprint = {2611.27467},
  archivePrefix = {arXiv},
  primaryClass = {cs.RO},
  url = {https://arxiv.org/abs/2611.27467}
}
```
