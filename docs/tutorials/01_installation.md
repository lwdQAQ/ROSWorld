# Tutorial 1: Installation & Environment Setup

Follow these steps from a fresh Linux machine to get ROSWorld ready to run real evaluations.

## Requirements

- **OS**: Linux (Ubuntu 20.04 / 22.04) with KVM enabled (`/dev/kvm` readable & writable)
- **GPU**: NVIDIA RTX GPU (24 GB+ VRAM per concurrent worker) + NVIDIA driver
- **Simulation**: NVIDIA Isaac Sim (4.1+ standalone Python environment)
- **Containers**: Docker Engine
- **Host Python**: Python 3.11 (`python3.11` + `venv`)

## 1. Clone the Repository & Install System Packages

```bash
git clone https://github.com/lwdQAQ/ROSWorld.git
cd ROSWorld

sudo apt-get update
sudo apt-get install -y python3-venv python3-dev build-essential \
  ffmpeg libsndfile1 libchromaprint-tools curl unzip
```

Confirm GPU, Docker, and KVM are working:

```bash
nvidia-smi
docker info >/dev/null && echo "Docker OK"
test -r /dev/kvm && test -w /dev/kvm && echo "KVM OK"
```

## 2. Install Host Python Dependencies

This creates `.venv/` for OSWorld task orchestration and official evaluators (keeping caches under `.cache/`):

```bash
source scripts/host_env.sh
bash scripts/setup_host.sh
```

> If `python3.11` is installed under a custom path, run `PYTHON_BIN=/path/to/python3.11 bash scripts/setup_host.sh`.

## 3. Install Isaac Sim Dependencies

Install NVIDIA Isaac Sim separately (see the [NVIDIA Isaac Sim documentation](https://docs.isaacsim.omniverse.nvidia.com/)) and install ROSWorld's lightweight Isaac-side requirements into its Python environment:

```bash
export ISAAC_SIM_PYTHON=/absolute/path/to/isaac-sim/python.sh
"$ISAAC_SIM_PYTHON" -m pip install -r requirements/isaac.txt
```

> Do **not** install `usd-core` into Isaac Sim's Python environment—rendering and PhysX use Isaac Sim's built-in USD libraries.

## 4. Prepare the OSWorld Ubuntu VM & Docker Image

Pull the OSWorld Docker container image and download the official Ubuntu VM disk (~12 GB compressed, ~23 GB unzipped):

```bash
docker pull happysixd/osworld-docker:latest

mkdir -p OSWorld/docker_vm_data
curl -fL --retry 5 -C - \
  https://huggingface.co/datasets/xlangai/ubuntu_osworld/resolve/main/Ubuntu.qcow2.zip \
  -o OSWorld/docker_vm_data/Ubuntu.qcow2.zip
printf '%s  %s\n' \
  b795b6cd4c69b252c1b4f10150a347795555032501b60fd031751ed09b896712 \
  OSWorld/docker_vm_data/Ubuntu.qcow2.zip | sha256sum -c -
unzip OSWorld/docker_vm_data/Ubuntu.qcow2.zip -d OSWorld/docker_vm_data
```

> **Tip**: If you keep `Ubuntu.qcow2` on another fast disk or RAM disk (e.g. `/dev/shm`), skip placing it under `OSWorld/docker_vm_data/` and set `ROSWORLD_VM_BASE_IMAGE=/path/to/Ubuntu.qcow2` in `.env`.

## 5. Configure `.env`

```bash
cp .env.example .env
```

Edit `.env` with your OpenAI-compatible API endpoint, model name, and Isaac Sim path:

```env
OPENAI_API_KEY=sk-...
OPENAI_BASE_URL=https://api.openai.com/v1
OSWORLD_MODEL=YOUR_MODEL_ID
OSWORLD_API_FORMAT=chat_completions
ROSWORLD_REASONING_EFFORT=max
ISAAC_SIM_PYTHON=/absolute/path/to/isaac-sim/python.sh
```

You are ready to launch your first real task in **[Tutorial 2: Running Evaluations](02_running_evaluations.md)**.
