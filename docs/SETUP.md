# 环境配置与运行说明

## 1. 环境分工

当前代码使用 NVIDIA Isaac Sim **4.1** 的 API。已用 Ubuntu 20.04.6、RTX 4090（24 GB 显存）、NVIDIA 驱动 535.183.01 验证场景；主机 Python 为 3.11.9，Isaac 自带 Python 为 3.10.14。这是已验证环境记录，不表示其他驱动或 GPU 均已验证。

完整 Eye 为 7680×5120，Top 为 2560×1920；显存占用随渲染器变化。正式评测保持完整图像和默认渲染抗锯齿设置。并行模型分别分配 GPU；单模型可使用一个 GPU。VM、模型 API、Docker 与 Isaac 安装目录都不随仓库发布。

Isaac Sim 应单独安装。参考 [NVIDIA 的 Isaac Sim 4.1 Python 安装说明](https://docs.isaacsim.omniverse.nvidia.com/4.1.0/installation/install_python.html)。将其启动脚本路径配置为：

```bash
export ISAAC_SIM_PYTHON=/absolute/path/to/isaac-sim-4.1/python.sh
```

不要在 Isaac 环境安装 `usd-core`：渲染和 PhysX 使用 Isaac 自带的 USD 插件。

## 2. 主机依赖

需要 Python 3.11 与 venv、Docker Engine、可访问的 `/dev/kvm`、FFmpeg，以及网络访问模型 API 和 OSWorld 任务资源。主机还需具备 OSWorld 评分器使用的文档、图像与音频依赖。Ubuntu 可准备这些系统包：

```bash
sudo apt-get update
sudo apt-get install python3-venv python3-dev build-essential \
  ffmpeg libsndfile1 libchromaprint-tools curl unzip
```

Python 3.11 的安装方式由本机环境决定。确认 `python3.11` 已可用后，从仓库根目录执行：

```bash
source scripts/host_env.sh
bash scripts/setup_host.sh
"$ISAAC_SIM_PYTHON" -m pip install -r requirements/isaac.txt
```

脚本会创建根目录 `.venv`，安装 CPU 版 PyTorch/Torchvision、fastdtw 和必要的 OSWorld 依赖，再安装 Playwright Chromium。保留 CPU 版 PyTorch 是因为官方评分模块会导入 EasyOCR 等依赖；主机本身不承担 Isaac 物理仿真。`requirements/host.txt` 固定当前主机的直接依赖版本，未把整个开发环境的无关包复制进来。

`host_env.sh` 将 pip、uv 和 Playwright 缓存放在项目的 `.cache/` 下，运行评测前也需在当前 shell 中加载，以使用同一份浏览器安装。可通过 `PYTHON_BIN=/absolute/path/to/python3.11 bash scripts/setup_host.sh` 指定主机 Python。

Docker 需要能由当前用户操作。KVM 需已启用虚拟化；容器启动器使用 `/dev/kvm`。先检查：

```bash
docker info
test -r /dev/kvm && test -w /dev/kvm
ffmpeg -version
```

Ubuntu 20.04 的主机使用已固定的 Playwright 1.48.0；不要无意升级到不支持该系统的版本。

## 3. OSWorld Ubuntu VM

准备官方 Ubuntu qcow2，放到 `OSWorld/docker_vm_data/Ubuntu.qcow2`。此文件通常为几十 GB，已在 `.gitignore` 中排除。当前已验证的官方归档下载与校验方式为：

```bash
mkdir -p OSWorld/docker_vm_data
curl -fL --retry 5 -C - \
  https://huggingface.co/datasets/xlangai/ubuntu_osworld/resolve/main/Ubuntu.qcow2.zip \
  -o OSWorld/docker_vm_data/Ubuntu.qcow2.zip
printf '%s  %s\n' \
  b795b6cd4c69b252c1b4f10150a347795555032501b60fd031751ed09b896712 \
  OSWorld/docker_vm_data/Ubuntu.qcow2.zip | sha256sum -c -
unzip OSWorld/docker_vm_data/Ubuntu.qcow2.zip -d OSWorld/docker_vm_data
```

该归档应为 12,273,896,463 字节。下载源的 `main` 可能变化；校验失败时应找到匹配上述摘要的归档版本，不要绕过校验。Docker provider 使用 `happysixd/osworld-docker`；当前上游 provider 通过 Docker 获取该镜像。官方任务初始化可能另外下载任务素材，需保留网络访问和足够磁盘空间。

仓库中保留的是 `OSWorld/UPSTREAM.json` 指定版本的必要运行子集与本地输入/截图/恢复补丁。十个原始 task JSON 与 evaluator 模块保持复制时的内容，不包含上游整个仓库及其他 provider。

## 4. 凭据与模型

```bash
cp .env.example .env
```

填写 `OPENAI_API_KEY`、`OPENAI_BASE_URL`、`OSWORLD_MODEL`、`ISAAC_SIM_PYTHON`。`.env` 不应提交。模型服务需要支持多模态图像输入、Responses 或 Chat Completions 适配格式，以及 `max` 推理档位；本版默认 Responses，不指定生成 token 上限。不要将不支持 `max` 的模型冒充同一测评档位。

多模型时，在 `configs/benchmarks/rosworld.yaml` 的 `models` 列表添加模型 ID、标签和独立 GPU，全部设 `reasoning_effort: max`。修改模型列表不会改变固定任务、相机和装置几何。实际请求会保存在运行目录，provider 回显档位单独记录。

## 5. 配置与任务列表

资产统一位于 `assets/`：机械臂和末端在 `assets/robots/`，键盘在 `assets/keyboard/`，鼠标在 `assets/mouse/`。配置均使用项目相对路径。四种装置的布局记录在 `configs/geometry.lock.json`。四种装置的所有机械臂默认开启自碰撞，直接使用标准配置，无需额外覆盖配置。

以下命令仅列出评测批次，不启动 VM、不请求模型 API：

```bash
.venv/bin/python PeripheralSim/run_benchmark.py --embodiment franka_inspire --dry-run
```

本发布目录保留安装与正式运行脚本，以及步数上限和成功判定的回归测试；不包含临时预览、测评结果或资产生成脚本。

## 6. 正式评测

```bash
.venv/bin/python PeripheralSim/run_benchmark.py --embodiment franka_probe \
  --output runs/probe_model
.venv/bin/python PeripheralSim/run_benchmark.py --embodiment franka_inspire \
  --output runs/inspire_model
```

每个输出目录对应一个装置/模型批次，冻结配置与代码。每任务默认 100 个完成的模型回复；出于成本考虑论文结果采用 100 轮，也欢迎使用更大的预算（`--max-steps`，当前支持 1–500）。通信失败重试不计入模型步数。完整机器人相机、API 请求/响应、轨迹、设备事件、输入时序与官方评分都会保存。任务成功要求官方后评分达到 1 且初始评分低于 1；正常执行和已验证的输入投递决定试验有效性。多键接触、拖动等 Stage 1 输入模式仅作诊断，不否决任务成功。所有输入仍须由机器人物理接触产生。

默认输入时序误差阈值为绝对 50 ms、相对 20%，超限记录警告；投递收据无效仍属于基础设施问题。报告分别记录投递验证结果、是否满足时序阈值和警告次数，并保存实际使用的阈值与处理策略。

四种配置均支持正式测评。双臂可分别指定 `arm: left/right`，也可用 `arms` 同步指定两侧目标；单次同步动作只推进一次仿真时间，路径长度预算累计两侧运动。键鼠输入规则统一检查，恢复检查点保存两侧状态。

单独运行一个任务可使用：

```bash
.venv/bin/python PeripheralSim/run_robot_osworld.py \
  --config configs/jobs/benchmark/chrome.yaml \
  --embodiment-profile configs/common/franka_inspire.yaml \
  --model YOUR_MODEL_ID --reasoning-effort max --api-format responses \
  --control-mode motor --max-steps 100 --audit-video \
  --gpu 0 --output runs/inspire_chrome
```

双臂使用同一入口，例如：

```bash
.venv/bin/python PeripheralSim/run_benchmark.py --embodiment dual_franka_probe --output runs/dual_probe_model
.venv/bin/python PeripheralSim/run_benchmark.py --embodiment dual_franka_inspire --output runs/dual_inspire_model
```

正式控制协议见 `PeripheralSim/BENCHMARK_EMBODIED.md`。双臂保持真实相互碰撞；支持控制接口不表示任意动作或任务已通过。

## 7. 中断与恢复

```bash
.venv/bin/python PeripheralSim/run_benchmark.py --resume --output runs/probe_model
```

只在原 VM 仍存活、代码/任务身份与日志一致时恢复。重启/替换 VM、无法确认的部分输入或缺失检查点会拒绝自动续跑。冷恢复无法重现未暴露的 PhysX 求解缓存，会记录为新的 continuation epoch；同一求解器状态的协作暂停则保留原状态。provider 不完整输出（含 `content_filter`）和网络失败均自动退避重试，间隔为 15/30/60 秒；完整保留错误与 API 记录，不执行部分输出、不消耗完成回复步数。历史 1000 步试验保留原始预算和结果，必须使用其原冻结代码恢复，当前入口会拒绝超过 500 步的预算。

历史冻结入口如仍在等待 `provider_blocked`，可使用以下外部控制器，通过已有 `control.json` 每 60 秒发出重试指令，保留原冻结源码和运行状态。控制器将策略和每次指令记录到批次的 `provider_retry_control/` 目录，并尊重暂停指令。

```bash
.venv/bin/python PeripheralSim/auto_retry_provider.py --cohort runs/YOUR_COHORT
```

所有新结果只写入忽略的运行目录；不要把结果、VM、API 记录或凭据放进待发布源码。
