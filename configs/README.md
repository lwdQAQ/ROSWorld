# Benchmark Configurations

Four task-independent embodiment profiles are in `common/` (`franka_probe`, `franka_inspire`, `dual_franka_probe`, `dual_franka_inspire`). Their robot, scene, and peripheral geometry match `geometry.lock.json`, and `skills` is empty for all profiles.

`benchmarks/rosworld.yaml` defines the Full-40 suite (`tasks/full40.json`, 40 tasks across 10 applications), and `benchmarks/lite10.yaml` defines the 10-task Lite subset (`tasks/lite10.json`). Per-task jobs live in `jobs/full40/` and domain templates in `jobs/benchmark/`. Frozen paper-reproduction snapshots are under `snapshots/`.

All evaluated policies use `planners/motor_policy.yaml`, generic motor sequences, and `max` reasoning effort. No GUI target executor, automatic contact-point planner, or peripheral expert skill is configured.

VM image and Isaac Sim executable paths are local installation inputs and are not bundled here. See [Tutorial 1: Installation & Environment Setup](../docs/tutorials/01_installation.md).
