# Third-party software and assets

This prepared repository does not assign a blanket licence to original ROSWorld code. The maintainer should select its code licence before public distribution. Third-party components keep their own terms; the presence of an asset does not relicense it.

| Component | Source / pinned version | Included notice |
| --- | --- | --- |
| OSWorld runtime subset, official task setup and evaluators | [xlang-ai/OSWorld](https://github.com/xlang-ai/OSWorld), commit `b138d348256078fa634fc3b73567a7337c793e6b` | [Apache 2.0](../OSWorld/LICENSE) |
| AnyDive interactive integration and controller | AnyDive ROSWorld contribution, commit `06a2ade04913aeba57fd6d351e636b4a3871f1ed`; adapted for this repository | [Apache 2.0](../integrations/anydive/LICENSE-Apache-2.0.txt) |
| RoboDojo / cuRobo and ARX-X5 assets | Downloaded separately by `integrations/anydive/rosworld/resources.sh`; pinned revisions in that script | Retain upstream licences and asset terms; not bundled by this integration |
| Franka Panda USD and referenced props/materials | NVIDIA Isaac Sim 4.1 asset distribution; source URLs and byte hashes in [manifest](../assets/provenance/franka_manifest.json) | [Omniverse licence included with the development runtime](../licenses/NVIDIA-Omniverse.txt) |
| Inspire Hand left/right converted USD | [dexsuite/dex-urdf](https://github.com/dexsuite/dex-urdf), commit `f5e7132f22108164577fea4c25ef99b5cc0e1900` | [Original model provenance notice](../assets/robots/InspireHand/LICENSE.txt) |
| Keyboard, mouse and rigid probe | Prebuilt ROSWorld prototype assets | Metadata next to each USD/USDZ |

The Inspire source notice describes modified official STEP models and does not state a standard SPDX licence grant. It is retained verbatim rather than described as MIT or Apache. NVIDIA assets are distinct from ROSWorld source code; the bundled runtime licence is retained as provenance, not a new grant of rights.

The converted hand USD files embed their geometry. Their sidecar JSON records masses, joint order/limits, source frames and collision approximation. [hands_manifest.json](../assets/provenance/hands_manifest.json) preserves source URLs, fixed commits and original download hashes. Original CAD/URDF/mesh conversion inputs and conversion scripts are not distributed here.

OSWorld evaluator modules and the ten selected official task JSON files are copied unchanged from the workspace version; local screenshot capture, delivery receipts and VM recovery patches are retained in the runtime subset. The Docker-only provider factory is narrowed for this release. No OSWorld model agents, unrelated cloud providers, upstream Git history, VM images or task results are included.

Python packages, NVIDIA Isaac Sim, Docker, the Ubuntu guest and host system tools are installed externally under their respective licences. This repository's distribution manifest records the hashes of the files actually bundled.
