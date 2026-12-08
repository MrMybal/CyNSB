# CyNSB integration guide

CyNSB is a C++20 neural-subspace soft-body library, version 0.1.0, using CyNNL 0.4.0. Read the host project's own instructions before changing an integration. Keep the CPU-only path independent of Vulkan.

## Start here

- [Build and link targets](.CyDocBuild/manual/en/build.md): `cynsb::core`, `cynsb::bake`, optional `cynsb::vk`.
- [CPU integration example](.CyDocBuild/manual/en/cpu-runtime.md): inspect every `Result`/`Status`, preserve model ownership and handle validity.
- [Vulkan integration](.CyDocBuild/manual/en/gpu-runtime.md): engine-owned context, explicit GPU slot mapping and caller synchronization.
- [Public API map](.CyDocBuild/manual/en/api.md): headers, symbols and contracts.
- [Technical design](docs/DESIGN.md): numerical method and GPU layouts.
- [Documentation toolchain](.CyDocBuild/README.md): pinned CyDoc 0.2.0, full English/French sources and generated export.
- [Generated reader guide](Documentation/DocAI.md): actual page IDs and local HTML routes.

## Building CyNSB

Supply a compatible CyNNL 0.4.0 source tree at `../CyNNL`, set `CYNNL_DIR`, or select `CYNSB_USE_INSTALLED_CYNNL=ON`. The published CyNNL 0.3.0 branch cannot build this project. Configure/build/test with `cpu-release`, `cpu-debug`, `vk-release` or `vk-debug`; enable `CYNSB_BUILD_BENCHMARKS` for CPU benchmark builds. Windows needs a compiler developer environment and Ninja on PATH.

## Building with CyNSB

Use the public headers under `include/cynsb/`, link the required exported target and keep models immutable while sessions share them. Check factory and file results before accessing values. Force APIs apply to the next CPU step; impulses apply immediately. Reconstruct into spans sized for the simulation or embedded visual mesh as appropriate. Vulkan resources remain owned by the host; avoid updating in-flight buffers.

Do not treat reference benchmark figures as a guarantee for other hardware or models. Diagnose accuracy against FEM, not merely finite states or training loss. Preserve binary format versioning, checksums and layout contracts.
