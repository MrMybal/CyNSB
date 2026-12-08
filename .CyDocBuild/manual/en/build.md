---
id: build
title: Build and integrate
description: Configure CPU-only or Vulkan targets and link CyNSB into a CMake project.
section: Manual
parent: overview
order: 1
revision: 1
previous: overview
next: baking
---

## Requirements {#requirements}

Use a C++20 compiler, Ninja and CMake 3.25 or later for the supplied version-6 presets. Direct CMake configuration requires at least 3.23. On Windows, run from a Visual Studio developer shell. Place the CyNNL 0.4.0 source checkout next to CyNSB, or supply `-DCYNNL_DIR=/path/to/CyNNL` when configuring.

```sh
git clone https://github.com/MrMybal/CyNSB.git
cd CyNSB
```

Supply CyNNL 0.4.0 separately. The currently published CyNNL main branch is 0.3.0 and cannot build this version of CyNSB; cloning that branch alone is insufficient.

## CPU-only build {#cpu}

```sh
cmake --preset cpu-release
cmake --build --preset cpu-release --parallel
ctest --preset cpu-release
```

This builds the core library, bake library, CLI and CPU suite without a Vulkan SDK, Slang compiler or GPU. The `cpu-debug` preset provides the Debug variant. Benchmarks are disabled in CPU presets; add `-DCYNSB_BUILD_BENCHMARKS=ON` to configure them.

## Vulkan build {#vulkan}

```sh
cmake --preset vk-release
cmake --build --preset vk-release --parallel
ctest --preset vk-release
```

The Vulkan path needs a Vulkan loader and a compatible device. CyNNL resolves `slangc` for shader compilation. The `vk-debug` preset builds Debug. Shaders use SPIR-V 1.6 and scalar layout. `CYNSB_EMBED_SPIRV=ON` embeds shader code by default; when disabled, distribute the compiled shaders and set `VkNsbSessionDesc::spirvDirectory`.

## CMake integration {#integration}

```cmake
set(CYNSB_ENABLE_VULKAN OFF CACHE BOOL "" FORCE)
set(CYNSB_BUILD_TESTS OFF CACHE BOOL "" FORCE)
set(CYNSB_BUILD_BAKE_CLI OFF CACHE BOOL "" FORCE)
set(CYNSB_BUILD_BENCHMARKS OFF CACHE BOOL "" FORCE)
add_subdirectory(external/CyNSB)
target_link_libraries(my_app PRIVATE cynsb::core)
```

Set `CYNNL_DIR` to the actual dependency location when it is not a sibling checkout. Link `cynsb::bake` for offline preparation or `cynsb::vk` for Vulkan reconstruction. Enable Vulkan before adding CyNSB if using the latter.

| Target | Role |
| --- | --- |
| `cynsb::core` | FEM, reduced models, CPU sessions, file I/O and visual mesh support |
| `cynsb::bake` | Scenarios, PCA, stiffness condensation and training |
| `cynsb::vk` | Optional GPU visual reconstruction |
| `cynsb-bake` | Command-line model preparation |
| `cynsb-bench` | Optional performance, accuracy and OBJ export tool |

## Installed packages {#packages}

`CYNSB_USE_INSTALLED_CYNNL=ON` uses `find_package(CyNNL 0.4 CONFIG REQUIRED)` instead of adding sources. `CYNSB_INSTALL=ON` requires that installed dependency mode. Install into your chosen prefix, then consume `find_package(CyNSB CONFIG REQUIRED)` and the exported `cynsb::core`, `cynsb::bake` and optional `cynsb::vk` targets. Tests also need doctest, supplied by the sibling CyNNL tree, an installed package or `CYNSB_DOCTEST_DIR`.
