---
id: baking
title: Bake a model
description: Generate a .cynsb asset and select the training backend and quality settings.
section: Manual
parent: overview
order: 2
revision: 1
previous: build
next: cpu-runtime
---

## First bake {#first-bake}

From the repository root after a CPU Release build:

```sh
./build/cpu-release/cynsb-bake --shape ball --latent-dim 16 --backend cpu --quick --out ball.cynsb --eval
```

On Windows the executable is `build/cpu-release/cynsb-bake.exe`. The tool prints training progress, writes the model and, with `--eval`, reports rollout errors and volume ratios against its FEM trajectories. `--quick` reduces the workload for an initial run; use normal settings when assessing quality.

## Shapes and training {#options}

| Option | Meaning and default |
| --- | --- |
| `--shape ball\|beam\|tire` | Procedural tetrahedral mesh; default `ball` |
| `--latent-dim 16\|32\|48` | Advertised reduced dimensions; default 16 |
| `--backend auto\|gpu\|cpu` | Default `auto`; GPU residual training when available |
| `--out file.cynsb` | Default `<shape>_d<d>.cynsb` |
| `--trajectories N` | FEM trajectories; default 8 |
| `--frames N` | Frames per trajectory at 60 Hz; default 300 |
| `--fem-substeps N` | Implicit FEM substeps per frame; default 8 |
| `--decoder-steps N` | Residual training steps; default 2500 |
| `--energy-steps N` | Energy training steps; default 2500 |
| `--seed N` | Random seed; default 42 |
| `--quick` | 3 trajectories, 120 frames, 300 decoder/energy steps, 256 energy samples |
| `--eval` | Compare the reduced model with every generated scenario |

Place `--quick` before individual settings you want to override, because arguments are applied in order. The GPU backend needs a Vulkan-enabled build and a compatible headless device. It trains the residual decoder with `cynnl::vk::VkNetwork`; energy training remains on the CPU. `auto` selects a usable GPU or falls back to CPU.

The built-in ball is free; the beam is clamped and the tire is anchored at its rim. The C++ `bake::BakeConfig` also accepts `customMesh`, material overrides and additional training controls.

## What is learned {#model}

FEM snapshots produce a mass-orthonormal PCA basis. Static condensation yields `K_eff = (Bᵀ M K⁻¹ M B)⁻¹`; modal rotation diagonalizes it. The residual decoder learns displacement outside the linear basis using normalized modal coordinates and rest positions.

The optional energy network is retained only when it improves normalized force error and passes a rollout gate. Otherwise the model uses its quadratic condensed energy. Restitution is calibrated from reference rebounds. A successful bake does not imply that every future motion is represented by the sampled trajectories.

## Save and assess {#assessment}

Keep the `.cynsb` file with your application assets. [Load it](doc:cpu-runtime#example) with `loadModel`, checking the result before constructing a session. Use [evaluation tools](doc:evaluation) to compare new loads and meshes against the FEM instead of selecting quality solely by training loss.
