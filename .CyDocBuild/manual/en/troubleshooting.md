---
id: troubleshooting
title: Troubleshooting and limits
description: Resolve missing dependencies, load errors and inaccurate or unstable rollouts.
section: Manual
parent: overview
order: 7
revision: 1
previous: evaluation
next: api
---

## Configuration cannot find CyNNL {#dependency}

Check `CYNNL_DIR` and the dependency's `CMakeLists.txt`. CyNSB requires at least CyNNL 0.4.0; the currently published 0.3.0 main branch lacks the needed interfaces. Provide the compatible source tree or an installed CyNNL 0.4 package. When tests are enabled, check the doctest header or set `CYNSB_DOCTEST_DIR`.

## Vulkan or Slang is unavailable {#gpu}

Use the CPU-only preset to bake and simulate without a GPU. For Vulkan, verify the loader, device support and `slangc` resolution in CyNNL. A skipped Vulkan suite is not a GPU execution. `--backend gpu` explicitly requests GPU training; `--backend auto` allows a CPU fallback.

## A model fails to load {#files}

Read `Result::status().message`. Check that the asset is a complete `.cynsb` file with the exact supported format version. Obtain or regenerate the asset rather than bypassing CRC, size or layout validation. See [binary format](doc:model-format#layout).

## Deformation is stable but inaccurate {#accuracy}

Compare a rollout against the FEM using `--eval` or `bake::compareRollout`. Inspect the sampled loads, latent dimension, decoder error and volume ratios. More training cannot create deformation modes absent from the basis and trajectory set. Strong beam torsion is a documented difficult case. Small changes in ball restitution shift later impact timing, so choose a comparison interval that matches the application task.

The current contact API uses analytic external colliders; body-to-body contacts and arbitrary triangle-mesh collision are outside that interface. A larger visual mesh improves rendering density, not the physical state dimension.

## The runtime activates guards {#guards}

Inspect `guardActivations` and `recoveries`, applied forces, step size and coordinate magnitudes. Use a fixed application timestep and examine out-of-training-range motions. The energy guard and coordinate clamp aim to keep states bounded; they are not accuracy certificates. Recheck the bake and reference simulation when guards activate repeatedly.

## Share a reproducible issue {#issues}

Use the [CyNSB issue tracker](https://github.com/MrMybal/CyNSB/issues). Include the library/dependency versions, build options, shape, seed, relevant command and a small non-private reproduction. Specify whether the run was CPU-only or Vulkan and whether a model was trained on CPU or GPU.
