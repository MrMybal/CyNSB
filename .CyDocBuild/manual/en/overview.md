---
id: overview
title: CyNSB
description: Bake a soft-body model, simulate it on the CPU and reconstruct its visual mesh.
section: Manual
order: 0
revision: 1
next: build
---

## Neural subspace soft bodies {#introduction}

CyNSB (Cy Neural Soft-Body) is a C++20 library for engine developers. It turns reference finite-element simulations into a compact reduced model. At runtime, the CPU advances modal coordinates and a rigid frame; an optional Vulkan backend reconstructs a dense visual mesh.

CyNSB 0.1.0 builds on CyNNL 0.4.0 for neural training and inference. It uses C++20 and Slang without a Python, PyTorch or CUDA dependency. The public interfaces use floats, spans and value types rather than engine-specific objects.

## Choose a workflow {#workflows}

1. [Build the tools](doc:build#cpu) with the CPU-only preset, or enable Vulkan.
2. [Bake a model](doc:baking#first-bake) from a ball, beam or tire scenario.
3. [Create a CPU session](doc:cpu-runtime#example), add bodies and advance the simulation.
4. [Reconstruct a visual mesh](doc:gpu-runtime#integration) in your engine's Vulkan device when needed.
5. [Evaluate accuracy and cost](doc:evaluation#benchmark) against the reference FEM for your workload.

## Processing stages {#pipeline}

```diagram
{"type":"flow","title":"CyNSB pipeline","description":"Offline simulation produces a reusable model; CPU dynamics and optional GPU reconstruction consume it at runtime.","nodes":[{"id":"fem","label":"Reference FEM","x":0,"y":0},{"id":"bake","label":"PCA and training","x":220,"y":0},{"id":"model","label":".cynsb model","x":440,"y":0},{"id":"cpu","label":"CPU dynamics","x":440,"y":150},{"id":"gpu","label":"Visual reconstruction","x":220,"y":150}],"edges":[{"from":"fem","to":"bake"},{"from":"bake","to":"model"},{"from":"model","to":"cpu"},{"from":"cpu","to":"gpu"}]}
```

The bake combines a Stable Neo-Hookean tetrahedral FEM, mass-weighted PCA, statically condensed stiffness, a residual decoder, optional neural energy and restitution calibration. The runtime propagates damped modes and handles analytic plane, sphere and box contacts with friction.

## Scope {#scope}

A session shares one immutable model across its bodies. Reduced simulation approximates the deformations represented by the bake. Large deformation modes outside that training range, especially strong beam torsion, can have substantial errors even when the stability guards keep the rollout finite. Read [limitations and remedies](doc:troubleshooting#accuracy) before selecting a model for an application.

The [binary format](doc:model-format), [public API](doc:api) and [licenses](doc:licenses) describe integration contracts and distribution terms.
