---
id: api
title: Public API map
description: Find the public headers, interfaces and data contracts for each integration task.
section: Reference
order: 8
revision: 1
kind: api
---

## Models and files {#models}

`<cynsb/core/model.hpp>` declares `NsbModel`, its arrays, optional networks and validation. `<cynsb/core/format.hpp>` declares:

```cpp
Result<NsbModel> loadModel(const std::filesystem::path& path);
Status saveModel(const NsbModel& model, const std::filesystem::path& path);
Result<std::vector<uint8_t>> serializeModel(const NsbModel& model);
Result<NsbModel> deserializeModel(std::span<const uint8_t> bytes);
```

These declarations are in namespace `cynsb`. See [model format](doc:model-format) for sections and version checks. `Result<T>::ok()` must be true before `value()`; `status()` supplies the error code and message.

## CPU sessions {#sessions}

`<cynsb/core/cpu_session.hpp>` declares the main runtime interface:

```cpp
static Result<CpuNsbSession> create(
    std::shared_ptr<const NsbModel> model, const CpuSessionDesc& desc = {});
Result<BodyHandle> addBody(const BodyDesc& desc);
Status step(float dt);
Status reconstruct(BodyHandle body, std::span<Vec3> positions,
                   bool withResidual = true);
```

`dt` is seconds and the output span needs one entry per simulation vertex. `colliders()` exposes analytic colliders. `state()` returns a pointer to modal and rigid state, or null for an invalid body. The [CPU guide](doc:cpu-runtime) covers handles and forces.

`<cynsb/core/stepper.hpp>` provides lower-level `NeuralDynamicsStepper` and caller-owned `StepScratch`. Its `step` method is const and reentrant when each concurrent call uses independent state and scratch storage.

## Bake and visual mesh {#bake}

`<cynsb/bake/baker.hpp>` exposes `bake::BakeConfig`, `bake::bake`, `bake::projectionError` and `bake::compareRollout`. The bake result shares a model and contains trajectories and timings. These APIs require `cynsb::bake`.

`<cynsb/core/visual_mesh.hpp>` provides `makeVisualMesh` and `EmbeddedVisualMesh`, which embed dense visual vertices in the simulation tetrahedra. Use the same embedded mesh for CPU reference reconstruction and the Vulkan session.

## Vulkan and shaders {#vulkan}

`<cynsb/vk/vk_session.hpp>` provides the move-only `cynsb::vk::VkNsbSession`. Its factory accepts a non-owning `cynnl::vk::VkContext`, queue, command pool and shared embedded mesh. `setBody`, `recordReconstruct`, `positionBuffer` and `normalBuffer` form the per-frame interface. See [Vulkan integration](doc:gpu-runtime#integration) for lifetime and synchronization requirements.

`shaders/public/cynsb.slang` contains GPU layouts; include its directory in Slang's import paths and use `import cynsb;`. Float4 output elements and scalar buffer layouts must match the host-side declarations.
