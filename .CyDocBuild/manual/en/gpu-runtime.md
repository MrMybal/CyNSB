---
id: gpu-runtime
title: Vulkan visual reconstruction
description: Rebuild dense positions and normals on an engine-owned Vulkan device.
section: Manual
parent: cpu-runtime
order: 4
revision: 1
previous: cpu-runtime
next: model-format
---

## Integrate with an engine {#integration}

Link `cynsb::vk` and include `<cynsb/vk/vk_session.hpp>`. Wrap the engine's existing device in a CyNNL `VkContext`; CyNSB does not own or destroy the instance, device or queue. Keep those objects, the compute-capable queue and command pool alive while the session uses them.

1. Generate a visual mesh with `makeVisualMesh(*model, targetVertexCount)` or supply a suitable visual mesh.
2. Call `EmbeddedVisualMesh::create(model, visualMesh)` and check its result.
3. Share that embedded mesh with `VkNsbSession::create(ctx, queue, pool, mesh, desc)`.
4. After the CPU step, upload each active body's `state->transform()` and `state->q` with `setBody`.
5. Record `recordReconstruct(cmd, bodyCount)` before drawing from `positionBuffer()` and `normalBuffer()`.

Every fallible method returns a `Status` or `Result`; check it before using outputs. Body slots are GPU indices in `[0, maxBodies)`, independent of CPU handles. Maintain your own CPU-to-GPU slot mapping when removing bodies.

## Buffers and synchronization {#buffers}

Outputs are float4 values per vertex. Body `b` begins at byte offset `b * vertexCount * 16`. The session records a compute-to-consumer barrier after reconstruction. The engine still owns submission, command-buffer lifetime and synchronization between frames, queues and any host writes. Do not overwrite in-flight body buffers with `setBody`.

`reconstruct(bodyCount, &milliseconds)` is a synchronous convenience submit suitable for tools. `downloadPositions` and `downloadNormals` perform synchronous readback for one body. Prefer recorded work in the engine's frame graph when avoiding a per-frame wait.

## Compute passes {#passes}

| Pass | Output |
| --- | --- |
| `cynsb_residual` | Neural residual at simulation vertices using inline CyNNL FP16 evaluation |
| `cynsb_reconstruct` | Dense positions from the FP16 visual basis and interpolated residual |
| `cynsb_normals` | Area-weighted visual normals using triangle adjacency |

The neural network is evaluated at simulation vertices, so its evaluation count does not grow with render-mesh density. `VkNsbSessionDesc::residual=false` selects linear reconstruction; `normals=false` skips normal recomputation. Defaults enable both, with a capacity of 64 bodies. The shader-facing module is `shaders/public/cynsb.slang` (`import cynsb;`).
