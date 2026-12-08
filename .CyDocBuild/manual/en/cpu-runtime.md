---
id: cpu-runtime
title: CPU simulation
description: Load a model, manage bodies and advance their reduced dynamics.
section: Manual
parent: overview
order: 3
revision: 1
previous: baking
next: gpu-runtime
---

## A checked integration example {#example}

Link `cynsb::core`. This function loads an asset, creates a body above a plane and reconstructs its simulation vertices after one frame. It returns the first reported error.

```cpp
#include <cynsb/core/cpu_session.hpp>
#include <cynsb/core/format.hpp>
#include <memory>
#include <utility>
#include <vector>

cynsb::Status simulateFrame(const std::filesystem::path& path) {
    auto loaded = cynsb::loadModel(path);
    if (!loaded.ok()) return loaded.status();
    auto model = std::make_shared<const cynsb::NsbModel>(
        std::move(loaded.value()));

    auto created = cynsb::CpuNsbSession::create(model);
    if (!created.ok()) return created.status();
    auto session = std::move(created.value());
    session.colliders().push_back(
        cynsb::Collider::plane({0, 1, 0}, 0.0f, 0.8f));

    cynsb::BodyDesc desc;
    desc.transform.position = {0, 1, 0};
    auto body = session.addBody(desc);
    if (!body.ok()) return body.status();
    auto status = session.step(1.0f / 60.0f);
    if (!status.ok()) return status;

    std::vector<cynsb::Vec3> positions(model->vertexCount());
    return session.reconstruct(body.value(), positions);
}
```

## Ownership and handles {#ownership}

`CpuNsbSession` shares a `std::shared_ptr<const NsbModel>` and owns mutable body states. `CpuSessionDesc::maxBodies` defaults to 1024. Use `isValid` before operating on a stored handle; `removeBody` allows the session to reuse its slot. Read `bodies()` for current handles. Do not retain pointers returned by `state()` across changes that can alter body storage.

`BodyDesc::transform.position` is the world centre of mass. `addBodyAtRest()` uses the model's rest placement, which is useful for anchored shapes. SI units are used: metres, seconds, kilograms, newtons and newton-seconds.

## Per-frame work {#step}

Call `addVertexForce` for a force that applies to the next `step()` only. `applyImpulse` immediately changes a body. The session advances bodies in parallel through CyNNL by default; set `CpuSessionDesc::parallelBodies=false` to select sequential stepping.

`StepperDesc` defaults to two substeps, eight contact iterations, gravity `(0, -9.81, 0)` and an enabled energy guard. Contacts use analytic planes, spheres and boxes; this interface does not provide arbitrary triangle-mesh collision or a body-to-body collision solver.

## Reconstruction and diagnostics {#output}

Allocate output spans with `model.vertexCount()` entries for `reconstruct` and `reconstructWithNormals`. They return world-space simulation vertices, not the dense visual mesh. `EmbeddedVisualMesh` supports dense CPU reconstruction; [Vulkan reconstruction](doc:gpu-runtime) provides device buffers.

`bounds()` returns a world AABB from the linear contact proxies. `volume()` measures the reconstructed tetrahedral volume. Inspect `ReducedState::contactCount`, `guardActivations` and `recoveries` when diagnosing a problematic rollout. A finite state alone does not establish physical accuracy.
