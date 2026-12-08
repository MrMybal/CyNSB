// Copyright (c) 2026 CyNSB Contributors
// SPDX-License-Identifier: MIT
//
// CpuNsbSession: the gameplay-side runtime. Owns the reduced states of many bodies of one model,
// the analytic colliders, and steps them all on the CPU (bodies spread over the host's threads
// through cynnl::parallelFor, so an installed cynnl::IParallelExecutor is honoured). Outputs are
// engine-neutral: reduced state (q, rigid frame), simulation-vertex positions / normals, AABB.
// High-resolution visual reconstruction lives in cynsb::vk (VkNsbSession) or, on the CPU, in
// EmbeddedVisualMesh (visual_mesh.hpp).

#pragma once

#include "cynsb/core/colliders.hpp"
#include "cynsb/core/decoder.hpp"
#include "cynsb/core/model.hpp"
#include "cynsb/core/stepper.hpp"

#include <memory>
#include <span>
#include <vector>

namespace cynsb {

using BodyHandle = uint32_t;
inline constexpr BodyHandle kInvalidBody = ~0u;

struct BodyDesc {
    BodyTransform transform{};  // position = world centre of mass
    Vec3 linearVelocity{};
    Vec3 angularVelocity{};
};

struct CpuSessionDesc {
    StepperDesc stepper{};
    uint32_t maxBodies = 1024;
    bool parallelBodies = true;   // step bodies through cynnl::parallelFor
};

class CpuNsbSession {
public:
    CpuNsbSession() = default;

    [[nodiscard]] static Result<CpuNsbSession> create(std::shared_ptr<const NsbModel> model,
                                                      const CpuSessionDesc& desc = {});

    [[nodiscard]] const NsbModel& model() const noexcept { return stepper_.model(); }
    [[nodiscard]] const std::shared_ptr<const NsbModel>& modelPtr() const noexcept { return stepper_.modelPtr(); }
    [[nodiscard]] const NeuralDynamicsStepper& stepper() const noexcept { return stepper_; }
    [[nodiscard]] NeuralDynamicsStepper& stepper() noexcept { return stepper_; }

    [[nodiscard]] Result<BodyHandle> addBody(const BodyDesc& desc);
    // Body at the rest placement of the mesh (restPositions as authored).
    [[nodiscard]] Result<BodyHandle> addBodyAtRest();
    void removeBody(BodyHandle body);
    [[nodiscard]] bool isValid(BodyHandle body) const noexcept;
    [[nodiscard]] uint32_t bodyCount() const noexcept;
    [[nodiscard]] std::span<const BodyHandle> bodies() const noexcept { return liveHandles_; }

    [[nodiscard]] std::vector<Collider>& colliders() noexcept { return colliders_; }
    [[nodiscard]] const std::vector<Collider>& colliders() const noexcept { return colliders_; }

    // Forces for the next step() only; impulses act immediately.
    void addVertexForce(BodyHandle body, uint32_t vertex, const Vec3& force);
    void applyImpulse(BodyHandle body, uint32_t vertex, const Vec3& impulse);

    // Advances every body by dt (seconds).
    [[nodiscard]] Status step(float dt);

    [[nodiscard]] const ReducedState* state(BodyHandle body) const noexcept;
    [[nodiscard]] ReducedState* state(BodyHandle body) noexcept;

    // World positions of every simulation vertex (N); withResidual adds the neural residual.
    [[nodiscard]] Status reconstruct(BodyHandle body, std::span<Vec3> positions, bool withResidual = true);
    // World positions + area-weighted surface normals of every simulation vertex.
    [[nodiscard]] Status reconstructWithNormals(BodyHandle body, std::span<Vec3> positions, std::span<Vec3> normals,
                                                bool withResidual = true);
    // World AABB of the contact proxies (linear decoder, no network evaluation).
    [[nodiscard]] Aabb bounds(BodyHandle body) const;
    // Volume of the reconstructed tet mesh (m^3).
    [[nodiscard]] Result<double> volume(BodyHandle body, bool withResidual = true);

private:
    struct Body {
        ReducedState state;
        std::vector<VertexForce> forces;
        bool alive = false;
    };
    void rebuildLiveList();

    NeuralDynamicsStepper stepper_;
    SubspaceDecoder decoder_;
    CpuSessionDesc desc_{};
    std::vector<Body> bodies_;
    std::vector<BodyHandle> liveHandles_;
    std::vector<BodyHandle> freeList_;
    std::vector<StepScratch> scratch_;
    std::vector<Collider> colliders_;
    std::vector<Vec3> tmp_;
};

} // namespace cynsb
