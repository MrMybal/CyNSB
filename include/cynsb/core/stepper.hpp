// Copyright (c) 2026 CyNSB Contributors
// SPDX-License-Identifier: MIT
//
// NeuralDynamicsStepper: advances one reduced soft body (rigid frame + modal coordinates q).
//
// Per substep h:
//   1. External forces: gravity / vertex forces on the rigid frame (free bodies) and projected
//      on the modes, f_ext = G R^T g + sum_i B_i^T R^T f_i.
//   2. Neural elastic force f_nl = -dE_nl/dq (CyNNL MLP gradient, conservative).
//   3. Exact propagation of every damped mode (2x2 matrix exponential, constant forcing
//      f_ext + f_nl over the step): unconditionally stable and free of numerical dissipation
//      for the linear part. Energy guard: the step may not create elastic energy beyond the
//      external work (regularization against the explicit non-linear term).
//   4. Analytic contacts (planes, spheres, boxes) on the surface proxies, solved at the position
//      level on the predicted end-of-substep configuration (projected Gauss-Seidel). A contact
//      impulse j at proxy p acts on the rigid frame (j / M, I^-1 r x j) and, as a constant force
//      j / h over the substep, on the modes: the exact propagator gives the modal response
//      dq = gq * B_p^T R^T j / h, dqdot = gv * B_p^T R^T j / h. Stiff modes therefore resist
//      (gq ~ 1 / omega^2) and soft modes deform: the body squashes and rebounds without the
//      contact ever kicking a stiff mode. Non-penetration (removing a fraction of any existing
//      penetration per substep) + Coulomb friction on the tangential displacement.
//   5. Position update (rigid symplectic Euler, quaternion integration).
// step() is const and reentrant: all mutable data lives in the caller's StepScratch.

#pragma once

#include "cynsb/core/colliders.hpp"
#include "cynsb/core/decoder.hpp"
#include "cynsb/core/energy_net.hpp"
#include "cynsb/core/model.hpp"

#include <memory>
#include <span>
#include <vector>

namespace cynsb {

struct RigidState {
    Vec3 position{};        // world centre of mass (body origin)
    Quat rotation{};
    Vec3 linearVelocity{};
    Vec3 angularVelocity{}; // world frame
};

struct ReducedState {
    RigidState rigid;
    std::vector<float> q;    // modal coordinates (d)
    std::vector<float> qdot; // modal velocities (d)
    uint32_t contactCount = 0;  // active contacts during the last step
    uint32_t guardActivations = 0; // energy-guard corrections since creation
    uint32_t recoveries = 0;    // non-finite states reset to rest since creation

    [[nodiscard]] BodyTransform transform() const noexcept { return {rigid.position, rigid.rotation}; }
};

// World-frame force applied on one simulation vertex during the next step (N).
struct VertexForce {
    uint32_t vertex = 0;
    Vec3 force{};
};

struct StepperDesc {
    uint32_t substeps = 2;
    uint32_t contactIterations = 8;
    float contactBaumgarte = 0.25f;  // fraction of an existing penetration removed per substep
    float contactMargin = 0.002f;    // speculative contact distance (m)
    float restitution = -1.0f;       // Poisson restitution of fast contacts; < 0: the model's baked value
    float restitutionSpeed = 0.25f;  // approach speed (m/s) below which contacts are fully inelastic
    float maxNormalizedQ = 6.0f;     // |q_k| <= maxNormalizedQ * qScale_k (training range guard)
    bool energyGuard = true;
    float energyGuardTolerance = 1.0e-4f; // relative
    uint32_t maxContacts = 256;
    Vec3 gravity{0.0f, -9.81f, 0.0f};
};

struct ReducedEnergy {
    double rigidKinetic = 0.0;
    double modalKinetic = 0.0;
    double linearElastic = 0.0;
    double nonlinearElastic = 0.0;
    double gravitational = 0.0;
    [[nodiscard]] double total() const noexcept {
        return rigidKinetic + modalKinetic + linearElastic + nonlinearElastic + gravitational;
    }
};

// Per-thread mutable data of NeuralDynamicsStepper::step (no allocation in step()).
class StepScratch {
public:
    StepScratch() = default;

private:
    friend class NeuralDynamicsStepper;
    struct Contact {
        uint32_t proxy = 0;
        Vec3 normal{}, t1{}, t2{}, r{};
        Vec3 slip{};          // predicted tangential displacement relative to the collider (no impulse)
        float gap = 0.0f;     // predicted end-of-substep distance minus its allowed value
        float wn = 0.0f, wt1 = 0.0f, wt2 = 0.0f; // compliances (m / (N s))
        float ln = 0.0f, lt1 = 0.0f, lt2 = 0.0f; // accumulated impulses (N s)
        float friction = 0.0f;
        float lr = 0.0f;       // accumulated restitution impulse (N s)
        float approach = 0.0f; // predicted normal velocity before the contact (m/s, < 0 approaching)
    };
    float cachedH = -1.0f;
    std::vector<float> p00, p01, p10, p11, gq, gv; // per-mode propagator for cachedH
    std::vector<float> fq, grad, qStar, qdStar, modalImpulse, modalResponse;
    std::vector<Contact> contacts;
    std::vector<float> jac; // contacts * 3 * d: Jn, Jt1, Jt2
};

class NeuralDynamicsStepper {
public:
    NeuralDynamicsStepper() = default;

    [[nodiscard]] static Result<NeuralDynamicsStepper> create(std::shared_ptr<const NsbModel> model,
                                                              const StepperDesc& desc = {});

    [[nodiscard]] const NsbModel& model() const noexcept { return *model_; }
    [[nodiscard]] const std::shared_ptr<const NsbModel>& modelPtr() const noexcept { return model_; }
    [[nodiscard]] const StepperDesc& desc() const noexcept { return desc_; }
    [[nodiscard]] StepperDesc& desc() noexcept { return desc_; }

    // Rest state at the given placement (position = world COM) with a rigid velocity.
    [[nodiscard]] ReducedState makeState(const BodyTransform& xf, const Vec3& linearVelocity = {},
                                         const Vec3& angularVelocity = {}) const;
    [[nodiscard]] StepScratch makeScratch() const;

    // Placement that reproduces mesh.restPositions exactly (position = rest COM, identity rotation).
    [[nodiscard]] BodyTransform restPlacement() const noexcept { return {model_->restCom, Quat{}}; }

    void step(ReducedState& state, std::span<const Collider> colliders, std::span<const VertexForce> forces,
              float dt, StepScratch& scratch) const;

    // Instantaneous world impulse at a simulation vertex (N s).
    void applyImpulse(ReducedState& state, uint32_t vertex, const Vec3& impulse) const;

    [[nodiscard]] ReducedEnergy energy(const ReducedState& state) const;

private:
    void substep(ReducedState& s, std::span<const Collider> colliders, std::span<const VertexForce> forces, float h,
                 StepScratch& sc) const;
    void preparePropagator(float h, StepScratch& sc) const;
    void clampToTrainedRange(std::span<float> q, std::span<float> qdot) const noexcept;
    [[nodiscard]] Vec3 bodyPoint(uint32_t vertex, std::span<const float> q) const noexcept;

    std::shared_ptr<const NsbModel> model_;
    StepperDesc desc_{};
    EnergyEvaluator energy_;
    Mat3 invInertiaBody_;
    float invMass_ = 0.0f;
    std::vector<uint32_t> proxies_; // non-anchored surface vertices
};

} // namespace cynsb
