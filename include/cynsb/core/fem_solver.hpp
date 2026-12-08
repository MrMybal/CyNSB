// Copyright (c) 2026 CyNSB Contributors
// SPDX-License-Identifier: MIT
//
// Reference tetrahedral FEM (clean-room MIT): Stable Neo-Hookean elasticity (Smith et al. 2018)
// integrated with implicit (backward) Euler substeps. Each substep minimises the incremental
// potential  G(x) = sum_i m_i/(2h^2) |x_i - y_i|^2 + E_SNH(x)  (y = inertial prediction) with an
// inexact Newton method: the exact SNH Hessian is applied matrix-free inside a preconditioned
// conjugate gradient (block-Jacobi with the exact 3x3 vertex blocks
// m_i/h^2 I + sum_t V_t (mu |b|^2 I + lambda (cof F b)(cof F b)^T), which are always SPD because
// det F is affine along a rank-one perturbation), negative curvature truncates the CG, and an
// Armijo line search on G guarantees descent. Converges on stiff, slender bodies where local
// Gauss-Seidel schemes stall, the rest shape is an exact fixed point (P(I) = 0), and inverted
// elements recover. Contacts with analytic colliders are part of G: a stiff quadratic penalty
// k_i/2 max(0, -d)^2 (k_i = contactStiffness m_i / h^2, Hessian k_i n n^T) and a smoothed Coulomb
// friction potential mu N f0(|u_t|) with the normal force N lagged per Newton iteration (as in
// IPC, Li et al. 2020), u_t the tangential displacement relative to the (moving) collider.
// Deterministic (bit-identical whatever the thread count), double precision inside the solve.

#pragma once

#include "cynsb/core/colliders.hpp"
#include "cynsb/core/neo_hookean.hpp"
#include "cynsb/core/tet_mesh.hpp"

#include <cynnl/core/types.hpp>

#include <span>
#include <vector>

namespace cynsb {

using Status = cynnl::Status;
using StatusCode = cynnl::StatusCode;
template <typename T>
using Result = cynnl::Result<T>;

struct FemSolverDesc {
    Material material{};
    uint32_t substeps = 8;                // implicit Euler substeps per step() call
    uint32_t newtonIterations = 4;        // max Newton iterations per substep
    uint32_t cgIterations = 200;          // max PCG iterations per Newton iteration
    float cgTolerance = 5.0e-3f;          // relative PCG residual (inexact Newton)
    float newtonTolerance = 1.0e-5f;      // stop once the largest Newton update is below this (m)
    float contactStiffness = 1.0e4f;      // contact penalty per vertex, in units of m_i / h^2
    float frictionVelocity = 1.0e-2f;     // static-friction smoothing velocity (m/s)
    Vec3 gravity{0.0f, -9.81f, 0.0f};     // m/s^2
    float damping = 0.0f;                 // extra velocity damping (1/s); implicit Euler already dissipates
};

// Solver effort of the last step() call (summed over its substeps).
struct FemSolveStats {
    uint32_t newtonIterations = 0;
    uint32_t cgIterations = 0;
};

struct FemEnergy {
    double kinetic = 0.0;
    double elastic = 0.0;
    double gravitational = 0.0; // relative to y = 0 along -gravity
    [[nodiscard]] double total() const noexcept { return kinetic + elastic + gravitational; }
};

class FemSolver {
public:
    FemSolver() = default;

    [[nodiscard]] static Result<FemSolver> create(const TetMesh& mesh, const FemSolverDesc& desc);

    // Rest shape placed at world transform (translation, rotation about the rest COM), zero velocity.
    void reset(const Vec3& translation = {}, const Quat& rotation = {});
    // Rigid velocity field v + omega x (x - com) (anchored vertices keep zero velocity).
    void setRigidVelocity(const Vec3& linear, const Vec3& angular);

    // External force on vertex i for the next step() only (N).
    void addVertexForce(uint32_t vertex, const Vec3& force);
    void clearForces();

    [[nodiscard]] std::vector<Collider>& colliders() noexcept { return colliders_; }
    [[nodiscard]] const std::vector<Collider>& colliders() const noexcept { return colliders_; }

    // Advances by dt seconds (desc.substeps implicit substeps). External forces are cleared after.
    void step(float dt);

    [[nodiscard]] std::span<const Vec3> positions() const noexcept { return x_; }
    [[nodiscard]] std::span<Vec3> positions() noexcept { return x_; }
    [[nodiscard]] std::span<const Vec3> velocities() const noexcept { return v_; }
    [[nodiscard]] std::span<Vec3> velocities() noexcept { return v_; }
    [[nodiscard]] std::span<const float> masses() const noexcept { return mass_; }
    [[nodiscard]] const TetMesh& mesh() const noexcept { return mesh_; }
    [[nodiscard]] std::span<const TetRest> tetRest() const noexcept { return rest_; }
    [[nodiscard]] const FemSolverDesc& desc() const noexcept { return desc_; }
    [[nodiscard]] FemSolverDesc& desc() noexcept { return desc_; }
    [[nodiscard]] float totalMass() const noexcept { return totalMass_; }
    [[nodiscard]] Vec3 centerOfMass() const noexcept;
    [[nodiscard]] Vec3 restCenterOfMass() const noexcept { return restCom_; }
    [[nodiscard]] FemEnergy energy() const;
    [[nodiscard]] double volume() const noexcept { return meshVolume(mesh_, x_); }
    [[nodiscard]] const FemSolveStats& lastStepStats() const noexcept { return stats_; }

private:
    void solveElasticity(float h);
    // Per-tet kernels run in parallel (cynnl::parallelFor) into per-tet buffers, then every vertex
    // gathers its corners in a fixed order and reductions are sequential: the result is
    // bit-identical whatever the thread count.
    [[nodiscard]] double potential(std::span<const Vec3d> x, double invH2);
    [[nodiscard]] double elasticGradient(std::span<const Vec3d> x, std::span<Vec3d> grad);
    void gatherCorners(std::span<Vec3d> out);
    // Adds the contact penalty gradient (and, when hess is not empty, its Hessian blocks); returns its energy.
    double contactTerms(std::span<const Vec3d> x, double invH2, std::span<Vec3d> grad, std::span<Mat3d> hess) const;
    void linearize(double invH2);
    void applyHessian(std::span<const Vec3d> v, std::span<Vec3d> out, double invH2);
    void updateLaggedContacts(double invH2);

    TetMesh mesh_;
    FemSolverDesc desc_{};
    std::vector<TetRest> rest_;
    std::vector<float> mass_;
    std::vector<float> invMass_;
    std::vector<Vec3> x_;
    std::vector<Vec3> xPrev_;
    std::vector<Vec3> v_;
    std::vector<Vec3> force_;
    std::vector<Vec3> inertia_;        // y = x_prev + h v + h^2 (g + f / m)
    // Newton / PCG scratch (double precision).
    struct TetLinearization {
        Mat3d f, cof;
        double k = 0.0; // lambda (J - 1) - mu
    };
    std::vector<TetLinearization> lin_;
    std::vector<Mat3d> precond_;
    std::vector<Mat3d> contactH_;      // contact + friction Hessian blocks at the linearization point
    std::vector<double> lagN_;         // lagged normal force per (vertex, collider)
    std::vector<Vec3d> xd_, yd_, xt_, grad_, dir_, r_, z_, p_, ap_;
    std::vector<Mat3d> dmInvD_;
    std::vector<Vec3d> tetOut_;        // 4 corner vectors per tet
    std::vector<double> tetEnergy_;
    std::vector<uint32_t> adjStart_;   // CSR vertex -> (tet << 2 | corner), ascending
    std::vector<uint32_t> adjTets_;
    FemSolveStats stats_{};
    std::vector<Collider> colliders_;
    Vec3 restCom_{};
    float totalMass_ = 0.0f;
};

} // namespace cynsb
