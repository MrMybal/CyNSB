// Copyright (c) 2026 CyNSB Contributors
// SPDX-License-Identifier: MIT
//
// Stable Neo-Hookean hyperelasticity (Smith, de Goes & Kim, "Stable Neo-Hookean Flesh
// Simulation", SIGGRAPH 2018), rest-stable form of Kim & Eberle ("Dynamic Deformables", 2022):
//
//     Psi(F) = mu/2 (I_C - 3) - mu (J - 1) + lambda/2 (J - 1)^2,   I_C = |F|_F^2,  J = det F
//     P(F)   = dPsi/dF = mu F + (lambda (J - 1) - mu) dJ/dF,        dJ/dF = cof(F)
//
// Psi(I) = 0 and P(I) = 0 (rest-stable), Psi(R F) = Psi(F) for any rotation R, and Psi stays
// finite with a restoring force when an element inverts (J <= 0). Linearizing gives linear
// elasticity with Lame parameters (mu, lambda_L) when lambda = lambda_L + mu (see Material).
// The reference solver (fem_solver.hpp) integrates it with implicit Euler (vertex block descent).

#pragma once

#include "cynsb/core/math.hpp"
#include "cynsb/core/tet_mesh.hpp"

#include <span>
#include <vector>

namespace cynsb {

struct Material {
    float youngModulus = 3.0e5f; // Pa
    float poissonRatio = 0.45f;  // [0, 0.5)
    float density = 1100.0f;     // kg/m^3

    // Lame mu (shear modulus).
    [[nodiscard]] float mu() const noexcept { return youngModulus / (2.0f * (1.0f + poissonRatio)); }
    // Classical Lame lambda.
    [[nodiscard]] float lambdaLame() const noexcept {
        return youngModulus * poissonRatio / ((1.0f + poissonRatio) * (1.0f - 2.0f * poissonRatio));
    }
    // Stable Neo-Hookean lambda (= lambda_L + mu, consistent with linear elasticity).
    [[nodiscard]] float lambdaSnh() const noexcept { return lambdaLame() + mu(); }
};

// Default material of each built-in shape (rubber ball, stiff foam beam, rubber tire).
[[nodiscard]] Material defaultMaterial(ShapeKind kind) noexcept;

template <typename T>
[[nodiscard]] inline T snhEnergyDensity(const Mat3T<T>& f, T mu, T lambda) noexcept {
    const T ic = frobeniusSq(f);
    const T j = determinant(f);
    return T(0.5) * mu * (ic - T(3)) - mu * (j - T(1)) + T(0.5) * lambda * (j - T(1)) * (j - T(1));
}

template <typename T>
[[nodiscard]] inline Mat3T<T> snhPk1(const Mat3T<T>& f, T mu, T lambda) noexcept {
    const T j = determinant(f);
    return f * mu + cofactor(f) * (lambda * (j - T(1)) - mu);
}

// Rest data of one tet: inverse of the rest edge matrix Dm = [X1-X0, X2-X0, X3-X0] and volume.
struct TetRest {
    Mat3 dmInv;
    float volume = 0.0f;
};

[[nodiscard]] std::vector<TetRest> computeTetRest(const TetMesh& mesh);

// Deformation gradient F = Ds Dm^-1 of tet t at positions x.
template <typename T>
[[nodiscard]] inline Mat3T<T> deformationGradient(std::span<const Vec3T<T>> x, const std::array<uint32_t, 4>& t,
                                                  const Mat3T<T>& dmInv) noexcept {
    const Mat3T<T> ds{x[t[1]] - x[t[0]], x[t[2]] - x[t[0]], x[t[3]] - x[t[0]]};
    return ds * dmInv;
}

// Total elastic energy sum_t V_t Psi(F_t) (double accumulation).
[[nodiscard]] double elasticEnergy(const TetMesh& mesh, std::span<const TetRest> rest,
                                   std::span<const Vec3> x, const Material& mat);
[[nodiscard]] double elasticEnergy(const TetMesh& mesh, std::span<const TetRest> rest,
                                   std::span<const Vec3d> x, const Material& mat);

// Energy gradient dE/dx (= minus the elastic forces), written into grad (N entries). Returns E.
double elasticEnergyGradient(const TetMesh& mesh, std::span<const TetRest> rest,
                             std::span<const Vec3> x, const Material& mat, std::span<Vec3> grad);
double elasticEnergyGradient(const TetMesh& mesh, std::span<const TetRest> rest,
                             std::span<const Vec3d> x, const Material& mat, std::span<Vec3d> grad);

// Rest stiffness product out = K u, K the SNH Hessian at the rest shape (= linear elasticity:
// dP = mu (dF + dF^T) + lambda_L tr(dF) I). Anchored vertices are not excluded here.
void restStiffnessProduct(const TetMesh& mesh, std::span<const TetRest> rest, const Material& mat,
                          std::span<const Vec3d> u, std::span<Vec3d> out);

// Solves (K + shift M) y = f at the rest shape for the non-anchored vertices (anchored rows and
// columns removed) with block-Jacobi PCG; masses are only read when shift != 0. A free body's K
// is singular (rigid modes): use a small shift. Returns the final relative residual.
double solveRestStiffness(const TetMesh& mesh, std::span<const TetRest> rest, const Material& mat,
                          std::span<const Vec3d> f, std::span<Vec3d> y, double relTolerance = 1e-9,
                          uint32_t maxIterations = 50000, double shift = 0.0, std::span<const float> masses = {});

} // namespace cynsb
