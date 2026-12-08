// Copyright (c) 2026 CyNSB Contributors
// SPDX-License-Identifier: MIT
//
// NsbModel: everything a baked soft body needs at run time (the content of a .cynsb file).
//
// Kinematics (body frame = rest centre of mass, Y up):
//     x_i(q) = c + R ( Xbar_i + u_i(q) ),   Xbar_i = X_i - restCom
//     u_i(q) = B_i q + r(qhat, Xhat_i) * residualScale        (SubspaceDecoder)
// with B (N x 3 x d) mass-orthonormal (sum_i m_i B_i^T B_i = I), mass-orthogonal to the six rigid
// modes for free bodies, and rotated so that the rest stiffness B^T K B = diag(omega2): the reduced
// coordinates q are modal coordinates of the PCA subspace. r is the CyNNL residual network
// (Composite encoding: Identity(qhat) + Frequency(Xhat)) that captures what a linear basis cannot
// (large local rotations, volume preservation when twisting).
//
// Dynamics (NeuralDynamicsStepper), per mode k:
//     qddot = -omega2 q - dE_nl/dq - (alpha + beta omega2) qdot + B^T R^T f_ext
//     E_nl(q) = energyScale * (N(qhat) - N(0) - dN/dqhat(0) . qhat),  qhat_k = q_k / qScale_k
// omega2 is the spectrum of the statically condensed stiffness (B^T M K^-1 M B)^-1. N is an optional
// CyNNL MLP (scalar output, smooth activation); its input gradient gives a conservative non-linear
// elastic force, so the reduced system has a true potential energy. Fast contacts rebound with the
// baked restitution contactRestitution.

#pragma once

#include "cynsb/core/fem_solver.hpp"
#include "cynsb/core/math.hpp"
#include "cynsb/core/neo_hookean.hpp"
#include "cynsb/core/tet_mesh.hpp"

#include <cynnl/core/network.hpp>

#include <cstdint>
#include <span>
#include <vector>

namespace cynsb {

inline constexpr uint32_t kMinLatentDim = 4u;
inline constexpr uint32_t kMaxLatentDim = 48u;

enum class BodyMode : uint32_t {
    Free = 0,     // rigid frame (COM + rotation) + deformation, e.g. a ball
    Anchored = 1  // the body frame is the world frame (clamped beam, tire on its rim)
};

struct ReducedDamping {
    float alpha = 0.4f;    // mass-proportional Rayleigh damping (1/s)
    float beta = 2.0e-4f;  // stiffness-proportional Rayleigh damping (s)
};

struct BakeStats {
    float decoderRmsLinearMm = 0.0f;   // RMS vertex error of B q vs FEM (mm), training snapshots
    float decoderRmsFullMm = 0.0f;     // RMS vertex error of B q + residual vs FEM (mm)
    float decoderMaxFullMm = 0.0f;     // max vertex error (mm)
    float energyForceRelError = 0.0f;  // relative RMS error of the reduced elastic force (normalized modes)
    float linearForceRelError = 0.0f;  // same with the linear (condensed) stiffness alone
    float explainedVariance = 0.0f;    // PCA explained variance ratio of the deformation
    uint32_t snapshotCount = 0;
    uint32_t trajectoryCount = 0;
    uint32_t decoderSteps = 0;
    uint32_t energySteps = 0;
    uint32_t backendGpu = 0;           // 1 when the networks were trained on the GPU
};

class NsbModel {
public:
    ShapeKind shape = ShapeKind::Custom;
    BodyMode mode = BodyMode::Free;
    Material material{};
    TetMesh mesh;
    std::vector<float> masses;          // N lumped masses (kg)
    float totalMass = 0.0f;
    Vec3 restCom{};
    Mat3 restInertia;                   // inertia tensor about restCom (body frame)
    uint32_t latentDim = 0;             // d
    std::vector<float> basis;           // N * 3 * d, element (i, axis, k) at (i * 3 + axis) * d + k
    std::vector<float> omega2;          // d modal stiffness (s^-2)
    std::vector<float> qScale;          // d normalization of q for the networks
    std::vector<float> gravityMoments;  // d * 3: (k, axis) = sum_i m_i B_i[axis][k]
    std::vector<uint32_t> contactProxies; // surface vertices used for contacts (sorted)
    ReducedDamping damping{};
    // Poisson restitution of fast contacts (rebound impulse = e x compression impulse). A reduced
    // body integrated with steps longer than its contact time cannot resolve the elastic rebound of
    // its stiff modes; the bake calibrates e on the FEM trajectories.
    float contactRestitution = 0.0f;

    // Residual decoder r(qhat, Xhat) -> 3 (optional)
    bool hasDecoder = false;
    cynnl::CpuNetwork decoder;
    Vec3 positionCenter{};              // Xhat = (X - positionCenter) / positionScale
    float positionScale = 1.0f;
    float residualScale = 0.0f;         // metres per decoder output unit

    // Non-linear elastic energy N(qhat) -> 1 (optional)
    bool hasEnergy = false;
    cynnl::CpuNetwork energy;
    float energyScale = 0.0f;           // joules per network output unit
    float energyAtRest = 0.0f;          // N(0), subtracted at run time
    std::vector<float> energyGradAtRest; // dN/dqhat at 0, subtracted at run time (derived, not stored)

    BakeStats stats{};

    [[nodiscard]] uint32_t vertexCount() const noexcept { return mesh.vertexCount(); }

    // Displacement of vertex i along the linear basis: B_i q (body frame).
    [[nodiscard]] Vec3 linearDisplacement(uint32_t i, std::span<const float> q) const noexcept;
    // B_i^T v (d values written to out) - projects a body-frame vector at vertex i to modal space.
    void projectVertexVector(uint32_t i, const Vec3& v, std::span<float> out, float scale = 1.0f) const noexcept;
    // Accumulates B_i^T v * scale into out.
    void accumulateVertexVector(uint32_t i, const Vec3& v, std::span<float> out, float scale = 1.0f) const noexcept;
    // Body-frame rest position Xbar_i = X_i - restCom.
    [[nodiscard]] Vec3 restLocal(uint32_t i) const noexcept { return mesh.restPositions[i] - restCom; }
    // Normalized network position Xhat_i of a body-frame rest point.
    [[nodiscard]] Vec3 normalizedPosition(const Vec3& restWorld) const noexcept {
        return (restWorld - positionCenter) * (1.0f / positionScale);
    }

    // Checks dimensions and finiteness of every array and network. Ok for a usable model.
    [[nodiscard]] Status validate() const;
    // Recomputes masses, totalMass, restCom, restInertia, contactProxies from mesh + material.
    void computeMassProperties();
    // Recomputes energyAtRest = N(0) and energyGradAtRest (call after replacing the energy network).
    // The learned energy is E_nl = s (N(qhat) - N(0) - dN/dqhat(0) . qhat): the rest shape stays an
    // exact equilibrium whatever the training error.
    void refreshEnergyAtRest();
    // Recomputes energyGradAtRest only (energyAtRest comes from the file).
    void refreshEnergyGradientAtRest();
};

// CyNNL network configurations used by the bake (and checked at load).
[[nodiscard]] cynnl::NetworkConfig makeDecoderNetworkConfig(uint32_t latentDim, uint32_t hiddenWidth = 64,
                                                            uint32_t hiddenLayers = 3, uint64_t seed = 1234);
[[nodiscard]] cynnl::NetworkConfig makeEnergyNetworkConfig(uint32_t latentDim, uint32_t hiddenWidth = 64,
                                                           uint32_t hiddenLayers = 2, uint64_t seed = 4321);

} // namespace cynsb
