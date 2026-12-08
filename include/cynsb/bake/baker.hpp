// Copyright (c) 2026 CyNSB Contributors
// SPDX-License-Identifier: MIT
//
// cynsb::bake - from the reference FEM to a .cynsb model:
//   1. simulate      : Stable Neo-Hookean implicit-Euler FEM trajectories of the shape's scenarios.
//   2. body frame    : per snapshot, centre of mass + best-fit rotation (free bodies), local
//                      displacements u = R^T (x - c) - Xbar.
//   3. subspace      : mass-weighted PCA of u (rigid modes projected out), reduced rest stiffness
//                      B^T K B by finite differences of the FEM forces, modal rotation.
//   4. decoder       : CyNNL residual r(qhat, Xhat) trained on u - B q (CPU or GPU backend).
//   5. energy        : CyNNL energy N(qhat) trained by Sobolev (directional-derivative) matching of
//                      the exact reduced FEM forces of the decoded shapes -> conservative forces.
//   6. damping / stats, then the NsbModel is ready to save (.cynsb).

#pragma once

#include "cynsb/bake/scenarios.hpp"
#include "cynsb/core/fem_solver.hpp"
#include "cynsb/core/model.hpp"
#include "cynsb/core/stepper.hpp"

#include <functional>
#include <memory>
#include <string>
#include <vector>

namespace cynsb::bake {

enum class BakeBackend : uint32_t { Auto = 0, Cpu = 1, Gpu = 2 };

[[nodiscard]] const char* bakeBackendName(BakeBackend b) noexcept;

struct BakeConfig {
    ShapeKind shape = ShapeKind::Ball;
    uint32_t latentDim = 16;
    uint32_t trajectories = 8;
    uint32_t frames = 300;
    float frameDt = 1.0f / 60.0f;
    uint32_t femSubsteps = 8;
    uint32_t snapshotStride = 1;        // keep one frame out of snapshotStride
    bool overrideMaterial = false;
    Material material{};                // used when overrideMaterial
    const TetMesh* customMesh = nullptr; // optional mesh replacing the shape's default

    bool trainDecoder = true;
    uint32_t decoderSteps = 2500;
    uint32_t decoderBatch = 4096;
    uint32_t decoderWidth = 64;
    uint32_t decoderLayers = 3;

    bool trainEnergy = true;
    float energyFarField = 2.0f;         // far-field energy samples: gaussian q with this many sigmas per mode
    float energyAcceptRatio = 0.9f;      // keep the energy network only if it reduces the force error below this ratio
    bool calibrateRestitution = true;    // fit the contact restitution of the reduced model on FEM rollouts
    bool rolloutGate = true;             // also require the energy network to improve reduced rollouts vs the FEM
    float rolloutAcceptRatio = 0.95f;    // ... mean RMS error with energy < ratio x mean RMS error without
    uint32_t rolloutGateTrajectories = 4; // training trajectories replayed by the rollout gate
    bool condenseStiffness = true;       // statically condensed K_eff = (B^T M K^-1 M B)^-1 (else B^T K B)
    uint32_t energySteps = 2500;
    uint32_t energyPairs = 256;          // directional-derivative pairs per step
    uint32_t energySamples = 2048;       // states where the exact reduced force is evaluated
    float energyJitter = 0.15f;          // jitter (in qScale units) added to snapshot states
    float sobolevEpsilon = 0.05f;        // central-difference step in normalized units
    uint32_t energyWidth = 64;
    uint32_t energyLayers = 2;

    // Extra Rayleigh damping of the reduced model. With matchFemDissipation the stiffness-proportional
    // part also receives the numerical dissipation of the implicit-Euler FEM (beta_eff = h_fem: implicit
    // Euler damps a mode of pulsation w at rate ~ w^2 h / 2), so reduced rollouts lose energy like the
    // ground truth instead of ringing longer.
    ReducedDamping damping{0.0f, 0.0f};
    bool matchFemDissipation = true;
    BakeBackend backend = BakeBackend::Auto;
    uint64_t seed = 42;
    std::function<void(const std::string&)> log; // optional progress messages
};

// One FEM trajectory: frames x N world positions (after each step), plus per-frame body frame.
struct FemTrajectory {
    Scenario scenario;
    uint32_t vertexCount = 0;
    std::vector<Vec3> positions;      // frames * N
    std::vector<Vec3> com;            // frames
    std::vector<Quat> rotation;       // frames (identity for anchored bodies)
    std::vector<double> volume;       // frames
    double restVolume = 0.0;
    double femSeconds = 0.0;          // wall time of the FEM
    [[nodiscard]] std::span<const Vec3> frame(uint32_t f) const noexcept {
        return std::span<const Vec3>(positions).subspan(static_cast<size_t>(f) * vertexCount, vertexCount);
    }
};

struct BakeTimings {
    double femSeconds = 0.0;
    double pcaSeconds = 0.0;
    double decoderSeconds = 0.0;
    double energySeconds = 0.0;
    double totalSeconds = 0.0;
};

struct BakeResult {
    std::shared_ptr<NsbModel> model;
    std::vector<FemTrajectory> trajectories;
    BakeTimings timings;
    BakeBackend backendUsed = BakeBackend::Cpu;
};

[[nodiscard]] FemSolverDesc makeFemDesc(const Material& material, uint32_t substeps);

// Runs one scenario through the reference FEM.
[[nodiscard]] Result<FemTrajectory> simulateFem(const TetMesh& mesh, const FemSolverDesc& fem, const Scenario& sc,
                                                bool freeBody);

// Full bake.
[[nodiscard]] Result<BakeResult> bake(const BakeConfig& cfg);

// True when this build can train on the GPU and a Vulkan device is available.
[[nodiscard]] bool gpuBackendAvailable();

// --- Evaluation: replays a scenario with the reduced runtime and compares to the FEM. ---------
struct RolloutComparison {
    std::vector<float> rmsErrorMm;   // per frame, vertex RMS error (mm)
    float meanRmsMm = 0.0f;
    float maxRmsMm = 0.0f;
    float finalComErrorMm = 0.0f;
    float minVolumeRatio = 1.0f;     // reduced volume / rest volume (min over frames)
    float maxVolumeRatio = 1.0f;
    float femMinVolumeRatio = 1.0f;
    double reducedSecondsPerStep = 0.0;
    double femSecondsPerStep = 0.0;
    bool finite = true;
    uint32_t frames = 0;
    std::vector<Vec3> worstFramePositions; // reduced positions at the frame of max FEM compression
    uint32_t worstFrame = 0;
};

[[nodiscard]] Result<RolloutComparison> compareRollout(std::shared_ptr<const NsbModel> model,
                                                       const FemTrajectory& reference,
                                                       const StepperDesc& stepper = {}, bool withResidual = true);

// Decoder projection error of the FEM frames (project u on the basis, decode, compare), in mm.
struct ProjectionError {
    float rmsLinearMm = 0.0f;
    float rmsFullMm = 0.0f;
    float maxFullMm = 0.0f;
};
[[nodiscard]] Result<ProjectionError> projectionError(std::shared_ptr<const NsbModel> model,
                                                      std::span<const FemTrajectory> trajectories);

} // namespace cynsb::bake
