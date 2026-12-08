// Copyright (c) 2026 CyNSB Contributors
// SPDX-License-Identifier: MIT
//
// Training / evaluation scenarios: deterministic recipes replayed identically by the reference
// FEM (to produce training trajectories) and by the reduced runtime (to measure the error).
//   * Ball : drops from various heights / speeds / spins onto a ground plane (+ obstacles).
//   * Beam : clamped bar sagging under gravity, tip loads (bending), torsion couples.
//   * Tire : tire clamped on its rim, a ground plate rising to crush it under load, side loads.

#pragma once

#include "cynsb/core/colliders.hpp"
#include "cynsb/core/decoder.hpp"
#include "cynsb/core/stepper.hpp"
#include "cynsb/core/tet_mesh.hpp"

#include <string>
#include <utility>
#include <vector>

namespace cynsb::bake {

// Force on a set of vertices, total force split evenly, active for t in [tStart, tEnd).
struct ForceProgram {
    std::vector<uint32_t> vertices;
    Vec3 totalForce{};
    // Optional torsion: each vertex also gets torque-producing force omega_axis x (x - axisPoint)
    // scaled so the couple equals `torque` (N m) about `axis` through `axisPoint`.
    Vec3 axis{1.0f, 0.0f, 0.0f};
    Vec3 axisPoint{};
    float torque = 0.0f;
    float tStart = 0.0f;
    float tEnd = 0.0f;
};

// Piecewise-linear motion of a plane collider's offset: keys (time, offset), held after the last.
struct PlaneProgram {
    uint32_t collider = 0;
    std::vector<std::pair<float, float>> keys;
};

struct Scenario {
    std::string name;
    Vec3 translation{};      // rest mesh moved by translation, rotated about its rest COM
    Quat rotation{};
    Vec3 linearVelocity{};
    Vec3 angularVelocity{};
    std::vector<Collider> colliders;
    std::vector<ForceProgram> forces;
    std::vector<PlaneProgram> planes;
    uint32_t frames = 300;
    float frameDt = 1.0f / 60.0f;
};

// count deterministic scenarios of the given shape (mesh = the shape's tet mesh).
[[nodiscard]] std::vector<Scenario> makeScenarios(ShapeKind shape, const TetMesh& mesh, uint32_t count,
                                                  uint32_t frames, uint64_t seed);

// Colliders and vertex forces of frame `frame` (time = frame * frameDt). `colliders` is updated
// in place (positions + velocities of moving planes); `forces` is overwritten. `positions` are
// the current vertex positions (needed by torsion couples).
void scenarioFrame(const Scenario& sc, uint32_t frame, std::span<const Vec3> positions,
                   std::vector<Collider>& colliders, std::vector<VertexForce>& forces);

} // namespace cynsb::bake
