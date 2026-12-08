// Copyright (c) 2026 CyNSB Contributors
// SPDX-License-Identifier: MIT
//
// Reference implicit-Euler Stable Neo-Hookean FEM: rest stability, ball impact (bounce, volume
// conservation, no energy creation), clamped beam sag, tire crush volume.

#include <ostream>
#include "cynsb/bake/scenarios.hpp"
#include "cynsb/core/fem_solver.hpp"

#include <doctest/doctest.h>


#include <algorithm>
#include <cmath>

using namespace cynsb;

TEST_CASE("FEM: a body at rest without gravity stays at rest") {
    FemSolverDesc d;
    d.material = defaultMaterial(ShapeKind::Ball);
    d.gravity = {};
    auto s = FemSolver::create(makeBallMesh(), d);
    REQUIRE(s.ok());
    FemSolver& fem = s.value();
    for (int f = 0; f < 60; ++f) fem.step(1.0f / 60.0f);
    float maxDisp = 0.0f;
    for (uint32_t i = 0; i < fem.mesh().vertexCount(); ++i) {
        maxDisp = std::max(maxDisp, length(fem.positions()[i] - fem.mesh().restPositions[i]));
    }
    MESSAGE("max drift at rest: " << maxDisp << " m");
    CHECK(maxDisp < 1e-4f);
}

TEST_CASE("FEM: rubber ball impact squashes, conserves volume, rebounds without creating energy") {
    FemSolverDesc d;
    d.material = defaultMaterial(ShapeKind::Ball);
    d.substeps = 24;
    auto s = FemSolver::create(makeBallMesh(), d);
    REQUIRE(s.ok());
    FemSolver& fem = s.value();
    fem.reset({0.0f, 1.1f, 0.0f});
    fem.colliders().push_back(Collider::plane({0.0f, 1.0f, 0.0f}, 0.0f, 0.6f));
    const double e0 = fem.energy().total();
    const double v0 = fem.volume();
    double minVol = v0, maxVol = v0;
    float minHeight = 1e9f, maxAfterImpact = -1e9f;
    float prevVy = 0.0f;
    int bounces = 0;
    bool impacted = false;
    double maxEnergy = e0;
    for (int f = 0; f < 300; ++f) {
        fem.step(1.0f / 60.0f);
        const double v = fem.volume();
        minVol = std::min(minVol, v);
        maxVol = std::max(maxVol, v);
        const Vec3 c = fem.centerOfMass();
        REQUIRE(std::isfinite(c.y));
        float vy = 0.0f;
        for (uint32_t i = 0; i < fem.mesh().vertexCount(); ++i) vy += fem.velocities()[i].y * fem.masses()[i];
        vy /= fem.totalMass();
        if (prevVy < -0.05f && vy > 0.05f) ++bounces;
        prevVy = vy;
        if (c.y < 0.12f) impacted = true;
        if (impacted) maxAfterImpact = std::max(maxAfterImpact, c.y);
        minHeight = std::min(minHeight, c.y);
        maxEnergy = std::max(maxEnergy, fem.energy().total());
    }
    MESSAGE("volume ratio [" << minVol / v0 << ", " << maxVol / v0 << "], bounces " << bounces << ", min COM "
                             << minHeight << ", rebound " << maxAfterImpact << ", energy max/initial " << maxEnergy / e0);
    CHECK(bounces >= 2);
    CHECK(minHeight < 0.095f);           // visibly squashed (radius 0.1)
    CHECK(maxAfterImpact > 0.25f);       // real rebound
    CHECK(minVol / v0 > 0.93);           // nu = 0.45: nearly incompressible
    CHECK(maxVol / v0 < 1.03);
    CHECK(maxEnergy <= e0 * 1.01);       // the integrator never creates energy
}

TEST_CASE("FEM: clamped beam sags under gravity without moving its clamp") {
    FemSolverDesc d;
    d.material = defaultMaterial(ShapeKind::Beam);
    auto s = FemSolver::create(makeBeamMesh(), d);
    REQUIRE(s.ok());
    FemSolver& fem = s.value();
    for (int f = 0; f < 240; ++f) fem.step(1.0f / 60.0f);
    float tipY = 0.0f, clampMove = 0.0f;
    uint32_t tipCount = 0;
    for (uint32_t i = 0; i < fem.mesh().vertexCount(); ++i) {
        if (fem.mesh().anchored[i]) clampMove = std::max(clampMove, length(fem.positions()[i] - fem.mesh().restPositions[i]));
        if (fem.mesh().restPositions[i].x > 0.999f) {
            tipY += fem.positions()[i].y;
            ++tipCount;
        }
    }
    tipY /= static_cast<float>(tipCount);
    MESSAGE("tip sag " << -tipY << " m");
    CHECK(clampMove == 0.0f);
    CHECK(tipY < -0.05f);
    CHECK(tipY > -0.35f);
}

TEST_CASE("FEM: tire crushed by a rising plate keeps its volume") {
    FemSolverDesc d;
    d.material = defaultMaterial(ShapeKind::Tire);
    const TetMesh mesh = makeTireMesh();
    auto s = FemSolver::create(mesh, d);
    REQUIRE(s.ok());
    FemSolver& fem = s.value();
    const auto scenarios = bake::makeScenarios(ShapeKind::Tire, mesh, 1, 240, 1);
    std::vector<VertexForce> forces;
    const double v0 = fem.volume();
    double minVol = v0, maxVol = v0;
    float maxCrush = 0.0f;
    const float bottom = computeAabb(mesh.restPositions).lo.y;
    for (uint32_t f = 0; f < 240; ++f) {
        bake::scenarioFrame(scenarios[0], f, fem.positions(), fem.colliders(), forces);
        fem.step(1.0f / 60.0f);
        const double v = fem.volume();
        minVol = std::min(minVol, v);
        maxVol = std::max(maxVol, v);
        maxCrush = std::max(maxCrush, computeAabb(fem.positions()).lo.y - bottom);
    }
    MESSAGE("tire crush " << maxCrush * 1000.0f << " mm, volume ratio [" << minVol / v0 << ", " << maxVol / v0 << "]");
    CHECK(maxCrush > 0.03f);
    CHECK(minVol / v0 > 0.95);
    CHECK(maxVol / v0 < 1.03);
}
