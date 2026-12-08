// Copyright (c) 2026 CyNSB Contributors
// SPDX-License-Identifier: MIT

#include <ostream>
#include "cynsb/core/neo_hookean.hpp"
#include "cynsb/core/tet_mesh.hpp"
#include "cynsb/core/visual_mesh.hpp"

#include <doctest/doctest.h>


#include <cmath>
#include <map>
#include <numbers>

using namespace cynsb;

namespace {

double surfaceVolume(const TetMesh& m) {
    double v = 0.0;
    for (const auto& f : m.surface) {
        v += dot(Vec3d(m.restPositions[f[0]]), cross(Vec3d(m.restPositions[f[1]]), Vec3d(m.restPositions[f[2]]))) / 6.0;
    }
    return v;
}

bool watertight(const std::vector<std::array<uint32_t, 3>>& tris) {
    std::map<std::pair<uint32_t, uint32_t>, int> edges;
    for (const auto& f : tris) {
        for (int k = 0; k < 3; ++k) {
            const uint32_t a = f[k], b = f[(k + 1) % 3];
            edges[{a, b}] += 1;
        }
    }
    for (const auto& [e, c] : edges) {
        if (c != 1 || edges.count({e.second, e.first}) == 0 || edges.at({e.second, e.first}) != 1) {
            return false;
        }
    }
    return true;
}

} // namespace

TEST_CASE("Procedural tet meshes: orientation, volume, closed outward surface, anchors") {
    const double pi = std::numbers::pi;
    struct Case {
        ShapeKind kind;
        double expectedVolume;
        double tolerance;
    };
    const Case cases[] = {
        {ShapeKind::Ball, 4.0 / 3.0 * pi * 0.1 * 0.1 * 0.1, 0.08},
        {ShapeKind::Beam, 1.0 * 0.1 * 0.1, 1e-4},
        {ShapeKind::Tire, 2.0 * pi * 0.3 * pi * (0.1 * 0.1 - 0.065 * 0.065), 0.08},
    };
    for (const Case& c : cases) {
        const TetMesh mesh = makeShapeMesh(c.kind);
        INFO(shapeKindName(c.kind));
        REQUIRE(mesh.vertexCount() > 0u);
        for (const auto& t : mesh.tets) {
            CHECK(tetSignedVolume(mesh.restPositions, t) > 0.0f);
        }
        const double vol = meshVolume(mesh, mesh.restPositions);
        MESSAGE(shapeKindName(c.kind) << ": " << mesh.vertexCount() << " vertices, " << mesh.tetCount() << " tets, "
                                      << mesh.surface.size() << " surface tris, volume " << vol);
        CHECK(std::fabs(vol - c.expectedVolume) <= c.tolerance * c.expectedVolume);
        CHECK(watertight(mesh.surface));
        CHECK(std::fabs(surfaceVolume(mesh) - vol) <= 1e-4 * vol); // outward winding
        const auto masses = lumpedMasses(mesh, 1000.0f);
        double m = 0.0;
        for (float x : masses) m += x;
        CHECK(std::fabs(m - 1000.0 * vol) <= 1e-4 * m);
    }
    CHECK_FALSE(makeShapeMesh(ShapeKind::Ball).hasAnchors());
    const TetMesh beam = makeBeamMesh();
    uint32_t anchors = 0;
    for (uint8_t a : beam.anchored) anchors += a;
    CHECK(anchors == (beam.restPositions.size() / 17u)); // 4 x 4 grid on the clamped face of a 16-cell beam
    CHECK(makeShapeMesh(ShapeKind::Tire).hasAnchors());
}

TEST_CASE("Rotation extraction recovers a rotation from a stretched rotated matrix") {
    cynnl::Rng rng(9);
    for (int t = 0; t < 50; ++t) {
        const Quat r = Quat::fromAxisAngle({rng.nextUniform(-1, 1), rng.nextUniform(-1, 1), rng.nextUniform(-1, 1)},
                                           rng.nextUniform(-3.0f, 3.0f));
        const Mat3 s = Mat3::diag(rng.nextUniform(0.5f, 1.5f), rng.nextUniform(0.5f, 1.5f), rng.nextUniform(0.5f, 1.5f));
        Quat q{};
        extractRotation(r.toMat3() * s, q, 64);
        const Mat3 diff = q.toMat3() - r.toMat3();
        CHECK(frobeniusSq(diff) < 1e-6f);
        const Quat back = quatFromMat3(r.toMat3());
        CHECK(frobeniusSq(back.toMat3() - r.toMat3()) < 1e-8f);
    }
}
