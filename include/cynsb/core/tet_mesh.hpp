// Copyright (c) 2026 CyNSB Contributors
// SPDX-License-Identifier: MIT
//
// Tetrahedral meshes and the three built-in procedural shapes (zero external asset):
//   * Ball  : elastic sphere (cube grid mapped onto the ball, Freudenthal 6-tet split), free body.
//   * Beam  : flexible bar (box grid), clamped at x = 0 (anchored vertices).
//   * Tire  : hollow torus (tube annulus), its rim (the vertices facing the axle) anchored.
//
// Units: metres, kilograms, seconds. Frame: Y up. All tetrahedra are positively oriented
// (det[x1-x0, x2-x0, x3-x0] > 0). The surface is the set of faces owned by exactly one tet,
// wound counter-clockwise seen from outside (outward normals).

#pragma once

#include "cynsb/core/math.hpp"

#include <array>
#include <cstdint>
#include <span>
#include <string_view>
#include <vector>

namespace cynsb {

enum class ShapeKind : uint32_t {
    Ball = 0,
    Beam = 1,
    Tire = 2,
    Custom = 3
};

[[nodiscard]] constexpr std::string_view shapeKindName(ShapeKind k) noexcept {
    switch (k) {
    case ShapeKind::Ball: return "ball";
    case ShapeKind::Beam: return "beam";
    case ShapeKind::Tire: return "tire";
    case ShapeKind::Custom: return "custom";
    }
    return "unknown";
}

struct TetMesh {
    std::vector<Vec3> restPositions;              // N vertices
    std::vector<std::array<uint32_t, 4>> tets;    // T tetrahedra (positively oriented)
    std::vector<std::array<uint32_t, 3>> surface; // S boundary triangles (outward winding)
    std::vector<uint8_t> anchored;                // N flags: 1 = fixed in the body frame (clamp/rim)

    [[nodiscard]] uint32_t vertexCount() const noexcept { return static_cast<uint32_t>(restPositions.size()); }
    [[nodiscard]] uint32_t tetCount() const noexcept { return static_cast<uint32_t>(tets.size()); }
    [[nodiscard]] bool hasAnchors() const noexcept;
};

struct BallMeshDesc {
    float radius = 0.1f;
    uint32_t cellsPerAxis = 6; // cube grid resolution before the cube -> ball mapping
};

struct BeamMeshDesc {
    float length = 1.0f;       // along +X, clamped at x = 0
    float width = 0.1f;        // along Z
    float height = 0.1f;       // along Y
    uint32_t cellsX = 16;
    uint32_t cellsY = 3;
    uint32_t cellsZ = 3;
};

struct TireMeshDesc {
    float majorRadius = 0.3f;      // axle -> tube centre (axle along Z)
    float tubeOuterRadius = 0.1f;  // outer radius of the tube
    float tubeInnerRadius = 0.065f;// hollow core
    uint32_t segmentsMajor = 24;   // around the axle
    uint32_t segmentsTube = 12;    // around the tube
    uint32_t layers = 2;           // cells across the tube wall
    float rimAngle = 0.55f;        // radians around the inner-most tube point that are anchored
};

[[nodiscard]] TetMesh makeBallMesh(const BallMeshDesc& desc = {});
[[nodiscard]] TetMesh makeBeamMesh(const BeamMeshDesc& desc = {});
[[nodiscard]] TetMesh makeTireMesh(const TireMeshDesc& desc = {});

// Default mesh of a built-in shape (Ball, Beam or Tire).
[[nodiscard]] TetMesh makeShapeMesh(ShapeKind kind);

// Signed volume of tet t (positive for a valid orientation) at the given positions.
[[nodiscard]] float tetSignedVolume(std::span<const Vec3> x, const std::array<uint32_t, 4>& t) noexcept;

// Sum of the signed tet volumes.
[[nodiscard]] double meshVolume(const TetMesh& mesh, std::span<const Vec3> x) noexcept;

// Rebuilds mesh.surface from mesh.tets (faces referenced once, outward winding).
void extractSurface(TetMesh& mesh);

// Makes every tet positively oriented (swaps two vertices of inverted ones). Returns the number
// of degenerate tets (|volume| <= eps) left in the mesh.
uint32_t orientTets(TetMesh& mesh, float eps = 0.0f);

// Lumped vertex masses: each tet gives density * volume / 4 to each of its vertices.
[[nodiscard]] std::vector<float> lumpedMasses(const TetMesh& mesh, float density);

// Indices of the vertices referenced by the surface (sorted, unique).
[[nodiscard]] std::vector<uint32_t> surfaceVertices(const TetMesh& mesh);

// Area-weighted vertex normals of the surface at the given positions (zero for interior vertices).
void computeSurfaceNormals(const TetMesh& mesh, std::span<const Vec3> x, std::span<Vec3> normals);

// Axis-aligned bounds of the given points.
struct Aabb {
    Vec3 lo{0.0f, 0.0f, 0.0f};
    Vec3 hi{0.0f, 0.0f, 0.0f};
};
[[nodiscard]] Aabb computeAabb(std::span<const Vec3> x) noexcept;

} // namespace cynsb
