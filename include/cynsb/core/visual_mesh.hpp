// Copyright (c) 2026 CyNSB Contributors
// SPDX-License-Identifier: MIT
//
// High-resolution visual meshes (10k - 50k vertices) driven by the reduced state.
//
//   * makeVisualMesh(): procedural watertight render surface of a built-in shape, obtained by
//     midpoint subdivision of the tet-mesh surface projected onto the analytic shape (sphere,
//     torus) - any engine mesh can be used instead.
//   * EmbeddedVisualMesh: embeds every visual vertex in a tet (barycentric weights), bakes the
//     visual basis B_vis = sum_j w_j B_{t_j} (Nv x 3 x d) and the vertex -> triangle adjacency
//     (CSR) used to recompute normals. The residual decoder is evaluated on the simulation
//     vertices (where it is trained; zero on anchored ones) and interpolated with the same
//     embedding: its cost does not grow with the render resolution. The CPU reconstruct() is the
//     reference of the GPU kernels (cynsb_residual / cynsb_reconstruct / cynsb_normals.slang).

#pragma once

#include "cynsb/core/decoder.hpp"
#include "cynsb/core/model.hpp"

#include <array>
#include <memory>
#include <span>
#include <vector>

namespace cynsb {

struct VisualMesh {
    std::vector<Vec3> positions;                 // rest positions, same frame as mesh.restPositions
    std::vector<std::array<uint32_t, 3>> triangles;

    [[nodiscard]] uint32_t vertexCount() const noexcept { return static_cast<uint32_t>(positions.size()); }
};

// Subdivides the tet surface of `model` until at least targetVertices vertices.
[[nodiscard]] VisualMesh makeVisualMesh(const NsbModel& model, uint32_t targetVertices);

struct TetEmbedding {
    uint32_t tet = 0;
    float weights[4] = {1.0f, 0.0f, 0.0f, 0.0f}; // barycentric (may be slightly < 0 outside)
};

class EmbeddedVisualMesh {
public:
    EmbeddedVisualMesh() = default;

    [[nodiscard]] static Result<EmbeddedVisualMesh> create(std::shared_ptr<const NsbModel> model, VisualMesh mesh);

    [[nodiscard]] const VisualMesh& mesh() const noexcept { return mesh_; }
    [[nodiscard]] const NsbModel& model() const noexcept { return *model_; }
    [[nodiscard]] std::span<const TetEmbedding> embedding() const noexcept { return embedding_; }
    // Nv x 3 x d, element (v, axis, k) at (v * 3 + axis) * d + k.
    [[nodiscard]] std::span<const float> visualBasis() const noexcept { return basis_; }
    // Body-frame rest positions Xbar_v (= position - restCom).
    [[nodiscard]] std::span<const Vec3> restLocal() const noexcept { return restLocal_; }
    // CSR vertex -> incident triangles.
    [[nodiscard]] std::span<const uint32_t> adjacencyOffsets() const noexcept { return adjOffsets_; }
    [[nodiscard]] std::span<const uint32_t> adjacencyTriangles() const noexcept { return adjTriangles_; }

    // CPU reference: world positions and normals of every visual vertex.
    [[nodiscard]] Status reconstruct(SubspaceDecoder& decoder, const BodyTransform& xf, std::span<const float> q,
                                     std::span<Vec3> positions, std::span<Vec3> normals, bool withResidual = true) const;

    // Normals from positions with the CSR adjacency (same algorithm as the GPU kernel).
    void computeNormals(std::span<const Vec3> positions, std::span<Vec3> normals) const;

private:
    std::shared_ptr<const NsbModel> model_;
    VisualMesh mesh_;
    std::vector<TetEmbedding> embedding_;
    std::vector<float> basis_;
    std::vector<Vec3> restLocal_;
    std::vector<uint32_t> adjOffsets_;
    std::vector<uint32_t> adjTriangles_;
    mutable std::vector<Vec3> scratch_;
};

} // namespace cynsb
