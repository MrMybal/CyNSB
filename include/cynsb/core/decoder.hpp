// Copyright (c) 2026 CyNSB Contributors
// SPDX-License-Identifier: MIT
//
// SubspaceDecoder: CPU reconstruction q -> displacements / positions.
//     u_i(q) = B_i q + residualScale * r(q / qScale, (X_i - positionCenter) / positionScale)
// The linear part costs 3 d FMAs per vertex (contacts, AABB, gameplay queries); the residual
// runs the CyNNL network over the requested points (one sample per point) with a caller-owned
// workspace (no allocation after create()). One decoder per thread.

#pragma once

#include "cynsb/core/model.hpp"

#include <memory>
#include <span>
#include <vector>

namespace cynsb {

// World placement of a body: x_world = position + R(rotation) * x_body (body origin = rest COM).
struct BodyTransform {
    Vec3 position{};
    Quat rotation{};
};

class SubspaceDecoder {
public:
    SubspaceDecoder() = default;

    [[nodiscard]] static Result<SubspaceDecoder> create(std::shared_ptr<const NsbModel> model, uint32_t maxBatch = 2048);

    [[nodiscard]] const NsbModel& model() const noexcept { return *model_; }

    // Body-frame displacements of every simulation vertex (N values).
    [[nodiscard]] Status decodeDisplacements(std::span<const float> q, std::span<Vec3> u, bool withResidual = true);

    // Body-frame displacements of arbitrary points given by their rest position (world rest
    // frame, i.e. same frame as mesh.restPositions) and their linear displacement (already
    // computed by the caller, e.g. from an embedded visual basis). Adds the residual in place.
    [[nodiscard]] Status addResidual(std::span<const float> q, std::span<const Vec3> restPoints, std::span<Vec3> u);

    // World positions of every simulation vertex.
    [[nodiscard]] Status reconstruct(const BodyTransform& xf, std::span<const float> q, std::span<Vec3> out,
                                     bool withResidual = true);

private:
    std::shared_ptr<const NsbModel> model_;
    cynnl::CpuInferWorkspace ws_;
    std::vector<float> in_;
    std::vector<float> out_;
    std::vector<Vec3> u_;
    uint32_t maxBatch_ = 0;
};

} // namespace cynsb
