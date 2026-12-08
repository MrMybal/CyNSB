// Copyright (c) 2026 CyNSB Contributors
// SPDX-License-Identifier: MIT

#include "cynsb/core/decoder.hpp"

#include <algorithm>

namespace cynsb {

Result<SubspaceDecoder> SubspaceDecoder::create(std::shared_ptr<const NsbModel> model, uint32_t maxBatch) {
    if (!model) {
        return Status::error(StatusCode::InvalidArgument, "SubspaceDecoder: null model");
    }
    if (Status st = model->validate(); !st.ok()) {
        return st;
    }
    SubspaceDecoder dec;
    dec.maxBatch_ = std::max<uint32_t>(1u, maxBatch);
    if (model->hasDecoder) {
        auto ws = cynnl::CpuInferWorkspace::create(model->decoder, dec.maxBatch_);
        if (!ws.ok()) {
            return ws.status();
        }
        dec.ws_ = std::move(ws).value();
        dec.in_.resize(static_cast<size_t>(dec.maxBatch_) * (model->latentDim + 3u));
        dec.out_.resize(static_cast<size_t>(dec.maxBatch_) * 3u);
    }
    dec.u_.resize(model->vertexCount());
    dec.model_ = std::move(model);
    return dec;
}

Status SubspaceDecoder::addResidual(std::span<const float> q, std::span<const Vec3> restPoints, std::span<Vec3> u) {
    const NsbModel& m = *model_;
    if (!m.hasDecoder || m.residualScale == 0.0f) {
        return Status::success();
    }
    const uint32_t d = m.latentDim;
    const uint32_t stride = d + 3u;
    const size_t count = std::min(restPoints.size(), u.size());
    float qhat[kMaxLatentDim];
    for (uint32_t k = 0; k < d; ++k) {
        qhat[k] = q[k] / m.qScale[k];
    }
    for (size_t first = 0; first < count; first += maxBatch_) {
        const uint32_t n = static_cast<uint32_t>(std::min<size_t>(maxBatch_, count - first));
        for (uint32_t s = 0; s < n; ++s) {
            float* row = in_.data() + static_cast<size_t>(s) * stride;
            std::copy(qhat, qhat + d, row);
            const Vec3 p = m.normalizedPosition(restPoints[first + s]);
            row[d] = p.x;
            row[d + 1u] = p.y;
            row[d + 2u] = p.z;
        }
        Status st = m.decoder.infer(std::span<const float>(in_.data(), static_cast<size_t>(n) * stride),
                                    std::span<float>(out_.data(), static_cast<size_t>(n) * 3u), n, ws_, true);
        if (!st.ok()) {
            return st;
        }
        for (uint32_t s = 0; s < n; ++s) {
            const float* o = out_.data() + static_cast<size_t>(s) * 3u;
            u[first + s] += Vec3{o[0], o[1], o[2]} * m.residualScale;
        }
    }
    return Status::success();
}

Status SubspaceDecoder::decodeDisplacements(std::span<const float> q, std::span<Vec3> u, bool withResidual) {
    const NsbModel& m = *model_;
    const uint32_t n = m.vertexCount();
    if (q.size() < m.latentDim || u.size() < n) {
        return Status::error(StatusCode::InvalidArgument, "SubspaceDecoder: span too small");
    }
    for (uint32_t i = 0; i < n; ++i) {
        u[i] = m.mesh.anchored[i] != 0u ? Vec3{} : m.linearDisplacement(i, q);
    }
    if (withResidual && m.hasDecoder) {
        // Residual on non-anchored vertices only (anchors stay exactly clamped).
        std::fill(u_.begin(), u_.end(), Vec3{});
        Status st = addResidual(q, m.mesh.restPositions, u_);
        if (!st.ok()) {
            return st;
        }
        for (uint32_t i = 0; i < n; ++i) {
            if (m.mesh.anchored[i] == 0u) {
                u[i] += u_[i];
            }
        }
    }
    return Status::success();
}

Status SubspaceDecoder::reconstruct(const BodyTransform& xf, std::span<const float> q, std::span<Vec3> out,
                                   bool withResidual) {
    const NsbModel& m = *model_;
    if (out.size() < m.vertexCount()) {
        return Status::error(StatusCode::InvalidArgument, "SubspaceDecoder: output span too small");
    }
    Status st = decodeDisplacements(q, out, withResidual);
    if (!st.ok()) {
        return st;
    }
    const Mat3 r = xf.rotation.toMat3();
    for (uint32_t i = 0; i < m.vertexCount(); ++i) {
        out[i] = xf.position + r * (m.restLocal(i) + out[i]);
    }
    return Status::success();
}

} // namespace cynsb
