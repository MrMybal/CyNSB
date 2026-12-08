// Copyright (c) 2026 CyNSB Contributors
// SPDX-License-Identifier: MIT

#include "cynsb/core/model.hpp"

#include "cynsb/core/energy_net.hpp"

#include <algorithm>
#include <cmath>

namespace cynsb {

namespace {

bool allFiniteF(std::span<const float> v) noexcept {
    return std::all_of(v.begin(), v.end(), [](float x) { return std::isfinite(x); });
}

} // namespace

Vec3 NsbModel::linearDisplacement(uint32_t i, std::span<const float> q) const noexcept {
    const uint32_t d = latentDim;
    const float* b = basis.data() + static_cast<size_t>(i) * 3u * d;
    float u[3] = {0.0f, 0.0f, 0.0f};
    for (uint32_t a = 0; a < 3; ++a) {
        const float* row = b + static_cast<size_t>(a) * d;
        float acc = 0.0f;
        for (uint32_t k = 0; k < d; ++k) {
            acc += row[k] * q[k];
        }
        u[a] = acc;
    }
    return {u[0], u[1], u[2]};
}

void NsbModel::projectVertexVector(uint32_t i, const Vec3& v, std::span<float> out, float scale) const noexcept {
    std::fill(out.begin(), out.begin() + latentDim, 0.0f);
    accumulateVertexVector(i, v, out, scale);
}

void NsbModel::accumulateVertexVector(uint32_t i, const Vec3& v, std::span<float> out, float scale) const noexcept {
    const uint32_t d = latentDim;
    const float* b = basis.data() + static_cast<size_t>(i) * 3u * d;
    const float vx = v.x * scale, vy = v.y * scale, vz = v.z * scale;
    for (uint32_t k = 0; k < d; ++k) {
        out[k] += b[k] * vx + b[d + k] * vy + b[2u * d + k] * vz;
    }
}

void NsbModel::computeMassProperties() {
    masses = lumpedMasses(mesh, material.density);
    double m = 0.0;
    Vec3d com{};
    for (size_t i = 0; i < masses.size(); ++i) {
        m += masses[i];
        com += Vec3d(mesh.restPositions[i]) * static_cast<double>(masses[i]);
    }
    totalMass = static_cast<float>(m);
    restCom = m > 0.0 ? Vec3(com / m) : Vec3{};
    Mat3d inertia;
    for (size_t i = 0; i < masses.size(); ++i) {
        const Vec3d r = Vec3d(mesh.restPositions[i] - restCom);
        inertia += (Mat3d::identity() * dot(r, r) - outer(r, r)) * static_cast<double>(masses[i]);
    }
    restInertia = Mat3(inertia);
    contactProxies = surfaceVertices(mesh);
}

void NsbModel::refreshEnergyAtRest() {
    energyAtRest = 0.0f;
    if (!hasEnergy) {
        energyGradAtRest.assign(latentDim, 0.0f);
        return;
    }
    std::vector<float> in(latentDim, 0.0f);
    float out = 0.0f;
    energy.infer(in, std::span<float>(&out, 1), 1u, true);
    energyAtRest = out;
    refreshEnergyGradientAtRest();
}

void NsbModel::refreshEnergyGradientAtRest() {
    energyGradAtRest.assign(latentDim, 0.0f);
    if (!hasEnergy) {
        return;
    }
    const std::vector<float> zero(latentDim, 0.0f);
    const EnergyEvaluator ev(*this);
    (void)ev.evaluateNormalized(zero, energyGradAtRest);
}

Status NsbModel::validate() const {
    const uint32_t n = mesh.vertexCount();
    const uint32_t d = latentDim;
    if (n == 0u || mesh.tets.empty()) {
        return Status::error(StatusCode::InvalidFormat, "NsbModel: empty mesh");
    }
    if (d < kMinLatentDim || d > kMaxLatentDim) {
        return Status::error(StatusCode::InvalidFormat, "NsbModel: latentDim out of [4, 48]");
    }
    for (const auto& t : mesh.tets) {
        for (uint32_t v : t) {
            if (v >= n) {
                return Status::error(StatusCode::InvalidFormat, "NsbModel: tet index out of range");
            }
        }
    }
    for (const auto& f : mesh.surface) {
        for (uint32_t v : f) {
            if (v >= n) {
                return Status::error(StatusCode::InvalidFormat, "NsbModel: surface index out of range");
            }
        }
    }
    if (!(contactRestitution >= 0.0f && contactRestitution <= 1.0f) || !std::isfinite(damping.alpha) ||
        !std::isfinite(damping.beta) || damping.alpha < 0.0f || damping.beta < 0.0f) {
        return Status::error(StatusCode::InvalidFormat, "NsbModel: damping or restitution out of range");
    }
    for (uint32_t v : contactProxies) {
        if (v >= n) {
            return Status::error(StatusCode::InvalidFormat, "NsbModel: contact proxy out of range");
        }
    }
    if (mesh.anchored.size() != n || masses.size() != n ||
        basis.size() != static_cast<size_t>(n) * 3u * d || omega2.size() != d || qScale.size() != d ||
        gravityMoments.size() != static_cast<size_t>(d) * 3u) {
        return Status::error(StatusCode::InvalidFormat, "NsbModel: array size mismatch");
    }
    if (!allFiniteF(basis) || !allFiniteF(omega2) || !allFiniteF(qScale) || !allFiniteF(masses) ||
        !allFiniteF(gravityMoments)) {
        return Status::error(StatusCode::InvalidFormat, "NsbModel: non-finite values");
    }
    for (uint32_t k = 0; k < d; ++k) {
        if (!(omega2[k] >= 0.0f) || !(qScale[k] > 0.0f)) {
            return Status::error(StatusCode::InvalidFormat, "NsbModel: invalid omega2 / qScale");
        }
    }
    if (hasDecoder) {
        if (decoder.inputDim() != d + 3u || decoder.outputDim() != 3u || !(positionScale > 0.0f) ||
            !std::isfinite(residualScale)) {
            return Status::error(StatusCode::InvalidFormat, "NsbModel: decoder network topology mismatch");
        }
    }
    if (hasEnergy) {
        if (energy.inputDim() != d || energy.outputDim() != 1u || !std::isfinite(energyScale)) {
            return Status::error(StatusCode::InvalidFormat, "NsbModel: energy network topology mismatch");
        }
        if (energy.encodedDim() != d) {
            return Status::error(StatusCode::InvalidFormat, "NsbModel: energy network must use an Identity encoding");
        }
    }
    return Status::success();
}

cynnl::NetworkConfig makeDecoderNetworkConfig(uint32_t latentDim, uint32_t hiddenWidth, uint32_t hiddenLayers,
                                              uint64_t seed) {
    cynnl::NetworkConfig cfg;
    std::vector<cynnl::EncodingSlice> slices(2);
    slices[0].inputOffset = 0u;
    slices[0].config = cynnl::EncodingConfig::makeIdentity(latentDim);
    slices[1].inputOffset = latentDim;
    slices[1].config = cynnl::EncodingConfig::makeFrequency(3u, 4u, true);
    cfg.encoding = cynnl::EncodingConfig::makeComposite(latentDim + 3u, std::move(slices), true);
    cfg.mlp.hiddenWidth = hiddenWidth;
    cfg.mlp.hiddenLayers = hiddenLayers;
    cfg.mlp.outputDim = 3u;
    cfg.mlp.hiddenActivation = cynnl::Activation::SiLU;
    cfg.mlp.outputActivation = cynnl::Activation::None;
    cfg.mlp.outputLayerInitScale = 0.1f;
    cfg.loss = cynnl::LossType::L2;
    cfg.optimizer.learningRate = 3e-3f;
    cfg.optimizer.encodingLearningRate = 3e-3f;
    cfg.optimizer.weightDecay = 0.0f;
    cfg.optimizer.lossScale = 1.0f;
    cfg.ema.enabled = true;
    cfg.ema.decay = 0.995f;
    cfg.seed = seed;
    return cfg;
}

cynnl::NetworkConfig makeEnergyNetworkConfig(uint32_t latentDim, uint32_t hiddenWidth, uint32_t hiddenLayers,
                                             uint64_t seed) {
    cynnl::NetworkConfig cfg;
    cfg.encoding = cynnl::EncodingConfig::makeIdentity(latentDim);
    cfg.mlp.hiddenWidth = hiddenWidth;
    cfg.mlp.hiddenLayers = hiddenLayers;
    cfg.mlp.outputDim = 1u;
    cfg.mlp.hiddenActivation = cynnl::Activation::SiLU;
    cfg.mlp.outputActivation = cynnl::Activation::None;
    cfg.mlp.outputLayerInitScale = 0.1f;
    cfg.loss = cynnl::LossType::External;
    cfg.optimizer.learningRate = 2e-3f;
    cfg.optimizer.encodingLearningRate = 2e-3f;
    cfg.optimizer.weightDecay = 0.0f;
    cfg.optimizer.lossScale = 1.0f;
    cfg.ema.enabled = true;
    cfg.ema.decay = 0.99f;
    cfg.seed = seed;
    return cfg;
}

} // namespace cynsb
