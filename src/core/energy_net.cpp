// Copyright (c) 2026 CyNSB Contributors
// SPDX-License-Identifier: MIT

#include "cynsb/core/energy_net.hpp"

#include <cynnl/core/mlp.hpp>

#include <algorithm>

namespace cynsb {

namespace {
constexpr uint32_t kMaxLayers = 8u;
constexpr uint32_t kMaxWidth = 128u;
} // namespace

EnergyEvaluator::EnergyEvaluator(const NsbModel& model) noexcept : model_(&model) {
    if (model.hasEnergy) {
        const auto& net = model.energy;
        params_ = net.config().ema.enabled ? net.mlpEmaParams().data() : net.mlpMasterParams().data();
    }
}

float EnergyEvaluator::evaluateNormalized(std::span<const float> qhat, std::span<float> grad) const noexcept {
    if (!valid()) {
        std::fill(grad.begin(), grad.end(), 0.0f);
        return 0.0f;
    }
    const cynnl::CpuMlp& mlp = model_->energy.mlp();
    const cynnl::MlpConfig& cfg = mlp.config();
    const auto layers = mlp.layers();
    const uint32_t nl = static_cast<uint32_t>(layers.size());
    float pre[kMaxLayers][kMaxWidth];
    float post[kMaxLayers][kMaxWidth];
    float in0[kMaxWidth];
    const uint32_t d = model_->latentDim;
    for (uint32_t i = 0; i < d; ++i) {
        in0[i] = qhat[i];
    }
    // Forward.
    for (uint32_t l = 0; l < nl; ++l) {
        const auto& lay = layers[l];
        const float* in = l == 0u ? in0 : post[l - 1u];
        const float* w = params_ + lay.weightOffset;
        const float* b = cfg.useBias ? params_ + lay.biasOffset : nullptr;
        for (uint32_t o = 0; o < lay.outDim; ++o) {
            const float* row = w + static_cast<size_t>(o) * lay.inDim;
            float acc = b ? b[o] : 0.0f;
            for (uint32_t i = 0; i < lay.inDim; ++i) {
                acc += row[i] * in[i];
            }
            pre[l][o] = acc;
            post[l][o] = cynnl::activateForward(lay.activation, acc, cfg.leakyReluAlpha, cfg.softplusBeta,
                                                cfg.safeExpMaxLog);
        }
    }
    const float out = post[nl - 1u][0];
    // Reverse pass: dN/dinput.
    float gA[kMaxWidth];
    float gB[kMaxWidth];
    gA[0] = 1.0f;
    float* gOut = gA;
    float* gIn = gB;
    for (uint32_t l = nl; l-- > 0u;) {
        const auto& lay = layers[l];
        const float* w = params_ + lay.weightOffset;
        float gPre[kMaxWidth];
        for (uint32_t o = 0; o < lay.outDim; ++o) {
            gPre[o] = cynnl::activateBackward(lay.activation, pre[l][o], gOut[o], cfg.leakyReluAlpha,
                                              cfg.softplusBeta, cfg.safeExpMaxLog);
        }
        for (uint32_t i = 0; i < lay.inDim; ++i) {
            gIn[i] = 0.0f;
        }
        for (uint32_t o = 0; o < lay.outDim; ++o) {
            const float* row = w + static_cast<size_t>(o) * lay.inDim;
            const float g = gPre[o];
            for (uint32_t i = 0; i < lay.inDim; ++i) {
                gIn[i] += row[i] * g;
            }
        }
        std::swap(gIn, gOut);
    }
    for (uint32_t i = 0; i < d; ++i) {
        grad[i] = gOut[i];
    }
    return out;
}

float EnergyEvaluator::evaluate(std::span<const float> q, std::span<float> grad) const noexcept {
    if (!valid()) {
        std::fill(grad.begin(), grad.end(), 0.0f);
        return 0.0f;
    }
    const uint32_t d = model_->latentDim;
    float qhat[kMaxLatentDim];
    for (uint32_t k = 0; k < d; ++k) {
        qhat[k] = q[k] / model_->qScale[k];
    }
    const float n = evaluateNormalized(std::span<const float>(qhat, d), grad);
    const float s = model_->energyScale;
    // E_nl = s (N(qhat) - N(0) - g0 . qhat): zero energy and zero force at rest.
    const bool hasG0 = model_->energyGradAtRest.size() == d;
    float lin = 0.0f;
    for (uint32_t k = 0; k < d; ++k) {
        const float g0 = hasG0 ? model_->energyGradAtRest[k] : 0.0f;
        lin += g0 * qhat[k];
        grad[k] = (grad[k] - g0) * (s / model_->qScale[k]);
    }
    return s * (n - model_->energyAtRest - lin);
}

} // namespace cynsb
