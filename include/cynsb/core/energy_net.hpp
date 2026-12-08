// Copyright (c) 2026 CyNSB Contributors
// SPDX-License-Identifier: MIT
//
// EnergyEvaluator: zero-allocation evaluation of the learned non-linear elastic energy
// E_nl(q) = energyScale * (N(qhat) - N(0) - dN/dqhat(0) . qhat), qhat = q / qScale, and of its exact gradient dE_nl/dq (forward +
// reverse pass through the CyNNL MLP weights, EMA copy). Reentrant (const, stack scratch only).

#pragma once

#include "cynsb/core/model.hpp"

#include <span>

namespace cynsb {

class EnergyEvaluator {
public:
    EnergyEvaluator() = default;
    explicit EnergyEvaluator(const NsbModel& model) noexcept;

    [[nodiscard]] bool valid() const noexcept { return model_ != nullptr && model_->hasEnergy; }

    // Returns E_nl(q) (J) and writes dE_nl/dq into grad (latentDim values). Without an energy
    // network: returns 0 and zeroes grad.
    float evaluate(std::span<const float> q, std::span<float> grad) const noexcept;

    // Same for a normalized input qhat (no scaling), returning N(qhat) and dN/dqhat.
    float evaluateNormalized(std::span<const float> qhat, std::span<float> grad) const noexcept;

private:
    const NsbModel* model_ = nullptr;
    const float* params_ = nullptr;
};

} // namespace cynsb
