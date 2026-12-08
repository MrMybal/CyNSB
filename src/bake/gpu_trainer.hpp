// Copyright (c) 2026 CyNSB Contributors
// SPDX-License-Identifier: MIT
//
// Internal: GPU training backend of the bake (CyNNL 0.4.0 VkNetwork). Built only with Vulkan.

#pragma once

#include "cynsb/core/fem_solver.hpp"

#include <cynnl/core/network.hpp>

#include <functional>
#include <span>
#include <string>

namespace cynsb::bake::detail {

// Fills `inputs` (batch x inputDim) and `targets` (batch x outputDim) for training step `step`.
using BatchFn = std::function<void(uint32_t step, uint32_t batch, std::span<float> inputs, std::span<float> targets)>;
using LogFn = std::function<void(const std::string&)>;

// True when a Vulkan 1.3 device with the CyNNL requirements can be created (headless).
[[nodiscard]] bool gpuTrainerAvailable();

// Trains `net` (supervised, its configured loss) for `steps` steps of `batch` samples on the GPU,
// then downloads the weights (master + EMA) back into `net`. `deviceName` receives the GPU name.
[[nodiscard]] Status trainNetworkGpu(cynnl::CpuNetwork& net, const BatchFn& makeBatch, uint32_t steps, uint32_t batch,
                                     const LogFn& log, std::string* deviceName = nullptr);

} // namespace cynsb::bake::detail
