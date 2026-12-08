// Copyright (c) 2026 CyNSB Contributors
// SPDX-License-Identifier: MIT
//
// GPU training backend of the bake: CyNNL VkNetwork on a headless Vulkan 1.3 device. The batches
// are generated on the CPU (they depend on the FEM snapshots) into host-visible storage buffers;
// each step records the network's built-in L2 train step. Weights (master + EMA) are downloaded
// back into the CpuNetwork at the end, so the rest of the bake and the .cynsb are unchanged.

#include "gpu_trainer.hpp"

#if CYNSB_HAS_VK_HEADLESS
#include <cynnl/vk/buffer.hpp>
#include <cynnl/vk/headless_host.hpp>
#include <cynnl/vk/network.hpp>
#endif

#include <cstdio>
#include <vector>

namespace cynsb::bake::detail {

bool gpuTrainerAvailable() {
#if CYNSB_HAS_VK_HEADLESS
    auto host = cynnl::vk::HeadlessHost::create({});
    return host.ok() && host.value()->ctx().capabilities().supportsFp16;
#else
    return false;
#endif
}

Status trainNetworkGpu(cynnl::CpuNetwork& net, const BatchFn& makeBatch, uint32_t steps, uint32_t batch,
                       const LogFn& log, std::string* deviceName) {
#if CYNSB_HAS_VK_HEADLESS
    auto hostR = cynnl::vk::HeadlessHost::create({});
    if (!hostR.ok()) {
        return hostR.status();
    }
    auto& host = *hostR.value();
    const cynnl::vk::VkContext& ctx = host.ctx();
    if (deviceName) {
        *deviceName = ctx.capabilities().deviceName;
    }
    if (batch == 0u) {
        return Status::error(StatusCode::InvalidArgument, "trainNetworkGpu: batch must be > 0");
    }

    cynnl::vk::VkNetworkCreateInfo nci{};
    nci.config = net.config();
    nci.maxBatchSize = batch;
    nci.maxTrainBatchSize = batch;
    nci.maxInferBatchSize = batch;
    nci.enableTraining = true;
    auto vkNetR = cynnl::vk::VkNetwork::create(ctx, nci);
    if (!vkNetR.ok()) {
        return vkNetR.status();
    }
    cynnl::vk::VkNetwork vkNet = std::move(vkNetR).value();
    if (Status st = vkNet.uploadFromCpu(host.queue(), host.commandPool(), net); !st.ok()) {
        return st;
    }

    const uint32_t inDim = vkNet.inputDim();
    const uint32_t outDim = vkNet.outputDim();
    const VkBufferUsageFlags usage = VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_TRANSFER_SRC_BIT |
                                     VK_BUFFER_USAGE_TRANSFER_DST_BIT;
    const VkMemoryPropertyFlags props = VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT;
    const VkDeviceSize inBytes = static_cast<VkDeviceSize>(batch) * inDim * sizeof(float);
    const VkDeviceSize tgtBytes = static_cast<VkDeviceSize>(batch) * outDim * sizeof(float);
    auto inBufR = cynnl::vk::GpuBuffer::create(ctx, inBytes, usage, props);
    auto tgtBufR = cynnl::vk::GpuBuffer::create(ctx, tgtBytes, usage, props);
    if (!inBufR.ok()) {
        return inBufR.status();
    }
    if (!tgtBufR.ok()) {
        return tgtBufR.status();
    }
    const cynnl::vk::GpuBuffer inBuf = std::move(inBufR).value();
    const cynnl::vk::GpuBuffer tgtBuf = std::move(tgtBufR).value();

    std::vector<float> in(static_cast<size_t>(batch) * inDim);
    std::vector<float> tgt(static_cast<size_t>(batch) * outDim);
    for (uint32_t step = 0; step < steps; ++step) {
        makeBatch(step, batch, in, tgt);
        if (Status st = inBuf.uploadHost(in.data(), inBytes); !st.ok()) {
            return st;
        }
        if (Status st = tgtBuf.uploadHost(tgt.data(), tgtBytes); !st.ok()) {
            return st;
        }
        Status recErr = Status::success();
        Status st = cynnl::vk::submitOneShot(ctx, host.queue(), host.commandPool(), [&](VkCommandBuffer cmd) {
            ctx.barrierHostToCompute(cmd);
            recErr = vkNet.recordTrainStep(cmd, inBuf.slice(0, inBytes), tgtBuf.slice(0, tgtBytes), batch, 0u);
        });
        if (!st.ok()) {
            return st;
        }
        if (!recErr.ok()) {
            return recErr;
        }
        if (log && (step % 500u == 0u || step + 1u == steps)) {
            auto loss = vkNet.readLastLoss(host.queue(), host.commandPool());
            char line[128];
            std::snprintf(line, sizeof(line), "[bake] decoder step %u/%u loss %.5f (GPU)", step + 1u, steps,
                          loss.ok() ? loss.value() : -1.0f);
            log(line);
        }
    }
    return vkNet.downloadToCpu(host.queue(), host.commandPool(), net);
#else
    (void)net;
    (void)makeBatch;
    (void)steps;
    (void)batch;
    (void)log;
    (void)deviceName;
    return Status::error(StatusCode::Unsupported, "cynsb_bake was built without cynnl::vk_headless");
#endif
}

} // namespace cynsb::bake::detail
