// Copyright (c) 2026 CyNSB Contributors
// SPDX-License-Identifier: MIT
//
// VkNsbSession: GPU reconstruction of the render meshes of many soft bodies (Vulkan 1.3/1.4 +
// Slang, CyNNL 0.4.0). The dynamics run on the CPU (NeuralDynamicsStepper, a few µs per body);
// each frame the engine uploads the reduced state of every body (rigid frame + q, d floats) and
// records one dispatch that rebuilds positions and normals of a 10k-50k vertex visual mesh per
// body directly in device memory:
//
//   cynsb_residual.slang    : r_i = s_r MLP(qhat, Xhat_i) on the simulation vertices (the CyNNL
//                             decoder evaluated inline with cynnlEvalInlineFp16);
//   cynsb_reconstruct.slang : x = c + R (Xbar + B_vis q + sum_a w_a r_{tet_a})
//                             FP16 visual basis, FP32 accumulation, residual interpolated with the
//                             tet embedding (MLP cost independent of the render resolution);
//   cynsb_normals.slang     : area-weighted normals from the CSR vertex -> triangle adjacency.
//
// The session never creates or destroys the VkInstance / VkDevice / VkQueue (non-owning, engine
// agnostic). Output buffers are float4 per (body, vertex), ready to be bound as vertex buffers
// (VK_BUFFER_USAGE_VERTEX_BUFFER_BIT) or read by the engine's own shaders. The CPU reference is
// EmbeddedVisualMesh::reconstruct (parity tests in tests/vulkan).

#pragma once

#include "cynsb/core/decoder.hpp"
#include "cynsb/core/visual_mesh.hpp"

#include <cynnl/vk/buffer.hpp>
#include <cynnl/vk/context.hpp>

#include <cstdint>
#include <filesystem>
#include <memory>
#include <span>
#include <vector>

namespace cynsb::vk {

// GPU layouts (scalar), mirrored in shaders/public/cynsb.slang.
struct GpuBody {
    float position[4];  // xyz = world centre of mass
    float rotation[4];  // unit quaternion x, y, z, w
};
static_assert(sizeof(GpuBody) == 32u);

struct GpuVertex {
    float restLocal[4]; // xyz = body-frame rest position
    uint32_t tet[4];    // simulation vertices of the embedding tet
    float weights[4];   // barycentric weights
};
static_assert(sizeof(GpuVertex) == 48u);

struct GpuSimVertex {
    float xhat[4];      // xyz = normalized network position, w = 1 movable / 0 anchored
};
static_assert(sizeof(GpuSimVertex) == 16u);

struct VkNsbSessionDesc {
    uint32_t maxBodies = 64;
    bool residual = true;      // evaluate the residual decoder (when the model has one)
    bool normals = true;       // recompute normals after the positions
    // Directory of cynsb_*.spv when the SPIR-V is not embedded (CYNSB_EMBED_SPIRV=OFF); empty =
    // the build directory of the shaders.
    std::filesystem::path spirvDirectory;
};

class VkNsbSession {
public:
    VkNsbSession();
    ~VkNsbSession();
    VkNsbSession(VkNsbSession&&) noexcept;
    VkNsbSession& operator=(VkNsbSession&&) noexcept;
    VkNsbSession(const VkNsbSession&) = delete;
    VkNsbSession& operator=(const VkNsbSession&) = delete;

    // `queue` / `pool` (compute-capable family of ctx) are used for the one-time uploads and by
    // the convenience reconstruct() / download helpers; recordReconstruct() needs neither.
    [[nodiscard]] static Result<VkNsbSession> create(const cynnl::vk::VkContext& ctx, VkQueue queue, VkCommandPool pool,
                                                     std::shared_ptr<const EmbeddedVisualMesh> mesh,
                                                     const VkNsbSessionDesc& desc = {});

    [[nodiscard]] uint32_t vertexCount() const noexcept;
    [[nodiscard]] uint32_t maxBodies() const noexcept;
    [[nodiscard]] uint32_t latentDim() const noexcept;
    [[nodiscard]] bool residualEnabled() const noexcept; // decoder present and desc.residual
    [[nodiscard]] const EmbeddedVisualMesh& mesh() const noexcept;

    // Writes the state of body `body` (< maxBodies) into the host-visible state buffers. No GPU
    // work: call before recording / submitting the frame (the buffers are host coherent).
    [[nodiscard]] Status setBody(uint32_t body, const BodyTransform& transform, std::span<const float> q);

    // Records positions (+ normals) of bodies [0, bodyCount) into `cmd`, followed by a
    // compute -> vertex-input / compute barrier. The caller owns the command buffer.
    [[nodiscard]] Status recordReconstruct(VkCommandBuffer cmd, uint32_t bodyCount);

    // One-shot submit + wait of recordReconstruct. gpuMilliseconds (optional) receives the GPU
    // time of the dispatches measured with timestamps (0 when timestamps are unavailable).
    [[nodiscard]] Status reconstruct(uint32_t bodyCount, double* gpuMilliseconds = nullptr);

    // Synchronous readback of one body (tests, tools).
    [[nodiscard]] Status downloadPositions(uint32_t body, std::span<Vec3> positions);
    [[nodiscard]] Status downloadNormals(uint32_t body, std::span<Vec3> normals);

    // float4 per vertex, body b at offset b * vertexCount * 16 bytes.
    [[nodiscard]] cynnl::vk::BufferSlice positionBuffer() const noexcept;
    [[nodiscard]] cynnl::vk::BufferSlice normalBuffer() const noexcept;

private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
};

// True when the SPIR-V of the CyNSB kernels is embedded in the library.
[[nodiscard]] bool hasEmbeddedSpirv() noexcept;

} // namespace cynsb::vk
