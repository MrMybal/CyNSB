// Copyright (c) 2026 CyNSB Contributors
// SPDX-License-Identifier: MIT

#include "cynsb/vk/vk_session.hpp"

#include <cynnl/vk/compute_kernel.hpp>
#include <cynnl/vk/inline_eval.hpp>
#include <cynnl/vk/network.hpp>
#include <cynnl/vk/profiler.hpp>

#if CYNSB_EMBEDDED_SPIRV
#include "cynsb_normals_spv.hpp"
#include "cynsb_reconstruct_spv.hpp"
#include "cynsb_residual_spv.hpp"
#endif

#include <algorithm>
#include <array>
#include <cmath>
#include <cstring>
#include <fstream>
#include <string>

namespace cynsb::vk {

namespace detail {

struct ResidualPC {
    uint32_t simCount;
    uint32_t bodyCount;
    uint32_t latentDim;
    uint32_t latentStride;
    float residualScale;
    uint32_t networkId;
    uint32_t pad0;
    uint32_t pad1;
};
static_assert(sizeof(ResidualPC) == 32u);

struct ReconstructPC {
    uint32_t vertexCount;
    uint32_t bodyCount;
    uint32_t latentStride;
    uint32_t simCount;
    uint32_t residual;
    uint32_t pad0;
    uint32_t pad1;
    uint32_t pad2;
};
static_assert(sizeof(ReconstructPC) == 32u);

struct NormalsPC {
    uint32_t vertexCount;
    uint32_t bodyCount;
    uint32_t pad0;
    uint32_t pad1;
};
static_assert(sizeof(NormalsPC) == 16u);

} // namespace detail

namespace {

using cynnl::vk::BufferSlice;
using cynnl::vk::GpuBuffer;
using cynnl::vk::VkContext;

constexpr uint32_t kGroupSize = 64u;

// IEEE 754 binary16, round to nearest even (no dependency on a half library).
uint16_t floatToHalf(float f) {
    uint32_t x;
    std::memcpy(&x, &f, 4);
    const uint32_t sign = (x >> 16) & 0x8000u;
    const int32_t exp = static_cast<int32_t>((x >> 23) & 0xFFu) - 127 + 15;
    uint32_t mant = x & 0x7FFFFFu;
    if (((x >> 23) & 0xFFu) == 0xFFu) {
        return static_cast<uint16_t>(sign | 0x7C00u | (mant ? 0x200u : 0u));
    }
    if (exp >= 31) {
        return static_cast<uint16_t>(sign | 0x7C00u);
    }
    if (exp <= 0) {
        if (exp < -10) {
            return static_cast<uint16_t>(sign);
        }
        mant |= 0x800000u;
        const uint32_t shift = static_cast<uint32_t>(14 - exp);
        uint32_t h = mant >> shift;
        const uint32_t rem = mant & ((1u << shift) - 1u);
        const uint32_t half = 1u << (shift - 1u);
        if (rem > half || (rem == half && (h & 1u))) {
            ++h;
        }
        return static_cast<uint16_t>(sign | h);
    }
    uint32_t h = (static_cast<uint32_t>(exp) << 10) | (mant >> 13);
    const uint32_t rem = mant & 0x1FFFu;
    if (rem > 0x1000u || (rem == 0x1000u && (h & 1u))) {
        ++h; // may carry into the exponent: still correct (rounds up to the next binade / inf)
    }
    return static_cast<uint16_t>(sign | h);
}

Result<GpuBuffer> createDeviceBuffer(const VkContext& ctx, VkQueue queue, VkCommandPool pool, const void* data,
                                     VkDeviceSize bytes, VkBufferUsageFlags extraUsage = 0) {
    const VkDeviceSize size = std::max<VkDeviceSize>(bytes, 16u);
    auto dev = GpuBuffer::create(ctx, size,
                                 VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT |
                                     VK_BUFFER_USAGE_TRANSFER_SRC_BIT | extraUsage,
                                 VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT);
    if (!dev.ok() || data == nullptr || bytes == 0u) {
        return dev;
    }
    auto stage = GpuBuffer::create(ctx, size, VK_BUFFER_USAGE_TRANSFER_SRC_BIT,
                                   VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT);
    if (!stage.ok()) {
        return stage.status();
    }
    if (Status st = stage.value().uploadHost(data, bytes); !st.ok()) {
        return st;
    }
    const VkBuffer src = stage.value().handle();
    const VkBuffer dst = dev.value().handle();
    Status st = cynnl::vk::submitOneShot(ctx, queue, pool, [&](VkCommandBuffer cmd) {
        const VkBufferCopy c{0, 0, bytes};
        ctx.table().vkCmdCopyBuffer(cmd, src, dst, 1, &c);
        ctx.barrierTransferToCompute(cmd);
    });
    if (!st.ok()) {
        return st;
    }
    return dev;
}

Result<std::vector<uint32_t>> loadSpirvFile(const std::filesystem::path& path) {
    std::ifstream ifs(path, std::ios::binary | std::ios::ate);
    if (!ifs) {
        return Status::error(StatusCode::IoError, "cannot open " + path.string());
    }
    const auto size = static_cast<size_t>(ifs.tellg());
    if (size == 0u || size % 4u != 0u) {
        return Status::error(StatusCode::InvalidFormat, "invalid SPIR-V size: " + path.string());
    }
    std::vector<uint32_t> words(size / 4u);
    ifs.seekg(0);
    ifs.read(reinterpret_cast<char*>(words.data()), static_cast<std::streamsize>(size));
    if (!ifs.good()) {
        return Status::error(StatusCode::IoError, "read failed: " + path.string());
    }
    return words;
}

} // namespace

struct VkNsbSession::Impl {
    VkContext ctx;
    VkQueue queue = VK_NULL_HANDLE;
    VkCommandPool pool = VK_NULL_HANDLE;
    std::shared_ptr<const EmbeddedVisualMesh> mesh;
    VkNsbSessionDesc desc;
    uint32_t nv = 0, ns = 0, d = 0, stride = 0;
    bool residual = false;
    float residualScale = 0.0f;
    std::vector<float> invQScale;

    cynnl::vk::VkNetwork decoder;          // weights of the residual decoder (inference only)
    cynnl::vk::InlineEvalDescBuffer evalDesc;
    std::vector<BufferSlice> netSlices;    // 6 slices: desc + FP16 path (or dummies)
    GpuBuffer dummy;

    GpuBuffer bodies, latent;              // host visible
    GpuBuffer basis, vertices, simVertices, residualSim, adjOffsets, adjTriangles, triangles;
    GpuBuffer positions, normals;
    void* bodiesMapped = nullptr;

    cynnl::vk::ComputeKernel kResidual, kReconstruct, kNormals;
    cynnl::vk::DescriptorArena arena;
    cynnl::vk::VkTimestampProfiler profiler;
    bool hasProfiler = false;

    std::vector<GpuBody> hostBodies;
    std::vector<float> hostLatent;
};

VkNsbSession::VkNsbSession() = default;
VkNsbSession::~VkNsbSession() = default;
VkNsbSession::VkNsbSession(VkNsbSession&&) noexcept = default;
VkNsbSession& VkNsbSession::operator=(VkNsbSession&&) noexcept = default;

bool hasEmbeddedSpirv() noexcept {
#if CYNSB_EMBEDDED_SPIRV
    return true;
#else
    return false;
#endif
}

Result<VkNsbSession> VkNsbSession::create(const cynnl::vk::VkContext& ctx, VkQueue queue, VkCommandPool pool,
                                          std::shared_ptr<const EmbeddedVisualMesh> mesh, const VkNsbSessionDesc& desc) {
    if (!ctx.valid() || queue == VK_NULL_HANDLE || pool == VK_NULL_HANDLE || !mesh) {
        return Status::error(StatusCode::InvalidArgument, "VkNsbSession: invalid context, queue, pool or mesh");
    }
    if (desc.maxBodies == 0u) {
        return Status::error(StatusCode::InvalidArgument, "VkNsbSession: maxBodies must be > 0");
    }
    const NsbModel& m = mesh->model();
    auto impl = std::make_unique<Impl>();
    Impl& s = *impl;
    s.ctx = ctx;
    s.queue = queue;
    s.pool = pool;
    s.mesh = mesh;
    s.desc = desc;
    s.nv = mesh->mesh().vertexCount();
    s.ns = m.vertexCount();
    s.d = m.latentDim;
    s.stride = (s.d + 1u) & ~1u;
    if (s.nv == 0u || s.d == 0u || s.stride > kMaxLatentDim) {
        return Status::error(StatusCode::InvalidArgument, "VkNsbSession: empty visual mesh or latent dimension");
    }
    s.residual = desc.residual && m.hasDecoder && m.residualScale != 0.0f;
    s.residualScale = m.residualScale;
    s.invQScale.resize(s.d);
    for (uint32_t k = 0; k < s.d; ++k) {
        s.invQScale[k] = m.qScale[k] != 0.0f ? 1.0f / m.qScale[k] : 0.0f;
    }

    // --- residual decoder (inline evaluation reads the VkNetwork's own buffers) -------------
    auto dummyR = createDeviceBuffer(ctx, queue, pool, nullptr, 16u);
    if (!dummyR.ok()) {
        return dummyR.status();
    }
    s.dummy = std::move(dummyR).value();
    if (s.residual) {
        const auto compat = cynnl::vk::queryInlineCompatibility(m.decoder.config(), ctx.capabilities());
        if (!compat.fp16.supported) {
            return Status::error(StatusCode::Unsupported, "VkNsbSession: inline FP16 decoder unsupported: " +
                                                              compat.fp16.reason);
        }
        cynnl::vk::VkNetworkCreateInfo nci{};
        nci.config = m.decoder.config();
        nci.maxBatchSize = 64u;
        nci.maxInferBatchSize = 64u;
        nci.maxTrainBatchSize = 64u;
        nci.enableTraining = false;
        nci.enableFusedInference = false;
        auto netR = cynnl::vk::VkNetwork::create(ctx, nci);
        if (!netR.ok()) {
            return netR.status();
        }
        s.decoder = std::move(netR).value();
        if (Status st = s.decoder.uploadFromCpu(queue, pool, m.decoder); !st.ok()) {
            return st;
        }
        auto descR = cynnl::vk::InlineEvalDescBuffer::create(ctx, s.decoder, true);
        if (!descR.ok()) {
            return descR.status();
        }
        s.evalDesc = std::move(descR).value();
        s.netSlices.push_back(s.evalDesc.slice());
        for (const BufferSlice& sl : cynnl::vk::inlineInferBindings(s.decoder, true).forPath(cynnl::vk::InlinePath::Fp16)) {
            s.netSlices.push_back(sl);
        }
        if (s.netSlices.size() != 6u) {
            return Status::error(StatusCode::DeviceError, "VkNsbSession: unexpected inline binding count");
        }
    } else {
        s.netSlices.assign(6u, s.dummy.slice());
    }

    // --- static mesh data -------------------------------------------------------------------
    const uint32_t words = s.stride / 2u;
    std::vector<uint32_t> basis(static_cast<size_t>(s.nv) * 3u * words, 0u);
    const auto vb = mesh->visualBasis();
    for (uint32_t v = 0; v < s.nv; ++v) {
        for (uint32_t a = 0; a < 3u; ++a) {
            const float* row = vb.data() + (static_cast<size_t>(v) * 3u + a) * s.d;
            uint32_t* dst = basis.data() + (static_cast<size_t>(v) * 3u + a) * words;
            for (uint32_t k = 0; k < s.d; ++k) {
                const uint32_t h = floatToHalf(row[k]);
                dst[k / 2u] |= (k & 1u) ? (h << 16) : h;
            }
        }
    }
    std::vector<GpuVertex> verts(s.nv);
    const auto rl = mesh->restLocal();
    const auto emb = mesh->embedding();
    for (uint32_t v = 0; v < s.nv; ++v) {
        const auto& tet = m.mesh.tets[emb[v].tet];
        verts[v] = GpuVertex{{rl[v].x, rl[v].y, rl[v].z, 0.0f},
                             {tet[0], tet[1], tet[2], tet[3]},
                             {emb[v].weights[0], emb[v].weights[1], emb[v].weights[2], emb[v].weights[3]}};
    }
    std::vector<GpuSimVertex> simVerts(s.ns);
    for (uint32_t i = 0; i < s.ns; ++i) {
        const Vec3 xh = m.normalizedPosition(m.mesh.restPositions[i]);
        simVerts[i] = GpuSimVertex{{xh.x, xh.y, xh.z, m.mesh.anchored[i] != 0u ? 0.0f : 1.0f}};
    }
    std::vector<uint32_t> tris;
    tris.reserve(mesh->mesh().triangles.size() * 3u);
    for (const auto& t : mesh->mesh().triangles) {
        tris.insert(tris.end(), {t[0], t[1], t[2]});
    }
    auto up = [&](GpuBuffer& dst, const void* data, size_t bytes, VkBufferUsageFlags extra = 0) -> Status {
        auto r = createDeviceBuffer(ctx, queue, pool, data, bytes, extra);
        if (!r.ok()) {
            return r.status();
        }
        dst = std::move(r).value();
        return Status::success();
    };
    const auto ao = mesh->adjacencyOffsets();
    const auto at = mesh->adjacencyTriangles();
    for (Status st : {up(s.basis, basis.data(), basis.size() * 4u), up(s.vertices, verts.data(), verts.size() * sizeof(GpuVertex)),
                      up(s.simVertices, simVerts.data(), simVerts.size() * sizeof(GpuSimVertex)),
                      up(s.residualSim, nullptr, static_cast<size_t>(desc.maxBodies) * s.ns * 16u),
                      up(s.adjOffsets, ao.data(), ao.size_bytes()), up(s.adjTriangles, at.data(), at.size_bytes()),
                      up(s.triangles, tris.data(), tris.size() * 4u)}) {
        if (!st.ok()) {
            return st;
        }
    }
    const size_t outBytes = static_cast<size_t>(desc.maxBodies) * s.nv * 16u;
    if (Status st = up(s.positions, nullptr, outBytes, VK_BUFFER_USAGE_VERTEX_BUFFER_BIT); !st.ok()) {
        return st;
    }
    if (Status st = up(s.normals, nullptr, outBytes, VK_BUFFER_USAGE_VERTEX_BUFFER_BIT); !st.ok()) {
        return st;
    }

    // --- per-frame state (host visible, coherent) ---------------------------------------------
    const VkMemoryPropertyFlags hostProps = VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT;
    auto bodiesR = GpuBuffer::create(ctx, static_cast<VkDeviceSize>(desc.maxBodies) * sizeof(GpuBody),
                                     VK_BUFFER_USAGE_STORAGE_BUFFER_BIT, hostProps);
    auto latentR = GpuBuffer::create(ctx, static_cast<VkDeviceSize>(desc.maxBodies) * s.stride * 2u * sizeof(float),
                                     VK_BUFFER_USAGE_STORAGE_BUFFER_BIT, hostProps);
    if (!bodiesR.ok()) {
        return bodiesR.status();
    }
    if (!latentR.ok()) {
        return latentR.status();
    }
    s.bodies = std::move(bodiesR).value();
    s.latent = std::move(latentR).value();
    s.hostBodies.assign(desc.maxBodies, GpuBody{{0, 0, 0, 0}, {0, 0, 0, 1}});
    s.hostLatent.assign(static_cast<size_t>(desc.maxBodies) * s.stride * 2u, 0.0f);
    if (Status st = s.bodies.uploadHost(s.hostBodies.data(), s.hostBodies.size() * sizeof(GpuBody)); !st.ok()) {
        return st;
    }
    if (Status st = s.latent.uploadHost(s.hostLatent.data(), s.hostLatent.size() * sizeof(float)); !st.ok()) {
        return st;
    }

    // --- kernels --------------------------------------------------------------------------------
    const char* names[3] = {"cynsb_residual", "cynsb_reconstruct", "cynsb_normals"};
    std::vector<uint32_t> words3[3];
    std::span<const uint32_t> spv[3];
#if CYNSB_EMBEDDED_SPIRV
    spv[0] = cynsb::shaders::getCynsbResidualSpv();
    spv[1] = cynsb::shaders::getCynsbReconstructSpv();
    spv[2] = cynsb::shaders::getCynsbNormalsSpv();
#endif
    for (int i = 0; i < 3; ++i) {
        if (spv[i].empty() || !desc.spirvDirectory.empty()) {
            const std::filesystem::path dir = desc.spirvDirectory.empty() ? std::filesystem::path(CYNSB_SPIRV_OUTPUT_DIR)
                                                                          : desc.spirvDirectory;
            auto r = loadSpirvFile(dir / (std::string(names[i]) + ".spv"));
            if (!r.ok()) {
                return r.status();
            }
            words3[i] = std::move(r).value();
            spv[i] = words3[i];
        }
    }
    const uint32_t bufferCounts[3] = {9u, 6u, 5u};
    const uint32_t pcBytes[3] = {sizeof(detail::ResidualPC), sizeof(detail::ReconstructPC), sizeof(detail::NormalsPC)};
    cynnl::vk::ComputeKernel* kernels[3] = {&s.kResidual, &s.kReconstruct, &s.kNormals};
    for (int i = 0; i < 3; ++i) {
        cynnl::vk::ComputeKernelDesc kd{};
        kd.spirv = spv[i];
        kd.entryPoint = "main";
        kd.storageBufferCount = bufferCounts[i];
        kd.pushConstantBytes = pcBytes[i];
        auto k = cynnl::vk::ComputeKernel::create(ctx, kd);
        if (!k.ok()) {
            return k.status();
        }
        *kernels[i] = std::move(k).value();
    }
    auto arenaR = cynnl::vk::DescriptorArena::create(ctx, {});
    if (!arenaR.ok()) {
        return arenaR.status();
    }
    s.arena = std::move(arenaR).value();
    auto profR = cynnl::vk::VkTimestampProfiler::create(ctx, 4u);
    if (profR.ok()) {
        s.profiler = std::move(profR).value();
        s.hasProfiler = true;
    }

    VkNsbSession out;
    out.impl_ = std::move(impl);
    return out;
}

uint32_t VkNsbSession::vertexCount() const noexcept { return impl_ ? impl_->nv : 0u; }
uint32_t VkNsbSession::maxBodies() const noexcept { return impl_ ? impl_->desc.maxBodies : 0u; }
uint32_t VkNsbSession::latentDim() const noexcept { return impl_ ? impl_->d : 0u; }
bool VkNsbSession::residualEnabled() const noexcept { return impl_ && impl_->residual; }
const EmbeddedVisualMesh& VkNsbSession::mesh() const noexcept { return *impl_->mesh; }

Status VkNsbSession::setBody(uint32_t body, const BodyTransform& xf, std::span<const float> q) {
    if (!impl_) {
        return Status::error(StatusCode::InvalidArgument, "VkNsbSession: not created");
    }
    Impl& s = *impl_;
    if (body >= s.desc.maxBodies || q.size() < s.d) {
        return Status::error(StatusCode::InvalidArgument, "VkNsbSession::setBody: body out of range or q too short");
    }
    Quat r = xf.rotation;
    const float n = std::sqrt(r.w * r.w + r.x * r.x + r.y * r.y + r.z * r.z);
    if (n > 0.0f) {
        r = Quat{r.w / n, r.x / n, r.y / n, r.z / n};
    }
    GpuBody& gb = s.hostBodies[body];
    gb = GpuBody{{xf.position.x, xf.position.y, xf.position.z, 0.0f}, {r.x, r.y, r.z, r.w}};
    float* lat = s.hostLatent.data() + static_cast<size_t>(body) * s.stride * 2u;
    std::fill(lat, lat + s.stride * 2u, 0.0f);
    for (uint32_t k = 0; k < s.d; ++k) {
        lat[k] = q[k];
        lat[s.stride + k] = q[k] * s.invQScale[k];
    }
    if (Status st = s.bodies.uploadHost(&gb, sizeof(GpuBody), static_cast<VkDeviceSize>(body) * sizeof(GpuBody)); !st.ok()) {
        return st;
    }
    return s.latent.uploadHost(lat, s.stride * 2u * sizeof(float),
                               static_cast<VkDeviceSize>(body) * s.stride * 2u * sizeof(float));
}

Status VkNsbSession::recordReconstruct(VkCommandBuffer cmd, uint32_t bodyCount) {
    if (!impl_) {
        return Status::error(StatusCode::InvalidArgument, "VkNsbSession: not created");
    }
    Impl& s = *impl_;
    if (bodyCount == 0u) {
        return Status::success();
    }
    if (bodyCount > s.desc.maxBodies) {
        return Status::error(StatusCode::InvalidArgument, "VkNsbSession: bodyCount > maxBodies");
    }
    const VkContext& ctx = s.ctx;
    ctx.barrierHostToCompute(cmd);
    if (s.residual) {
        const detail::ResidualPC qpc{s.ns, bodyCount, s.d, s.stride, s.residualScale, 0u, 0u, 0u};
        const std::array<BufferSlice, 9> qb{{s.netSlices[0], s.netSlices[1], s.netSlices[2], s.netSlices[3],
                                             s.netSlices[4], s.netSlices[5], s.latent.slice(), s.simVertices.slice(),
                                             s.residualSim.slice()}};
        if (Status st = s.kResidual.bind(cmd, qb, &qpc, sizeof(qpc), &s.arena, cynnl::vk::BindingHint::Static); !st.ok()) {
            return st;
        }
        s.kResidual.dispatch(cmd, (s.ns + kGroupSize - 1u) / kGroupSize, bodyCount, 1u);
        ctx.barrierComputeToCompute(cmd);
    }
    const detail::ReconstructPC rpc{s.nv, bodyCount, s.stride, s.ns, s.residual ? 1u : 0u, 0u, 0u, 0u};
    const std::array<BufferSlice, 6> rb{{s.bodies.slice(), s.latent.slice(), s.basis.slice(), s.vertices.slice(),
                                         s.residualSim.slice(), s.positions.slice()}};
    if (Status st = s.kReconstruct.bind(cmd, rb, &rpc, sizeof(rpc), &s.arena, cynnl::vk::BindingHint::Static); !st.ok()) {
        return st;
    }
    const uint32_t groups = (s.nv + kGroupSize - 1u) / kGroupSize;
    s.kReconstruct.dispatch(cmd, groups, bodyCount, 1u);
    if (s.desc.normals) {
        ctx.barrierComputeToCompute(cmd);
        const detail::NormalsPC npc{s.nv, bodyCount, 0u, 0u};
        const std::array<BufferSlice, 5> nb{{s.positions.slice(), s.adjOffsets.slice(), s.adjTriangles.slice(),
                                             s.triangles.slice(), s.normals.slice()}};
        if (Status st = s.kNormals.bind(cmd, nb, &npc, sizeof(npc), &s.arena, cynnl::vk::BindingHint::Static); !st.ok()) {
            return st;
        }
        s.kNormals.dispatch(cmd, groups, bodyCount, 1u);
    }
    ctx.memoryBarrier(cmd, VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT, VK_ACCESS_2_SHADER_WRITE_BIT,
                      VK_PIPELINE_STAGE_2_VERTEX_ATTRIBUTE_INPUT_BIT | VK_PIPELINE_STAGE_2_VERTEX_SHADER_BIT |
                          VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT | VK_PIPELINE_STAGE_2_TRANSFER_BIT,
                      VK_ACCESS_2_VERTEX_ATTRIBUTE_READ_BIT | VK_ACCESS_2_SHADER_READ_BIT |
                          VK_ACCESS_2_TRANSFER_READ_BIT);
    return Status::success();
}

Status VkNsbSession::reconstruct(uint32_t bodyCount, double* gpuMilliseconds) {
    if (!impl_) {
        return Status::error(StatusCode::InvalidArgument, "VkNsbSession: not created");
    }
    Impl& s = *impl_;
    Status rec = Status::success();
    const bool timed = gpuMilliseconds != nullptr && s.hasProfiler;
    Status st = cynnl::vk::submitOneShot(s.ctx, s.queue, s.pool, [&](VkCommandBuffer cmd) {
        if (timed) {
            s.profiler.reset(cmd, 2u);
            s.profiler.writeTimestamp(cmd, 0u, VK_PIPELINE_STAGE_2_TOP_OF_PIPE_BIT);
        }
        rec = recordReconstruct(cmd, bodyCount);
        if (timed) {
            s.profiler.writeTimestamp(cmd, 1u, VK_PIPELINE_STAGE_2_BOTTOM_OF_PIPE_BIT);
        }
    });
    if (!st.ok()) {
        return st;
    }
    if (!rec.ok()) {
        return rec;
    }
    if (gpuMilliseconds) {
        *gpuMilliseconds = 0.0;
        if (timed) {
            auto ticks = s.profiler.readResults(2u);
            if (ticks.ok()) {
                *gpuMilliseconds = s.profiler.ticksToMs(ticks.value()[0], ticks.value()[1]);
            }
        }
    }
    return Status::success();
}

namespace {

Status downloadVec4(const VkContext& ctx, VkQueue queue, VkCommandPool pool, const GpuBuffer& src, VkDeviceSize offset,
                    uint32_t count, std::span<Vec3> out) {
    const VkDeviceSize bytes = static_cast<VkDeviceSize>(count) * 16u;
    auto stage = GpuBuffer::create(ctx, bytes, VK_BUFFER_USAGE_TRANSFER_DST_BIT,
                                   VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT);
    if (!stage.ok()) {
        return stage.status();
    }
    const VkBuffer dst = stage.value().handle();
    Status st = cynnl::vk::submitOneShot(ctx, queue, pool, [&](VkCommandBuffer cmd) {
        ctx.barrierComputeToTransfer(cmd);
        const VkBufferCopy c{offset, 0, bytes};
        ctx.table().vkCmdCopyBuffer(cmd, src.handle(), dst, 1, &c);
        ctx.barrierToHost(cmd);
    });
    if (!st.ok()) {
        return st;
    }
    std::vector<float> tmp(static_cast<size_t>(count) * 4u);
    if (st = stage.value().downloadHost(tmp.data(), bytes); !st.ok()) {
        return st;
    }
    for (uint32_t v = 0; v < count; ++v) {
        out[v] = Vec3{tmp[v * 4u], tmp[v * 4u + 1u], tmp[v * 4u + 2u]};
    }
    return Status::success();
}

} // namespace

Status VkNsbSession::downloadPositions(uint32_t body, std::span<Vec3> positions) {
    if (!impl_ || body >= impl_->desc.maxBodies || positions.size() < impl_->nv) {
        return Status::error(StatusCode::InvalidArgument, "VkNsbSession::downloadPositions: bad arguments");
    }
    const Impl& s = *impl_;
    return downloadVec4(s.ctx, s.queue, s.pool, s.positions, static_cast<VkDeviceSize>(body) * s.nv * 16u, s.nv, positions);
}

Status VkNsbSession::downloadNormals(uint32_t body, std::span<Vec3> normals) {
    if (!impl_ || body >= impl_->desc.maxBodies || normals.size() < impl_->nv) {
        return Status::error(StatusCode::InvalidArgument, "VkNsbSession::downloadNormals: bad arguments");
    }
    const Impl& s = *impl_;
    return downloadVec4(s.ctx, s.queue, s.pool, s.normals, static_cast<VkDeviceSize>(body) * s.nv * 16u, s.nv, normals);
}

cynnl::vk::BufferSlice VkNsbSession::positionBuffer() const noexcept {
    return impl_ ? impl_->positions.slice(0, static_cast<VkDeviceSize>(impl_->desc.maxBodies) * impl_->nv * 16u)
                 : cynnl::vk::BufferSlice{};
}

cynnl::vk::BufferSlice VkNsbSession::normalBuffer() const noexcept {
    return impl_ ? impl_->normals.slice(0, static_cast<VkDeviceSize>(impl_->desc.maxBodies) * impl_->nv * 16u)
                 : cynnl::vk::BufferSlice{};
}

} // namespace cynsb::vk
