// Copyright (c) 2026 CyNSB Contributors
// SPDX-License-Identifier: MIT
//
// CPU / GPU parity of the visual-mesh reconstruction: VkNsbSession (cynsb_reconstruct.slang +
// cynsb_normals.slang, FP16 basis, inline FP16 CyNNL decoder) against
// EmbeddedVisualMesh::reconstruct (FP32 CPU reference), several bodies, 10k and 50k vertices.

#include <ostream>
#include "test_helpers.hpp"
#include "vk_test_helpers.hpp"

#include "cynsb/core/decoder.hpp"
#include "cynsb/core/visual_mesh.hpp"
#include "cynsb/vk/vk_session.hpp"

#include <cynnl/core/types.hpp>
#include <doctest/doctest.h>

#include <algorithm>
#include <cmath>
#include <vector>
#include <cstdio>

using namespace cynsb;

namespace {

struct BodyCase {
    BodyTransform xf;
    std::vector<float> q;
};

std::vector<BodyCase> makeBodies(const NsbModel& m, uint32_t count, uint64_t seed) {
    cynnl::Rng rng(seed);
    std::vector<BodyCase> out(count);
    for (uint32_t b = 0; b < count; ++b) {
        out[b].xf.position = {rng.nextUniform(-2.0f, 2.0f), rng.nextUniform(0.0f, 2.0f), rng.nextUniform(-2.0f, 2.0f)};
        out[b].xf.rotation = Quat::fromAxisAngle({rng.nextUniform(-1.f, 1.f), rng.nextUniform(-1.f, 1.f),
                                                  rng.nextUniform(-1.f, 1.f)}, rng.nextUniform(-3.0f, 3.0f));
        out[b].q.resize(m.latentDim);
        for (uint32_t k = 0; k < m.latentDim; ++k) {
            out[b].q[k] = rng.nextUniform(-2.0f, 2.0f) * m.qScale[k];
        }
    }
    return out;
}

void checkParity(const std::shared_ptr<NsbModel>& model, uint32_t targetVertices, uint32_t bodies) {
    std::string why;
    cynnl::vk::HeadlessHost* host = test::vkHost(&why);
    if (!host) {
        MESSAGE("SKIPPED (no usable Vulkan device): " << why);
        return;
    }
    auto meshR = EmbeddedVisualMesh::create(model, makeVisualMesh(*model, targetVertices));
    REQUIRE(meshR.ok());
    auto mesh = std::make_shared<const EmbeddedVisualMesh>(std::move(meshR).value());
    const uint32_t nv = mesh->mesh().vertexCount();
    CHECK(nv >= targetVertices);

    vk::VkNsbSessionDesc desc;
    desc.maxBodies = bodies;
    auto sR = vk::VkNsbSession::create(host->ctx(), host->queue(), host->commandPool(), mesh, desc);
    REQUIRE_MESSAGE(sR.ok(), sR.status().message);
    vk::VkNsbSession& s = sR.value();
    CHECK(s.residualEnabled() == model->hasDecoder);

    const auto cases = makeBodies(*model, bodies, 99u + targetVertices);
    for (uint32_t b = 0; b < bodies; ++b) {
        REQUIRE(s.setBody(b, cases[b].xf, cases[b].q).ok());
    }
    double ms = 0.0;
    REQUIRE(s.reconstruct(bodies, &ms).ok());
    MESSAGE(nv << " vertices x " << bodies << " bodies: GPU " << ms << " ms (positions + normals, residual "
               << std::string(s.residualEnabled() ? "on" : "off") << ")");

    auto decR = SubspaceDecoder::create(model, 4096);
    REQUIRE(decR.ok());
    SubspaceDecoder dec = std::move(decR).value();
    std::vector<Vec3> cpuP(nv), cpuN(nv), cpuLin(nv), gpuP(nv), gpuN(nv), scratchN(nv);
    for (uint32_t b : {0u, bodies - 1u}) {
        REQUIRE(mesh->reconstruct(dec, cases[b].xf, cases[b].q, cpuP, cpuN, true).ok());
        REQUIRE(mesh->reconstruct(dec, cases[b].xf, cases[b].q, cpuLin, scratchN, false).ok());
        REQUIRE(s.downloadPositions(b, gpuP).ok());
        REQUIRE(s.downloadNormals(b, gpuN).ok());
        const Mat3 r = cases[b].xf.rotation.toMat3();
        double maxU = 0.0, maxRes = 0.0, maxErr = 0.0;
        uint32_t badNormals = 0;
        for (uint32_t v = 0; v < nv; ++v) {
            const Vec3 rest = cases[b].xf.position + r * mesh->restLocal()[v];
            maxU = std::max(maxU, static_cast<double>(length(cpuP[v] - rest)));
            maxRes = std::max(maxRes, static_cast<double>(length(cpuP[v] - cpuLin[v])));
            maxErr = std::max(maxErr, static_cast<double>(length(gpuP[v] - cpuP[v])));
            if (dot(gpuN[v], cpuN[v]) < 0.999f) {
                ++badNormals;
            }
        }
        MESSAGE("body " << b << ": max displacement " << maxU * 1e3 << " mm, max residual " << maxRes * 1e3
                        << " mm, max GPU-CPU error " << maxErr * 1e3 << " mm, normals off by > 2.6 deg: " << badNormals);
        // FP16 basis (11-bit mantissa) + FP16 MLP: errors are a small fraction of the displacement.
        CHECK(maxErr <= 2e-3 * maxU + 2e-2 * maxRes + 2e-6);
        CHECK(badNormals <= nv / 1000u);
    }
}

} // namespace

TEST_CASE("Vulkan parity: reconstruction 10k vertices, 4 bodies, residual decoder inline") {
    checkParity(test::makeSyntheticModel(16, true), 10000u, 4u);
}

TEST_CASE("Vulkan parity: reconstruction 50k vertices, 2 bodies, linear basis only") {
    checkParity(test::makeSyntheticModel(12, false), 50000u, 2u);
}

TEST_CASE("Vulkan parity: odd latent dimension (FP16 pair padding)") {
    checkParity(test::makeSyntheticModel(7, true), 2000u, 3u);
}
