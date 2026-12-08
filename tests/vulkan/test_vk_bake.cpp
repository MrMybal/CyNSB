// Copyright (c) 2026 CyNSB Contributors
// SPDX-License-Identifier: MIT
//
// GPU bake (--backend gpu): the residual decoder is trained with CyNNL's VkNetwork on the device;
// the resulting ball / beam / tire models must match the full FEM like the CPU bakes (mm error of
// the decoder and of the reduced rollouts, volume preservation) and reconstruct identically on the
// GPU and the CPU.

#include <ostream>
#include "vk_test_helpers.hpp"

#include "cynsb/bake/baker.hpp"
#include "cynsb/core/visual_mesh.hpp"
#include "cynsb/vk/vk_session.hpp"

#include <doctest/doctest.h>

#include <algorithm>
#include <cmath>
#include <string>

using namespace cynsb;

TEST_CASE("GPU bake of ball / beam / tire: decoder error (mm), rollouts vs FEM, volume") {
    std::string why;
    if (!test::vkHost(&why) || !bake::gpuBackendAvailable()) {
        MESSAGE("SKIPPED (no usable Vulkan device): " << why);
        return;
    }
    for (ShapeKind shape : {ShapeKind::Ball, ShapeKind::Beam, ShapeKind::Tire}) {
        INFO(shapeKindName(shape));
        bake::BakeConfig cfg;
        cfg.shape = shape;
        cfg.latentDim = 16;
        // Software rasterizers (Lavapipe in CI) and unoptimized builds get a smaller bake.
        const std::string device = test::vkHost()->ctx().capabilities().deviceName;
        bool reduced = device.find("llvmpipe") != std::string::npos || device.find("Lavapipe") != std::string::npos;
#ifndef NDEBUG
        reduced = true;
#endif
        cfg.trajectories = reduced ? 2u : 4u;
        cfg.frames = reduced ? 90u : 150u;
        cfg.decoderSteps = reduced ? 150u : 800u;
        cfg.decoderBatch = reduced ? 1024u : 4096u;
        cfg.energySteps = 300;
        cfg.energySamples = 384;
        cfg.backend = bake::BakeBackend::Gpu;
        cfg.seed = 11;
        auto r = bake::bake(cfg);
        REQUIRE_MESSAGE(r.ok(), r.status().message);
        const bake::BakeResult& res = r.value();
        const NsbModel& m = *res.model;
        CHECK(res.backendUsed == bake::BakeBackend::Gpu);
        CHECK(m.stats.backendGpu == 1u);
        CHECK(m.validate().ok());
        CHECK(m.hasDecoder);
        CHECK(m.stats.decoderRmsFullMm < 3.0f);
        CHECK(m.stats.decoderRmsFullMm <= m.stats.decoderRmsLinearMm * 1.05f);

        auto c = bake::compareRollout(res.model, res.trajectories[0]).value();
        MESSAGE(shapeKindName(shape) << " (GPU bake): decoder RMS " << m.stats.decoderRmsFullMm << " mm (linear "
                                     << m.stats.decoderRmsLinearMm << "), rollout " << res.trajectories[0].scenario.name
                                     << " mean " << c.meanRmsMm << " mm, volume [" << c.minVolumeRatio << ", "
                                     << c.maxVolumeRatio << "] (FEM min " << c.femMinVolumeRatio << ")");
        CHECK(c.finite);
        CHECK(c.minVolumeRatio > 0.85f);
        CHECK(c.maxVolumeRatio < 1.15f);
        if (shape == ShapeKind::Ball) {
            double early = 0.0;
            const uint32_t window = std::min<uint32_t>(60u, static_cast<uint32_t>(c.rmsErrorMm.size()));
            for (uint32_t f = 0; f < window; ++f) early += c.rmsErrorMm[f];
            CHECK(early / std::max(window, 1u) < 80.0);
        } else if (shape == ShapeKind::Beam) {
            CHECK(c.meanRmsMm < 10.0f);
        } else {
            CHECK(c.meanRmsMm < 3.0f);
        }

        // The GPU-trained decoder reconstructs on the GPU like on the CPU.
        auto meshR = EmbeddedVisualMesh::create(res.model, makeVisualMesh(m, 10000));
        REQUIRE(meshR.ok());
        auto mesh = std::make_shared<const EmbeddedVisualMesh>(std::move(meshR).value());
        cynnl::vk::HeadlessHost* host = test::vkHost();
        auto sR = vk::VkNsbSession::create(host->ctx(), host->queue(), host->commandPool(), mesh, {});
        REQUIRE_MESSAGE(sR.ok(), sR.status().message);
        const auto& tr = res.trajectories[0];
        std::vector<float> q(m.latentDim, 0.0f);
        // Reduced coordinates of the frame of maximum compression.
        const uint32_t f = c.worstFrame;
        BodyTransform xf{tr.com[f], tr.rotation[f]};
        {
            const auto ref = tr.frame(f);
            const Mat3 rt = transpose(tr.rotation[f].toMat3());
            for (uint32_t i = 0; i < m.vertexCount(); ++i) {
                if (m.mesh.anchored[i] != 0u) continue;
                const Vec3 u = rt * (ref[i] - tr.com[f]) - m.restLocal(i);
                m.accumulateVertexVector(i, u, q, m.masses[i]);
            }
            if (m.mode == BodyMode::Anchored) {
                xf = BodyTransform{m.restCom, Quat::identity()};
            }
        }
        REQUIRE(sR.value().setBody(0, xf, q).ok());
        REQUIRE(sR.value().reconstruct(1).ok());
        auto decR = SubspaceDecoder::create(res.model, 4096);
        REQUIRE(decR.ok());
        const uint32_t nv = mesh->mesh().vertexCount();
        std::vector<Vec3> cpuP(nv), cpuN(nv), gpuP(nv);
        REQUIRE(mesh->reconstruct(decR.value(), xf, q, cpuP, cpuN, true).ok());
        REQUIRE(sR.value().downloadPositions(0, gpuP).ok());
        double maxErr = 0.0;
        for (uint32_t v = 0; v < nv; ++v) {
            maxErr = std::max(maxErr, static_cast<double>(length(gpuP[v] - cpuP[v])));
        }
        MESSAGE(shapeKindName(shape) << ": GPU vs CPU reconstruction of frame " << f << ", max " << maxErr * 1e3 << " mm");
        CHECK(maxErr < 0.5e-3);
    }
}
