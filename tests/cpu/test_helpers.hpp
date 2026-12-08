// Copyright (c) 2026 CyNSB Contributors
// SPDX-License-Identifier: MIT

#pragma once

#include "cynsb/bake/baker.hpp"
#include "cynsb/core/model.hpp"

#include <cynnl/core/types.hpp>

#include <map>
#include <memory>
#include <mutex>

namespace cynsb::test {

// Small synthetic model (random basis, random networks): exercises the format and the runtime
// without a bake.
inline std::shared_ptr<NsbModel> makeSyntheticModel(uint32_t d = 6, bool networks = true) {
    auto m = std::make_shared<NsbModel>();
    m->shape = ShapeKind::Ball;
    m->mode = BodyMode::Free;
    m->material = defaultMaterial(ShapeKind::Ball);
    m->mesh = makeBallMesh({0.1f, 3});
    m->latentDim = d;
    m->computeMassProperties();
    cynnl::Rng rng(77);
    const uint32_t n = m->vertexCount();
    m->basis.resize(static_cast<size_t>(n) * 3u * d);
    for (float& b : m->basis) b = rng.nextUniform(-0.1f, 0.1f);
    m->omega2.resize(d);
    m->qScale.resize(d);
    for (uint32_t k = 0; k < d; ++k) {
        m->omega2[k] = 100.0f * static_cast<float>(k + 1);
        m->qScale[k] = 0.01f * static_cast<float>(k + 1);
    }
    m->gravityMoments.assign(static_cast<size_t>(d) * 3u, 0.0f);
    m->positionScale = 0.1f;
    if (networks) {
        auto dec = cynnl::CpuNetwork::create(makeDecoderNetworkConfig(d, 32, 2));
        auto en = cynnl::CpuNetwork::create(makeEnergyNetworkConfig(d, 32, 2));
        m->decoder = std::move(dec).value();
        m->energy = std::move(en).value();
        m->hasDecoder = true;
        m->hasEnergy = true;
        m->residualScale = 0.001f;
        m->energyScale = 0.01f;
        m->refreshEnergyAtRest();
    }
    return m;
}

// Quick bakes shared by the tests (baked once per process and shape).
inline const bake::BakeResult& quickBake(ShapeKind shape) {
    static std::mutex mutex;
    static std::map<ShapeKind, bake::BakeResult> cache;
    std::lock_guard<std::mutex> lock(mutex);
    auto it = cache.find(shape);
    if (it == cache.end()) {
        bake::BakeConfig cfg;
        cfg.shape = shape;
        cfg.latentDim = 16;
#ifdef NDEBUG
        cfg.trajectories = shape == ShapeKind::Ball ? 4 : 6;
        cfg.frames = 180;
#else
        // Unoptimized builds (CI cpu-debug): same pipeline, smaller bake.
        cfg.trajectories = 2;
        cfg.frames = 90;
#endif
        cfg.femSubsteps = 8;
        cfg.snapshotStride = 1;
#ifdef NDEBUG
        cfg.decoderSteps = 400;
#else
        cfg.decoderSteps = 120;
#endif
        cfg.decoderBatch = 2048;
        cfg.energySteps = 600;
        cfg.energySamples = 512;
        cfg.backend = bake::BakeBackend::Cpu;
        cfg.seed = 2026;
        auto r = bake::bake(cfg);
        if (!r.ok()) {
            throw std::runtime_error("quick bake failed: " + r.status().message);
        }
        it = cache.emplace(shape, std::move(r).value()).first;
    }
    return it->second;
}

} // namespace cynsb::test
