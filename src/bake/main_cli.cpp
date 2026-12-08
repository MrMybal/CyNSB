// Copyright (c) 2026 CyNSB Contributors
// SPDX-License-Identifier: MIT
//
// cynsb-bake: FEM trajectories -> PCA + neural subspace -> .cynsb
//
//   cynsb-bake --shape ball|beam|tire [--latent-dim 16|32|48] [--backend auto|gpu|cpu]
//              [--out model.cynsb] [--trajectories N] [--frames N] [--decoder-steps N]
//              [--energy-steps N] [--seed N] [--quick] [--eval]

#include "cynsb/bake/baker.hpp"
#include "cynsb/core/format.hpp"
#include "cynsb/version.hpp"

#include <cynnl/core/thread_pool.hpp>

#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>

namespace {

void usage() {
    std::printf(
        "cynsb-bake %s - bakes a neural soft body (.cynsb) from the reference Stable Neo-Hookean FEM\n"
        "  --shape ball|beam|tire     built-in procedural tet mesh (default ball)\n"
        "  --latent-dim 16|32|48      reduced dimension d (default 16)\n"
        "  --backend auto|gpu|cpu     network training backend (default auto)\n"
        "  --out <file.cynsb>         output (default <shape>_d<d>.cynsb)\n"
        "  --trajectories N           FEM trajectories (default 8)\n"
        "  --frames N                 frames per trajectory at 60 Hz (default 300)\n"
        "  --fem-substeps N           implicit FEM substeps per frame (default 8)\n"
        "  --decoder-steps N          residual decoder training steps (default 2500)\n"
        "  --energy-steps N           neural energy training steps (default 2500)\n"
        "  --seed N                   random seed (default 42)\n"
        "  --quick                    small bake for smoke tests\n"
        "  --eval                     replay every scenario with the reduced model and report errors\n",
        cynsb::kVersionString);
}

bool parseU32(const char* s, uint32_t& out) {
    char* end = nullptr;
    const unsigned long v = std::strtoul(s, &end, 10);
    if (end == s || *end != '\0') {
        return false;
    }
    out = static_cast<uint32_t>(v);
    return true;
}

} // namespace

int main(int argc, char** argv) {
    using namespace cynsb;
    bake::BakeConfig cfg;
    std::string out;
    bool eval = false;
    for (int i = 1; i < argc; ++i) {
        const std::string a = argv[i];
        auto next = [&]() -> const char* { return i + 1 < argc ? argv[++i] : nullptr; };
        if (a == "--help" || a == "-h") {
            usage();
            return 0;
        } else if (a == "--shape") {
            const char* v = next();
            if (!v) { usage(); return 2; }
            if (std::strcmp(v, "ball") == 0) cfg.shape = ShapeKind::Ball;
            else if (std::strcmp(v, "beam") == 0) cfg.shape = ShapeKind::Beam;
            else if (std::strcmp(v, "tire") == 0) cfg.shape = ShapeKind::Tire;
            else { std::fprintf(stderr, "unknown shape '%s'\n", v); return 2; }
        } else if (a == "--latent-dim") {
            const char* v = next();
            if (!v || !parseU32(v, cfg.latentDim)) { usage(); return 2; }
        } else if (a == "--backend") {
            const char* v = next();
            if (!v) { usage(); return 2; }
            if (std::strcmp(v, "auto") == 0) cfg.backend = bake::BakeBackend::Auto;
            else if (std::strcmp(v, "gpu") == 0) cfg.backend = bake::BakeBackend::Gpu;
            else if (std::strcmp(v, "cpu") == 0) cfg.backend = bake::BakeBackend::Cpu;
            else { std::fprintf(stderr, "unknown backend '%s'\n", v); return 2; }
        } else if (a == "--out") {
            const char* v = next();
            if (!v) { usage(); return 2; }
            out = v;
        } else if (a == "--trajectories") {
            const char* v = next();
            if (!v || !parseU32(v, cfg.trajectories)) { usage(); return 2; }
        } else if (a == "--frames") {
            const char* v = next();
            if (!v || !parseU32(v, cfg.frames)) { usage(); return 2; }
        } else if (a == "--fem-substeps") {
            const char* v = next();
            if (!v || !parseU32(v, cfg.femSubsteps)) { usage(); return 2; }
        } else if (a == "--decoder-steps") {
            const char* v = next();
            if (!v || !parseU32(v, cfg.decoderSteps)) { usage(); return 2; }
        } else if (a == "--energy-steps") {
            const char* v = next();
            if (!v || !parseU32(v, cfg.energySteps)) { usage(); return 2; }
        } else if (a == "--seed") {
            uint32_t s = 0;
            const char* v = next();
            if (!v || !parseU32(v, s)) { usage(); return 2; }
            cfg.seed = s;
        } else if (a == "--quick") {
            cfg.trajectories = 3;
            cfg.frames = 120;
            cfg.decoderSteps = 300;
            cfg.energySteps = 300;
            cfg.energySamples = 256;
        } else if (a == "--eval") {
            eval = true;
        } else {
            std::fprintf(stderr, "unknown argument '%s'\n", a.c_str());
            usage();
            return 2;
        }
    }
    if (out.empty()) {
        out = std::string(shapeKindName(cfg.shape)) + "_d" + std::to_string(cfg.latentDim) + ".cynsb";
    }
    cfg.log = [](const std::string& msg) { std::printf("%s\n", msg.c_str()); std::fflush(stdout); };

    auto res = bake::bake(cfg);
    if (!res.ok()) {
        std::fprintf(stderr, "bake failed: %s\n", res.status().message.c_str());
        cynnl::shutdownThreadPool();
        return 1;
    }
    const auto& r = res.value();
    std::printf("[bake] backend %s, total %.1f s (FEM %.1f, PCA %.1f, decoder %.1f, energy %.1f)\n",
                bake::bakeBackendName(r.backendUsed), r.timings.totalSeconds, r.timings.femSeconds,
                r.timings.pcaSeconds, r.timings.decoderSeconds, r.timings.energySeconds);
    Status st = saveModel(*r.model, out);
    if (!st.ok()) {
        std::fprintf(stderr, "save failed: %s\n", st.message.c_str());
        cynnl::shutdownThreadPool();
        return 1;
    }
    std::printf("[bake] wrote %s\n", out.c_str());
    if (eval) {
        for (const auto& tr : r.trajectories) {
            auto cmp = bake::compareRollout(r.model, tr);
            if (!cmp.ok()) {
                std::fprintf(stderr, "eval failed: %s\n", cmp.status().message.c_str());
                continue;
            }
            const auto& c = cmp.value();
            std::printf("[eval] %-24s rollout RMS mean %7.2f mm max %7.2f mm | volume [%.3f, %.3f] (FEM min %.3f) | "
                        "%.1f us/step vs FEM %.1f us/step%s\n",
                        tr.scenario.name.c_str(), c.meanRmsMm, c.maxRmsMm, c.minVolumeRatio, c.maxVolumeRatio,
                        c.femMinVolumeRatio, c.reducedSecondsPerStep * 1e6, c.femSecondsPerStep * 1e6,
                        c.finite ? "" : " NON-FINITE");
        }
    }
    cynnl::shutdownThreadPool();
    return 0;
}
