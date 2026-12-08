// Copyright (c) 2026 CyNSB Contributors
// SPDX-License-Identifier: MIT
//
// cynsb-bench
//   1. bakes a ball and a tire on the CPU (quick settings, or loads them with --model-dir),
//   2. CPU latency of the reduced stepper for 1 / 16 / 64 bodies (sequential and parallel)
//      versus one step of the full implicit FEM of the same mesh,
//   3. accuracy of the reduced rollouts against the FEM (ball impact, tire under load),
//   4. --dump-meshes <dir>: fem_gt_impact.obj, cynsb_impact.obj, cynsb_tire_load.obj,
//   5. with Vulkan: GPU reconstruction (positions + normals) of 10k / 50k-vertex visual meshes for
//      1 / 64 bodies, ms per frame from GPU timestamps.

#include "cynsb/bake/baker.hpp"
#include "cynsb/bake/scenarios.hpp"
#include "cynsb/core/cpu_session.hpp"
#include "cynsb/core/fem_solver.hpp"
#include "cynsb/core/format.hpp"
#include "cynsb/core/obj_export.hpp"
#include "cynsb/core/visual_mesh.hpp"

#if CYNSB_BENCH_GPU
#include "cynsb/vk/vk_session.hpp"
#include <cynnl/vk/headless_host.hpp>
#endif

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <memory>
#include <string>
#include <vector>

using namespace cynsb;
using Clock = std::chrono::steady_clock;

namespace {

double secondsSince(Clock::time_point t0) {
    return std::chrono::duration<double>(Clock::now() - t0).count();
}

struct Options {
    std::filesystem::path dumpDir;
    std::filesystem::path modelDir;
    uint32_t frames = 240;
    bool quick = false;
    bool gpu = true;
    bool cpu = true;
};

void usage() {
    std::printf(
        "cynsb-bench [options]\n"
        "  --dump-meshes <dir>  write fem_gt_impact.obj, cynsb_impact.obj, cynsb_tire_load.obj\n"
        "  --model-dir <dir>    also save the baked ball.cynsb / tire.cynsb there\n"
        "  --frames <n>         measured frames per latency run (default 240)\n"
        "  --quick              smaller bakes (CI smoke run)\n"
        "  --cpu-only           skip the GPU benchmark\n"
        "  --gpu-only           skip the CPU latency benchmark\n");
}

bake::BakeResult bakeShape(ShapeKind shape, const Options& opt) {
    bake::BakeConfig cfg;
    cfg.shape = shape;
    cfg.latentDim = 16;
    cfg.trajectories = opt.quick ? 2u : (shape == ShapeKind::Ball ? 4u : 4u);
    cfg.frames = opt.quick ? 120u : 180u;
    cfg.decoderSteps = opt.quick ? 300u : 800u;
    cfg.energySteps = opt.quick ? 300u : 800u;
    cfg.energySamples = 512u;
    cfg.backend = bake::BakeBackend::Cpu;
    cfg.seed = 7;
    const auto t0 = Clock::now();
    auto r = bake::bake(cfg);
    if (!r.ok()) {
        std::fprintf(stderr, "bake of %s failed: %s\n", std::string(shapeKindName(shape)).c_str(),
                     r.status().message.c_str());
        std::exit(2);
    }
    std::printf("baked %-4s in %.1f s (FEM %.1f s): %u vertices, d = %u, decoder residual %.3f mm, restitution %.1f%s\n",
                std::string(shapeKindName(shape)).c_str(), secondsSince(t0), r.value().timings.femSeconds,
                r.value().model->vertexCount(), r.value().model->latentDim, r.value().model->stats.decoderRmsFullMm,
                r.value().model->contactRestitution, r.value().model->hasEnergy ? ", energy network" : "");
    if (!opt.modelDir.empty()) {
        std::filesystem::create_directories(opt.modelDir);
        const auto path = opt.modelDir / (std::string(shapeKindName(shape)) + ".cynsb");
        if (Status st = saveModel(*r.value().model, path); !st.ok()) {
            std::fprintf(stderr, "cannot save %s: %s\n", path.string().c_str(), st.message.c_str());
        }
    }
    return std::move(r).value();
}

// Reduced stepper latency: N balls dropped on a plane in a grid, average over `frames` steps.
void cpuLatency(const std::shared_ptr<const NsbModel>& model, uint32_t bodies, bool parallel, uint32_t frames,
                double& usPerStep, double& usPerBody) {
    CpuSessionDesc sd;
    sd.parallelBodies = parallel;
    sd.maxBodies = std::max(bodies, 1u);
    auto s = CpuNsbSession::create(model, sd).value();
    s.colliders().push_back(Collider::plane({0.0f, 1.0f, 0.0f}, 0.0f, 0.6f));
    const uint32_t side = static_cast<uint32_t>(std::ceil(std::sqrt(static_cast<double>(bodies))));
    for (uint32_t b = 0; b < bodies; ++b) {
        BodyDesc bd;
        bd.transform.position = {0.3f * static_cast<float>(b % side), 0.4f + 0.05f * static_cast<float>(b % 7),
                                 0.3f * static_cast<float>(b / side)};
        bd.linearVelocity = {0.2f, 0.0f, -0.1f};
        bd.angularVelocity = {0.0f, 1.0f, 2.0f};
        (void)s.addBody(bd).value();
    }
    for (uint32_t f = 0; f < 30; ++f) {
        (void)s.step(1.0f / 60.0f);
    }
    const auto t0 = Clock::now();
    for (uint32_t f = 0; f < frames; ++f) {
        (void)s.step(1.0f / 60.0f);
    }
    const double total = secondsSince(t0) / frames;
    usPerStep = total * 1e6;
    usPerBody = usPerStep / bodies;
}

// One frame of the reference FEM (implicit Euler, 8 substeps) on the scenario's first frames.
double femLatency(const bake::BakeResult& r, uint32_t frames) {
    const NsbModel& m = *r.model;
    const bake::Scenario& sc = r.trajectories.front().scenario;
    bake::Scenario shortSc = sc;
    shortSc.frames = std::min(frames, sc.frames);
    const auto t0 = Clock::now();
    auto tr = bake::simulateFem(m.mesh, bake::makeFemDesc(m.material, 8), shortSc, m.mode == BodyMode::Free);
    const double s = secondsSince(t0);
    if (!tr.ok()) {
        return 0.0;
    }
    return s / shortSc.frames * 1e6;
}

void dumpMeshes(const Options& opt, const bake::BakeResult& ball, const bake::BakeResult& tire) {
    std::filesystem::create_directories(opt.dumpDir);
    auto c = bake::compareRollout(ball.model, ball.trajectories.front()).value();
    const auto& tri = ball.model->mesh.surface;
    const auto femFrame = ball.trajectories.front().frame(c.worstFrame);
    const std::string note = "frame " + std::to_string(c.worstFrame) + " of " + ball.trajectories.front().scenario.name;
    Status st = writeObj(opt.dumpDir / "fem_gt_impact.obj", femFrame, tri, {}, "CyNSB reference FEM, " + note);
    if (st.ok()) {
        st = writeObj(opt.dumpDir / "cynsb_impact.obj", c.worstFramePositions, tri, {}, "CyNSB reduced model, " + note);
    }
    auto ct = bake::compareRollout(tire.model, tire.trajectories.front()).value();
    if (st.ok()) {
        st = writeObj(opt.dumpDir / "cynsb_tire_load.obj", ct.worstFramePositions, tire.model->mesh.surface, {},
                      "CyNSB reduced model, frame " + std::to_string(ct.worstFrame) + " of " +
                          tire.trajectories.front().scenario.name);
    }
    if (!st.ok()) {
        std::fprintf(stderr, "OBJ export failed: %s\n", st.message.c_str());
        std::exit(3);
    }
    std::printf("wrote fem_gt_impact.obj, cynsb_impact.obj (frame %u), cynsb_tire_load.obj (frame %u) to %s\n",
                c.worstFrame, ct.worstFrame, opt.dumpDir.string().c_str());
}

#if CYNSB_BENCH_GPU
// GPU reconstruction (positions + normals) of 10k / 50k-vertex visual meshes for 1 / 64 bodies,
// with and without the inline residual decoder. States come from a CPU session (real q values).
int gpuBench(const bake::BakeResult& ball, const bake::BakeResult& tire, uint32_t frames) {
    cynnl::vk::HeadlessHostOptions ho{};
    auto hostR = cynnl::vk::HeadlessHost::create(ho);
    if (!hostR.ok()) {
        std::printf("\n(GPU benchmark skipped: %s)\n", hostR.status().message.c_str());
        return 0;
    }
    auto& host = *hostR.value();
    std::printf("\n== GPU: visual mesh reconstruction on %s (FP16 basis, inline FP16 decoder) ==\n",
                host.ctx().capabilities().deviceName.c_str());
    std::printf("%-5s %9s %7s %9s %12s %14s %16s\n", "shape", "vertices", "bodies", "residual", "ms/frame",
                "ns/vertex", "upload us/frame");
    const uint32_t iterations = std::max(10u, std::min(frames, 100u));
    for (const bake::BakeResult* r : {&ball, &tire}) {
        // 64 simulated bodies -> realistic reduced states.
        CpuSessionDesc sd;
        auto cpu = CpuNsbSession::create(r->model, sd).value();
        cpu.colliders().push_back(Collider::plane({0.0f, 1.0f, 0.0f}, 0.0f, 0.6f));
        std::vector<BodyHandle> handles;
        for (uint32_t b = 0; b < 64u; ++b) {
            BodyDesc bd;
            bd.transform.position = r->model->restCom + Vec3{0.4f * static_cast<float>(b % 8), 0.3f,
                                                             0.4f * static_cast<float>(b / 8)};
            bd.linearVelocity = {0.0f, -1.0f, 0.0f};
            handles.push_back(cpu.addBody(bd).value());
        }
        for (uint32_t f = 0; f < 20; ++f) {
            (void)cpu.step(1.0f / 60.0f);
        }
        for (uint32_t target : {10000u, 50000u}) {
            auto meshR = EmbeddedVisualMesh::create(r->model, makeVisualMesh(*r->model, target));
            if (!meshR.ok()) {
                std::fprintf(stderr, "visual mesh failed: %s\n", meshR.status().message.c_str());
                return 4;
            }
            auto mesh = std::make_shared<const EmbeddedVisualMesh>(std::move(meshR).value());
            for (bool residual : {true, false}) {
                if (residual && !r->model->hasDecoder) continue;
                vk::VkNsbSessionDesc desc;
                desc.maxBodies = 64u;
                desc.residual = residual;
                auto sR = vk::VkNsbSession::create(host.ctx(), host.queue(), host.commandPool(), mesh, desc);
                if (!sR.ok()) {
                    std::fprintf(stderr, "VkNsbSession failed: %s\n", sR.status().message.c_str());
                    return 4;
                }
                vk::VkNsbSession& s = sR.value();
                for (uint32_t bodies : {1u, 64u}) {
                    double uploadUs = 0.0, ms = 0.0;
                    uint32_t timed = 0;
                    for (uint32_t it = 0; it < iterations + 3u; ++it) {
                        const auto t0 = Clock::now();
                        for (uint32_t b = 0; b < bodies; ++b) {
                            const ReducedState* st = cpu.state(handles[b]);
                            (void)s.setBody(b, st->transform(), st->q);
                        }
                        const double up = secondsSince(t0) * 1e6;
                        double gms = 0.0;
                        if (Status st = s.reconstruct(bodies, &gms); !st.ok()) {
                            std::fprintf(stderr, "reconstruct failed: %s\n", st.message.c_str());
                            return 4;
                        }
                        if (it >= 3u) { // warm-up
                            uploadUs += up;
                            ms += gms;
                            ++timed;
                        }
                    }
                    ms /= timed;
                    uploadUs /= timed;
                    std::printf("%-5s %9u %7u %9s %12.3f %14.3f %16.1f\n", std::string(shapeKindName(r->model->shape)).c_str(),
                                s.vertexCount(), bodies, residual ? "inline" : "off", ms,
                                ms * 1e6 / (static_cast<double>(s.vertexCount()) * bodies), uploadUs);
                }
            }
        }
    }
    return 0;
}
#endif

} // namespace

int main(int argc, char** argv) {
    Options opt;
    for (int i = 1; i < argc; ++i) {
        const std::string a = argv[i];
        auto next = [&]() -> const char* {
            if (i + 1 >= argc) {
                usage();
                std::exit(1);
            }
            return argv[++i];
        };
        if (a == "--dump-meshes") opt.dumpDir = next();
        else if (a == "--model-dir") opt.modelDir = next();
        else if (a == "--frames") opt.frames = static_cast<uint32_t>(std::max(1, std::atoi(next())));
        else if (a == "--quick") opt.quick = true;
        else if (a == "--cpu-only") opt.gpu = false;
        else if (a == "--gpu-only") opt.cpu = false;
        else if (a == "--help" || a == "-h") { usage(); return 0; }
        else { usage(); return 1; }
    }

    const bake::BakeResult ball = bakeShape(ShapeKind::Ball, opt);
    const bake::BakeResult tire = bakeShape(ShapeKind::Tire, opt);

    if (opt.cpu) {
        std::printf("\n== CPU: reduced stepper (d = %u, 2 substeps / frame) vs full FEM (8 implicit substeps / frame) ==\n",
                    ball.model->latentDim);
        const double femBall = femLatency(ball, 60);
        const double femTire = femLatency(tire, 30);
        std::printf("FEM ball (%u vertices): %10.1f us/frame   FEM tire (%u vertices): %10.1f us/frame\n",
                    ball.model->vertexCount(), femBall, tire.model->vertexCount(), femTire);
        std::printf("%8s %10s %14s %14s %12s\n", "bodies", "mode", "us/frame", "us/body", "vs FEM");
        for (uint32_t n : {1u, 16u, 64u}) {
            for (bool par : {false, true}) {
                if (n == 1u && par) continue;
                double step = 0.0, body = 0.0;
                cpuLatency(ball.model, n, par, opt.frames, step, body);
                std::printf("%8u %10s %14.2f %14.2f %11.0fx\n", n, par ? "parallel" : "serial", step, body,
                            body > 0.0 ? femBall / body : 0.0);
            }
        }

        std::printf("\n== Accuracy vs FEM (vertex RMS over the whole rollout) ==\n");
        for (const bake::BakeResult* r : {&ball, &tire}) {
            for (size_t t = 0; t < std::min<size_t>(2, r->trajectories.size()); ++t) {
                auto c = bake::compareRollout(r->model, r->trajectories[t]).value();
                std::printf("%-22s mean %8.2f mm  max %8.2f mm  volume [%.3f, %.3f] (FEM min %.3f)  %.1f us/step vs FEM %.0f us/step\n",
                            r->trajectories[t].scenario.name.c_str(), c.meanRmsMm, c.maxRmsMm, c.minVolumeRatio,
                            c.maxVolumeRatio, c.femMinVolumeRatio, c.reducedSecondsPerStep * 1e6,
                            c.femSecondsPerStep * 1e6);
            }
        }
    }

    if (!opt.dumpDir.empty()) {
        dumpMeshes(opt, ball, tire);
    }

#if CYNSB_BENCH_GPU
    if (opt.gpu) {
        return gpuBench(ball, tire, opt.frames);
    }
#else
    if (opt.gpu) {
        std::printf("\n(GPU benchmark not built: configure with CYNSB_ENABLE_VULKAN=ON)\n");
    }
#endif
    return 0;
}
