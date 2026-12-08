// Copyright (c) 2026 CyNSB Contributors
// SPDX-License-Identifier: MIT
//
// CPU bake convergence (vertex error vs full FEM), neural energy gradient, reduced dynamics
// stability over 300 frames (drop + multiple rebounds: no NaN, no explosion), determinism,
// host parallel executor, .cynsb round trip of a baked model.

#include <ostream>
#include "test_helpers.hpp"

#include "cynsb/core/cpu_session.hpp"
#include "cynsb/core/energy_net.hpp"
#include "cynsb/core/format.hpp"
#include "cynsb/core/visual_mesh.hpp"

#include <cynnl/core/executor.hpp>
#include <doctest/doctest.h>


#include <atomic>
#include <cmath>

using namespace cynsb;

TEST_CASE("EnergyEvaluator: value matches CyNNL inference and gradient matches finite differences") {
    auto m = test::makeSyntheticModel(6, true);
    EnergyEvaluator ev(*m);
    REQUIRE(ev.valid());
    cynnl::Rng rng(4);
    for (int t = 0; t < 10; ++t) {
        std::vector<float> qhat(6), grad(6);
        for (float& v : qhat) v = rng.nextUniform(-2.0f, 2.0f);
        const float n = ev.evaluateNormalized(qhat, grad);
        float ref = 0.0f;
        m->energy.infer(qhat, std::span<float>(&ref, 1), 1u, true);
        CHECK(std::fabs(n - ref) <= 1e-5f * (1.0f + std::fabs(ref)));
        for (int k = 0; k < 6; ++k) {
            const float h = 1e-2f;
            auto p = qhat, q = qhat;
            p[k] += h;
            q[k] -= h;
            std::vector<float> dummy(6);
            const float fd = (ev.evaluateNormalized(p, dummy) - ev.evaluateNormalized(q, dummy)) / (2.0f * h);
            CHECK(std::fabs(fd - grad[k]) <= 2e-3f * (1.0f + std::fabs(grad[k])));
        }
    }
    // The run-time energy is exactly rest-stable: E_nl(0) = 0 and dE_nl/dq(0) = 0.
    std::vector<float> zero(6, 0.0f), g0(6);
    CHECK(std::fabs(ev.evaluate(zero, g0)) < 1e-7f);
    for (float g : g0) CHECK(std::fabs(g) < 1e-6f);
}

TEST_CASE("Bake (CPU): PCA + neural residual converge towards the full FEM") {
    for (ShapeKind shape : {ShapeKind::Ball, ShapeKind::Beam, ShapeKind::Tire}) {
        const auto& r = test::quickBake(shape);
        const NsbModel& m = *r.model;
        INFO(shapeKindName(shape));
        MESSAGE(shapeKindName(shape) << ": explained " << m.stats.explainedVariance << ", projection error linear "
                                     << m.stats.decoderRmsLinearMm << " mm -> + residual " << m.stats.decoderRmsFullMm
                                     << " mm (max " << m.stats.decoderMaxFullMm << "), force rel. error "
                                     << m.stats.energyForceRelError << ", omega1 " << std::sqrt(m.omega2[0]) << " rad/s");
        CHECK(m.validate().ok());
        CHECK(m.stats.explainedVariance > 0.95f);
        CHECK(m.hasDecoder);
        CHECK(m.stats.decoderRmsFullMm < m.stats.decoderRmsLinearMm); // the residual network helps
        CHECK(m.stats.decoderRmsFullMm < 3.0f);                        // mm, vs the full FEM snapshots
        // The energy network is optional: the bake keeps it only when it beats the condensed linear
        // stiffness on the force targets and on rollouts, so it can never make the model worse.
        CHECK(m.stats.energyForceRelError <= m.stats.linearForceRelError + 1e-6f);
        if (m.hasEnergy) {
            CHECK(m.stats.energyForceRelError < 0.9f * m.stats.linearForceRelError);
        }
        // Statically condensed stiffness <= Galerkin stiffness (Rayleigh quotient of each mode with
        // the rest stiffness K): guards against any clamping of the soft modes.
        {
            const uint32_t n = m.vertexCount();
            const auto rest = computeTetRest(m.mesh);
            std::vector<Vec3d> u(n), ku(n);
            for (uint32_t k = 0; k < m.latentDim; ++k) {
                for (uint32_t i = 0; i < n; ++i) {
                    for (int a = 0; a < 3; ++a) {
                        u[i][a] = m.basis[(static_cast<size_t>(i) * 3u + static_cast<uint32_t>(a)) * m.latentDim + k];
                    }
                }
                restStiffnessProduct(m.mesh, rest, m.material, u, ku);
                double uku = 0.0, umu = 0.0;
                for (uint32_t i = 0; i < n; ++i) {
                    uku += dot(u[i], ku[i]);
                    umu += static_cast<double>(m.masses[i]) * dot(u[i], u[i]);
                }
                CHECK(m.omega2[k] <= 1.001 * uku / umu + 1e-3);
                if (k > 0) {
                    CHECK(m.omega2[k] >= m.omega2[k - 1]);
                }
            }
        }
        // Mass-orthonormal basis: B^T M B = I.
        const uint32_t d = m.latentDim;
        for (uint32_t a = 0; a < d; a += 5) {
            for (uint32_t b = 0; b < d; b += 3) {
                double s = 0.0;
                for (uint32_t i = 0; i < m.vertexCount(); ++i)
                    for (uint32_t ax = 0; ax < 3; ++ax)
                        s += m.masses[i] * m.basis[(i * 3 + ax) * d + a] * m.basis[(i * 3 + ax) * d + b];
                CHECK(std::fabs(s - (a == b ? 1.0 : 0.0)) < 1e-3);
            }
        }
    }
}

TEST_CASE("Reduced dynamics: 300 frames of drops and rebounds stay finite and bounded") {
    const auto& r = test::quickBake(ShapeKind::Ball);
    CpuSessionDesc sd;
    auto sR = CpuNsbSession::create(r.model, sd);
    REQUIRE(sR.ok());
    CpuNsbSession& s = sR.value();
    s.colliders().push_back(Collider::plane({0.0f, 1.0f, 0.0f}, 0.0f, 0.7f));
    BodyDesc bd;
    bd.transform.position = {0.0f, 1.2f, 0.0f};
    bd.linearVelocity = {0.8f, 0.0f, 0.3f};
    bd.angularVelocity = {0.0f, 2.0f, 4.0f};
    auto h = s.addBody(bd);
    REQUIRE(h.ok());
    const double e0 = s.stepper().energy(*s.state(h.value())).total();
    std::vector<Vec3> x(r.model->vertexCount());
    int bounces = 0;
    float prevVy = 0.0f, minY = 1e9f, maxY = -1e9f, maxQ = 0.0f;
    for (int f = 0; f < 300; ++f) {
        REQUIRE(s.step(1.0f / 60.0f).ok());
        const ReducedState& st = *s.state(h.value());
        REQUIRE(s.reconstruct(h.value(), x, true).ok());
        for (const Vec3& p : x) {
            REQUIRE(std::isfinite(p.x + p.y + p.z));
            minY = std::min(minY, p.y);
        }
        maxY = std::max(maxY, st.rigid.position.y);
        for (uint32_t k = 0; k < st.q.size(); ++k) {
            maxQ = std::max(maxQ, std::fabs(st.q[k]) / r.model->qScale[k]);
        }
        const float vy = st.rigid.linearVelocity.y;
        if (prevVy < -0.05f && vy > 0.05f) ++bounces;
        prevVy = vy;
    }
    const ReducedState& st = *s.state(h.value());
    const double e1 = s.stepper().energy(st).total();
    MESSAGE("bounces " << bounces << ", min vertex y " << minY << ", max COM y " << maxY << ", max |qhat| " << maxQ
                       << ", energy " << e0 << " -> " << e1 << ", guard activations " << st.guardActivations);
    CHECK(st.recoveries == 0u);
    CHECK(bounces >= 2);
    CHECK(minY > -0.02f);          // never sinks through the ground
    CHECK(maxY < 1.21f);           // never gains height
    CHECK(e1 <= e0);               // no energy explosion
    CHECK(maxQ <= sd.stepper.maxNormalizedQ + 1e-3f); // the training-range guard bounds every mode
    CHECK(r.model->contactRestitution > 0.0f);         // calibrated on the FEM rebounds
}

TEST_CASE("Reduced vs FEM rollouts (ball impact, beam bending/torsion, tire load)") {
    for (ShapeKind shape : {ShapeKind::Ball, ShapeKind::Beam, ShapeKind::Tire}) {
        const auto& r = test::quickBake(shape);
        const auto cmpR = bake::compareRollout(r.model, r.trajectories[0]);
        REQUIRE(cmpR.ok());
        const auto& c = cmpR.value();
        MESSAGE(shapeKindName(shape) << " / " << r.trajectories[0].scenario.name << ": RMS mean " << c.meanRmsMm
                                     << " mm, max " << c.maxRmsMm << " mm, volume [" << c.minVolumeRatio << ", "
                                     << c.maxVolumeRatio << "] (FEM min " << c.femMinVolumeRatio << "), "
                                     << c.reducedSecondsPerStep * 1e6 << " us/step vs FEM "
                                     << c.femSecondsPerStep * 1e6 << " us/step");
        CHECK(c.finite);
        CHECK(c.minVolumeRatio > 0.85f);
        CHECK(c.maxVolumeRatio < 1.15f);
        CHECK(c.reducedSecondsPerStep < c.femSecondsPerStep);
        if (shape == ShapeKind::Ball) {
            // Bounces are chaotic (a few % of restitution difference shifts every later bounce):
            // compare the free fall, the first impact and the first rebound (one second).
            double early = 0.0;
            const uint32_t window = std::min<uint32_t>(60u, static_cast<uint32_t>(c.rmsErrorMm.size()));
            for (uint32_t f = 0; f < window; ++f) early += c.rmsErrorMm[f];
            early /= std::max(window, 1u);
            MESSAGE("ball: mean RMS over the first second " << early << " mm (restitution "
                                                            << r.model->contactRestitution << ")");
            CHECK(early < 80.0);
        } else if (shape == ShapeKind::Beam) {
            CHECK(c.meanRmsMm < 10.0f);  // beam released under gravity, ~80 mm static sag
        } else {
            CHECK(c.meanRmsMm < 3.0f);   // tire under load, 50 mm crush
        }
    }
}

TEST_CASE("Baked .cynsb round trip reproduces the dynamics bit for bit") {
    const auto& r = test::quickBake(ShapeKind::Beam);
    auto bytes = serializeModel(*r.model);
    REQUIRE(bytes.ok());
    auto loaded = deserializeModel(bytes.value());
    REQUIRE(loaded.ok());
    auto m2 = std::make_shared<NsbModel>(std::move(loaded).value());
    auto s1 = NeuralDynamicsStepper::create(r.model);
    auto s2 = NeuralDynamicsStepper::create(m2);
    REQUIRE(s1.ok());
    REQUIRE(s2.ok());
    ReducedState a = s1.value().makeState(s1.value().restPlacement());
    ReducedState b = s2.value().makeState(s2.value().restPlacement());
    StepScratch sa = s1.value().makeScratch(), sb = s2.value().makeScratch();
    std::vector<VertexForce> f = {{r.model->vertexCount() - 1u, {0.0f, -40.0f, 10.0f}}};
    for (int i = 0; i < 30; ++i) {
        s1.value().step(a, {}, f, 1.0f / 60.0f, sa);
        s2.value().step(b, {}, f, 1.0f / 60.0f, sb);
    }
    CHECK(a.q == b.q);
    CHECK(a.qdot == b.qdot);
}

namespace {

class CountingExecutor final : public cynnl::IParallelExecutor {
public:
    void run(uint32_t taskCount, TaskFn task, void* context) override {
        calls.fetch_add(1);
        for (uint32_t t = 0; t < taskCount; ++t) task(context, t);
    }
    [[nodiscard]] uint32_t concurrency() const noexcept override { return 4u; }
    std::atomic<uint32_t> calls{0};
};

} // namespace

TEST_CASE("CpuNsbSession: many bodies, parallel == sequential, host executor honoured") {
    const auto& r = test::quickBake(ShapeKind::Ball);
    auto run = [&](bool parallel) {
        CpuSessionDesc sd;
        sd.parallelBodies = parallel;
        auto sR = CpuNsbSession::create(r.model, sd);
        REQUIRE(sR.ok());
        CpuNsbSession s = std::move(sR).value();
        s.colliders().push_back(Collider::plane({0.0f, 1.0f, 0.0f}, 0.0f));
        for (int i = 0; i < 16; ++i) {
            BodyDesc bd;
            bd.transform.position = {0.3f * static_cast<float>(i), 0.5f + 0.05f * static_cast<float>(i), 0.0f};
            REQUIRE(s.addBody(bd).ok());
        }
        for (int f = 0; f < 60; ++f) REQUIRE(s.step(1.0f / 60.0f).ok());
        std::vector<std::vector<float>> qs;
        for (BodyHandle b : s.bodies()) qs.push_back(s.state(b)->q);
        return qs;
    };
    const auto seq = run(false);
    CountingExecutor exec;
    cynnl::setParallelExecutor(&exec);
    const auto par = run(true);
    cynnl::setParallelExecutor(nullptr);
    CHECK(seq == par);
    CHECK(exec.calls.load() > 0u);
}

TEST_CASE("EmbeddedVisualMesh: high-resolution surface follows the simulation mesh") {
    const auto& r = test::quickBake(ShapeKind::Ball);
    const VisualMesh vm = makeVisualMesh(*r.model, 10000);
    CHECK(vm.vertexCount() >= 10000u);
    auto eR = EmbeddedVisualMesh::create(r.model, vm);
    REQUIRE(eR.ok());
    const EmbeddedVisualMesh& e = eR.value();
    auto decR = SubspaceDecoder::create(r.model);
    REQUIRE(decR.ok());
    std::vector<float> q(r.model->latentDim, 0.0f);
    q[0] = 2.0f * r.model->qScale[0];
    std::vector<Vec3> p(vm.vertexCount()), nrm(vm.vertexCount());
    BodyTransform xf{r.model->restCom, Quat{}};
    REQUIRE(e.reconstruct(decR.value(), xf, q, p, nrm, false).ok());
    // Linear visual basis = barycentric interpolation of the simulation basis: a visual vertex that
    // coincides with a simulation vertex moves exactly like it.
    std::vector<Vec3> sim(r.model->vertexCount());
    REQUIRE(decR.value().reconstruct(xf, q, sim, false).ok());
    float worst = 0.0f;
    uint32_t matched = 0;
    for (uint32_t v = 0; v < vm.vertexCount() && matched < 50; ++v) {
        for (uint32_t i : r.model->contactProxies) {
            if (length(vm.positions[v] - r.model->mesh.restPositions[i]) < 1e-5f) {
                worst = std::max(worst, length(p[v] - sim[i]));
                ++matched;
                break;
            }
        }
    }
    CHECK(matched > 0u);
    CHECK(worst < 1e-5f);
    for (const Vec3& n : nrm) CHECK(std::fabs(length(n) - 1.0f) < 1e-3f);
}
