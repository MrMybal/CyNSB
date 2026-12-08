// Copyright (c) 2026 CyNSB Contributors
// SPDX-License-Identifier: MIT

#include "cynsb/bake/baker.hpp"

#include "cynsb/core/cpu_session.hpp"
#include "cynsb/core/decoder.hpp"
#include "cynsb/core/energy_net.hpp"
#include "cynsb/core/linalg.hpp"

#include <cynnl/core/thread_pool.hpp>

#if CYNSB_HAS_VULKAN
#include "gpu_trainer.hpp"
#endif

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstdarg>
#include <cstdio>

namespace cynsb::bake {

namespace {

using Clock = std::chrono::steady_clock;

double secondsSince(Clock::time_point t0) {
    return std::chrono::duration<double>(Clock::now() - t0).count();
}

void logf(const BakeConfig& cfg, const char* fmt, ...) {
    if (!cfg.log) {
        return;
    }
    char buf[512];
    va_list args;
    va_start(args, fmt);
    std::vsnprintf(buf, sizeof(buf), fmt, args);
    va_end(args);
    cfg.log(buf);
}

// Local (body-frame) displacements u_i = R^T (x_i - c) - Xbar_i of one frame.
void localDisplacements(const TetMesh& mesh, const Vec3& restCom, const Vec3& com, const Quat& rot,
                        std::span<const Vec3> x, std::span<Vec3> u) {
    const Mat3 rt = transpose(rot.toMat3());
    for (uint32_t i = 0; i < mesh.vertexCount(); ++i) {
        u[i] = mesh.anchored[i] != 0u ? Vec3{} : rt * (x[i] - com) - (mesh.restPositions[i] - restCom);
    }
}

// q = B^T M u
void projectToModes(const NsbModel& m, std::span<const Vec3> u, std::span<float> q) {
    const uint32_t d = m.latentDim;
    std::fill(q.begin(), q.begin() + d, 0.0f);
    for (uint32_t i = 0; i < m.vertexCount(); ++i) {
        if (m.mesh.anchored[i] != 0u) {
            continue;
        }
        m.accumulateVertexVector(i, u[i], q, m.masses[i]);
    }
}

float gaussian(cynnl::Rng& rng) {
    // Box-Muller.
    const float u1 = std::max(rng.nextUniform01(), 1e-7f);
    const float u2 = rng.nextUniform01();
    return std::sqrt(-2.0f * std::log(u1)) * std::cos(6.2831853f * u2);
}

} // namespace

const char* bakeBackendName(BakeBackend b) noexcept {
    switch (b) {
    case BakeBackend::Auto: return "auto";
    case BakeBackend::Cpu: return "cpu";
    case BakeBackend::Gpu: return "gpu";
    }
    return "unknown";
}

bool gpuBackendAvailable() {
#if CYNSB_HAS_VULKAN
    return detail::gpuTrainerAvailable();
#else
    return false;
#endif
}

FemSolverDesc makeFemDesc(const Material& material, uint32_t substeps) {
    FemSolverDesc d;
    d.material = material;
    d.substeps = substeps;
    return d;
}

Result<FemTrajectory> simulateFem(const TetMesh& mesh, const FemSolverDesc& fem, const Scenario& sc, bool freeBody) {
    auto solverR = FemSolver::create(mesh, fem);
    if (!solverR.ok()) {
        return solverR.status();
    }
    FemSolver solver = std::move(solverR).value();
    solver.reset(sc.translation, sc.rotation);
    solver.setRigidVelocity(sc.linearVelocity, sc.angularVelocity);
    FemTrajectory tr;
    tr.scenario = sc;
    tr.vertexCount = mesh.vertexCount();
    tr.positions.reserve(static_cast<size_t>(sc.frames) * tr.vertexCount);
    tr.restVolume = meshVolume(mesh, mesh.restPositions);
    const Vec3 restCom = solver.restCenterOfMass();
    const auto masses = solver.masses();
    Quat q = sc.rotation.normalized();
    std::vector<VertexForce> forces;
    const auto t0 = Clock::now();
    for (uint32_t f = 0; f < sc.frames; ++f) {
        scenarioFrame(sc, f, solver.positions(), solver.colliders(), forces);
        for (const VertexForce& vf : forces) {
            solver.addVertexForce(vf.vertex, vf.force);
        }
        solver.step(sc.frameDt);
        const auto x = solver.positions();
        tr.positions.insert(tr.positions.end(), x.begin(), x.end());
        if (freeBody) {
            const Vec3 c = solver.centerOfMass();
            Mat3 a;
            for (uint32_t i = 0; i < tr.vertexCount; ++i) {
                a += outer(x[i] - c, mesh.restPositions[i] - restCom) * masses[i];
            }
            extractRotation(a, q);
            tr.com.push_back(c);
            tr.rotation.push_back(q);
        } else {
            tr.com.push_back(restCom);
            tr.rotation.push_back(Quat{});
        }
        tr.volume.push_back(meshVolume(mesh, x));
    }
    tr.femSeconds = secondsSince(t0);
    return tr;
}

Result<BakeResult> bake(const BakeConfig& cfg) {
    const auto tStart = Clock::now();
    if (cfg.latentDim < kMinLatentDim || cfg.latentDim > kMaxLatentDim) {
        return Status::error(StatusCode::InvalidArgument, "bake: latentDim must be in [4, 48]");
    }
    if (cfg.trajectories == 0u || cfg.frames == 0u) {
        return Status::error(StatusCode::InvalidArgument, "bake: trajectories and frames must be > 0");
    }
    BakeResult result;
    auto model = std::make_shared<NsbModel>();
    NsbModel& m = *model;
    m.shape = cfg.customMesh ? ShapeKind::Custom : cfg.shape;
    m.mesh = cfg.customMesh ? *cfg.customMesh : makeShapeMesh(cfg.shape);
    m.material = cfg.overrideMaterial ? cfg.material : defaultMaterial(m.shape);
    m.mode = m.mesh.hasAnchors() ? BodyMode::Anchored : BodyMode::Free;
    m.latentDim = cfg.latentDim;
    m.damping = cfg.damping;
    if (cfg.matchFemDissipation) {
        m.damping.beta += cfg.frameDt / static_cast<float>(std::max(cfg.femSubsteps, 1u));
    }
    m.computeMassProperties();
    const uint32_t n = m.vertexCount();
    const uint32_t d = cfg.latentDim;
    const bool freeBody = m.mode == BodyMode::Free;

    // 1. Reference FEM trajectories (bodies in parallel).
    const ShapeKind scenarioShape = m.shape == ShapeKind::Custom ? cfg.shape : m.shape;
    auto scenarios = makeScenarios(scenarioShape, m.mesh, cfg.trajectories, cfg.frames, cfg.seed);
    for (Scenario& sc : scenarios) {
        sc.frameDt = cfg.frameDt;
    }
    const FemSolverDesc femDesc = makeFemDesc(m.material, cfg.femSubsteps);
    result.trajectories.resize(scenarios.size());
    std::vector<Status> femStatus(scenarios.size());
    logf(cfg, "[bake] %s: %u vertices, %u tets, %s body, %u FEM trajectories x %u frames (%u substeps)",
         std::string(shapeKindName(m.shape)).c_str(), n, m.mesh.tetCount(), freeBody ? "free" : "anchored",
         static_cast<uint32_t>(scenarios.size()), cfg.frames, cfg.femSubsteps);
    auto t0 = Clock::now();
    cynnl::parallelFor(static_cast<uint32_t>(scenarios.size()), [&](uint32_t b, uint32_t e, uint32_t) {
        for (uint32_t i = b; i < e; ++i) {
            auto tr = simulateFem(m.mesh, femDesc, scenarios[i], freeBody);
            if (tr.ok()) {
                result.trajectories[i] = std::move(tr).value();
            } else {
                femStatus[i] = tr.status();
            }
        }
    }, 1u);
    for (const Status& st : femStatus) {
        if (!st.ok()) {
            return st;
        }
    }
    result.timings.femSeconds = secondsSince(t0);
    logf(cfg, "[bake] FEM done in %.2f s", result.timings.femSeconds);

    // 2. Snapshots of local displacements.
    t0 = Clock::now();
    const uint32_t stride = std::max(1u, cfg.snapshotStride);
    std::vector<std::pair<uint32_t, uint32_t>> snapIds;
    for (uint32_t t = 0; t < result.trajectories.size(); ++t) {
        for (uint32_t f = 0; f < result.trajectories[t].scenario.frames; f += stride) {
            snapIds.emplace_back(t, f);
        }
    }
    const uint32_t snapCount = static_cast<uint32_t>(snapIds.size());
    const uint32_t dim = 3u * n;
    std::vector<Vec3> snapU(static_cast<size_t>(snapCount) * n);
    std::vector<float> weighted(static_cast<size_t>(snapCount) * dim);
    std::vector<float> sqrtM(n);
    for (uint32_t i = 0; i < n; ++i) {
        sqrtM[i] = std::sqrt(m.masses[i]);
    }
    cynnl::parallelFor(snapCount, [&](uint32_t b, uint32_t e, uint32_t) {
        for (uint32_t s = b; s < e; ++s) {
            const auto [t, f] = snapIds[s];
            const FemTrajectory& tr = result.trajectories[t];
            std::span<Vec3> u(snapU.data() + static_cast<size_t>(s) * n, n);
            localDisplacements(m.mesh, m.restCom, tr.com[f], tr.rotation[f], tr.frame(f), u);
            float* w = weighted.data() + static_cast<size_t>(s) * dim;
            for (uint32_t i = 0; i < n; ++i) {
                w[3 * i + 0] = sqrtM[i] * u[i].x;
                w[3 * i + 1] = sqrtM[i] * u[i].y;
                w[3 * i + 2] = sqrtM[i] * u[i].z;
            }
        }
    }, 16u);

    // 3. Mass-weighted PCA with the rigid modes projected out (free bodies).
    std::vector<double> rigid;
    uint32_t rigidCount = 0;
    if (freeBody) {
        rigid.assign(static_cast<size_t>(6) * dim, 0.0);
        for (uint32_t i = 0; i < n; ++i) {
            const Vec3d xb = Vec3d(m.restLocal(i));
            const double s = sqrtM[i];
            for (uint32_t a = 0; a < 3; ++a) {
                rigid[static_cast<size_t>(a) * dim + 3 * i + a] = s;
                Vec3d e{};
                e[static_cast<int>(a)] = 1.0;
                const Vec3d r = cross(e, xb) * s;
                rigid[static_cast<size_t>(3 + a) * dim + 3 * i + 0] = r.x;
                rigid[static_cast<size_t>(3 + a) * dim + 3 * i + 1] = r.y;
                rigid[static_cast<size_t>(3 + a) * dim + 3 * i + 2] = r.z;
            }
        }
        orthonormalizeColumns(rigid, dim, 6u);
        rigidCount = 6u;
    }
    PcaResult pca = principalComponents(weighted, dim, snapCount, d, 14u, cfg.seed, rigid, rigidCount);
    if (pca.k < d) {
        return Status::error(StatusCode::InvalidArgument, "bake: not enough snapshots for the requested latentDim");
    }
    // Anchored vertices never move: clear their rows and re-orthonormalize.
    for (uint32_t i = 0; i < n; ++i) {
        if (m.mesh.anchored[i] != 0u) {
            for (uint32_t k = 0; k < d; ++k) {
                for (uint32_t a = 0; a < 3; ++a) {
                    pca.basis[static_cast<size_t>(k) * dim + 3 * i + a] = 0.0;
                }
            }
        }
    }
    orthonormalizeColumns(pca.basis, dim, d, rigid, rigidCount, cfg.seed + 5u);
    for (uint32_t i = 0; i < n; ++i) {
        if (m.mesh.anchored[i] != 0u) {
            for (uint32_t k = 0; k < d; ++k) {
                for (uint32_t a = 0; a < 3; ++a) {
                    pca.basis[static_cast<size_t>(k) * dim + 3 * i + a] = 0.0;
                }
            }
        }
    }
    double explained = 0.0;
    for (double v : pca.variance) {
        explained += v;
    }
    m.stats.explainedVariance = pca.totalVariance > 0.0 ? static_cast<float>(explained / pca.totalVariance) : 1.0f;

    // B = M^-1/2 Phi (mass-orthonormal), stored (i, axis, k).
    std::vector<double> bd(static_cast<size_t>(n) * 3u * d, 0.0);
    for (uint32_t i = 0; i < n; ++i) {
        const double inv = sqrtM[i] > 0.0f ? 1.0 / sqrtM[i] : 0.0;
        for (uint32_t a = 0; a < 3; ++a) {
            for (uint32_t k = 0; k < d; ++k) {
                bd[(static_cast<size_t>(i) * 3u + a) * d + k] = pca.basis[static_cast<size_t>(k) * dim + 3 * i + a] * inv;
            }
        }
    }

    // 4. Reduced linear stiffness. B^T K B freezes every out-of-subspace component; the FEM relaxes
    // them (strongly so in bending with linear tets: "locking"), so we use the statically condensed
    // stiffness instead: the minimum elastic energy of a displacement whose projection is q,
    //     K_eff = S^-1,  S = B^T M K^-1 M B  (d PCG solves of the rest stiffness K).
    const auto rest = computeTetRest(m.mesh);
    const Aabb box = computeAabb(m.mesh.restPositions);
    const double size = std::max({box.hi.x - box.lo.x, box.hi.y - box.lo.y, box.hi.z - box.lo.z});
    std::vector<double> kFrozen(static_cast<size_t>(d) * d, 0.0), sMat(static_cast<size_t>(d) * d, 0.0);
    // Free bodies: K is singular (rigid modes, M-orthogonal to B): a tiny mass shift makes the
    // solves well posed without changing B^T M K^-1 M B measurably.
    double shift = 0.0;
    if (freeBody) {
        std::vector<Vec3d> bj(n), kb(n);
        double tr = 0.0;
        for (uint32_t j = 0; j < d; ++j) {
            for (uint32_t i = 0; i < n; ++i) {
                bj[i] = Vec3d{bd[(i * 3u + 0) * d + j], bd[(i * 3u + 1) * d + j], bd[(i * 3u + 2) * d + j]};
            }
            restStiffnessProduct(m.mesh, rest, m.material, bj, kb);
            for (uint32_t i = 0; i < n; ++i) {
                tr += dot(bj[i], kb[i]);
            }
        }
        shift = 1e-6 * tr / d;
    }
    std::atomic<uint32_t> unconverged{0};
    std::vector<double> yAll(static_cast<size_t>(n) * 3u * d, 0.0); // K^-1 M B, (i, axis, j)
    cynnl::parallelFor(d, [&](uint32_t b, uint32_t e, uint32_t) {
        std::vector<Vec3d> bj(n), kb(n), f(n), y(n);
        for (uint32_t j = b; j < e; ++j) {
            for (uint32_t i = 0; i < n; ++i) {
                bj[i] = Vec3d{bd[(i * 3u + 0) * d + j], bd[(i * 3u + 1) * d + j], bd[(i * 3u + 2) * d + j]};
                f[i] = bj[i] * static_cast<double>(m.masses[i]);
            }
            restStiffnessProduct(m.mesh, rest, m.material, bj, kb);
            if (solveRestStiffness(m.mesh, rest, m.material, f, y, 1e-10, 100000u, shift, m.masses) > 1e-6) {
                ++unconverged;
            }
            for (uint32_t i = 0; i < n; ++i) {
                for (uint32_t a = 0; a < 3; ++a) {
                    yAll[(static_cast<size_t>(i) * 3u + a) * d + j] = y[i][static_cast<int>(a)];
                }
            }
            for (uint32_t k = 0; k < d; ++k) {
                double kf = 0.0, sv = 0.0;
                for (uint32_t i = 0; i < n; ++i) {
                    if (m.mesh.anchored[i] != 0u) {
                        continue;
                    }
                    const Vec3d bk{bd[(i * 3u + 0) * d + k], bd[(i * 3u + 1) * d + k], bd[(i * 3u + 2) * d + k]};
                    kf += dot(bk, kb[i]);
                    sv += static_cast<double>(m.masses[i]) * dot(bk, y[i]);
                }
                kFrozen[static_cast<size_t>(k) * d + j] = kf;
                sMat[static_cast<size_t>(k) * d + j] = sv;
            }
        }
    }, 1u);
    if (unconverged > 0u) {
        logf(cfg, "[bake] warning: %u rest-stiffness solves did not reach 1e-6", unconverged.load());
    }
    std::vector<double> kr(static_cast<size_t>(d) * d, 0.0);
    {
        for (uint32_t a = 0; a < d; ++a) {
            for (uint32_t b2 = a + 1; b2 < d; ++b2) {
                const double sv = 0.5 * (sMat[static_cast<size_t>(a) * d + b2] + sMat[static_cast<size_t>(b2) * d + a]);
                sMat[static_cast<size_t>(a) * d + b2] = sMat[static_cast<size_t>(b2) * d + a] = sv;
            }
        }
        std::vector<double> sv, se;
        symmetricEigen(sMat, d, sv, se);
        const double floor = 1e-12 * std::max(sv.front(), 1e-300);
        for (uint32_t r = 0; r < d; ++r) {
            for (uint32_t c = 0; c < d; ++c) {
                double acc = 0.0;
                for (uint32_t k = 0; k < d; ++k) {
                    acc += se[static_cast<size_t>(r) * d + k] * se[static_cast<size_t>(c) * d + k] / std::max(sv[k], floor);
                }
                kr[static_cast<size_t>(r) * d + c] = acc;
            }
        }
        if (!cfg.condenseStiffness) {
            kr = kFrozen;
        }
    }
    // Condensed displacement modes U_c = K^-1 M B K_eff (B^T M U_c = I, U_c^T K U_c = K_eff): the
    // reduced potential E_red(q) = E_SNH(X + U_c q) is an exact potential of q whose Hessian at rest
    // is K_eff; its non-linear part is what the energy network learns.
    std::vector<double> uc(static_cast<size_t>(n) * 3u * d, 0.0);
    for (size_t row = 0; row < static_cast<size_t>(n) * 3u; ++row) {
        for (uint32_t k = 0; k < d; ++k) {
            double acc = 0.0;
            if (cfg.condenseStiffness) {
                for (uint32_t j = 0; j < d; ++j) {
                    acc += yAll[row * d + j] * kr[static_cast<size_t>(j) * d + k];
                }
            } else {
                acc = bd[row * d + k];
            }
            uc[row * d + k] = acc;
        }
    }
    std::vector<double> evals, evecs;
    symmetricEigen(kr, d, evals, evecs);
    // K_eff is SPD; the floor only guards against round-off (a relative floor must stay far below
    // the frequency spread of real meshes: omega^2 spans 4-5 decades on a slender beam).
    const double omega2Floor = std::max(1e-6, 1e-12 * evals.front());
    // Ascending order (lowest frequency first).
    m.omega2.resize(d);
    m.basis.assign(static_cast<size_t>(n) * 3u * d, 0.0f);
    for (uint32_t k = 0; k < d; ++k) {
        const uint32_t src = d - 1u - k;
        m.omega2[k] = static_cast<float>(std::max(omega2Floor, evals[src]));
        for (uint32_t row = 0; row < n * 3u; ++row) {
            double acc = 0.0;
            for (uint32_t j = 0; j < d; ++j) {
                acc += bd[static_cast<size_t>(row) * d + j] * evecs[static_cast<size_t>(j) * d + src];
            }
            m.basis[static_cast<size_t>(row) * d + k] = static_cast<float>(acc);
        }
    }
    // Gravity moments G(k, axis) = sum_i m_i B_i[axis][k].
    m.gravityMoments.assign(static_cast<size_t>(d) * 3u, 0.0f);
    for (uint32_t i = 0; i < n; ++i) {
        for (uint32_t a = 0; a < 3; ++a) {
            for (uint32_t k = 0; k < d; ++k) {
                m.gravityMoments[static_cast<size_t>(k) * 3u + a] +=
                    m.masses[i] * m.basis[(static_cast<size_t>(i) * 3u + a) * d + k];
            }
        }
    }
    if (freeBody) {
        // Exactly zero by construction (basis mass-orthogonal to translations): remove round-off.
        std::fill(m.gravityMoments.begin(), m.gravityMoments.end(), 0.0f);
    }

    // Condensed modes in the modal coordinates (U_c' = U_c V).
    std::vector<float> ucModal(static_cast<size_t>(n) * 3u * d);
    for (size_t row = 0; row < static_cast<size_t>(n) * 3u; ++row) {
        for (uint32_t k = 0; k < d; ++k) {
            const uint32_t src = d - 1u - k;
            double acc = 0.0;
            for (uint32_t j = 0; j < d; ++j) {
                acc += uc[row * d + j] * evecs[static_cast<size_t>(j) * d + src];
            }
            ucModal[row * d + k] = static_cast<float>(acc);
        }
    }

    // Modal coordinates of every snapshot and their scales.
    std::vector<float> snapQ(static_cast<size_t>(snapCount) * d);
    cynnl::parallelFor(snapCount, [&](uint32_t b, uint32_t e, uint32_t) {
        for (uint32_t s = b; s < e; ++s) {
            projectToModes(m, std::span<const Vec3>(snapU.data() + static_cast<size_t>(s) * n, n),
                           std::span<float>(snapQ.data() + static_cast<size_t>(s) * d, d));
        }
    }, 64u);
    m.qScale.assign(d, 0.0f);
    {
        std::vector<double> acc(d, 0.0);
        for (uint32_t s = 0; s < snapCount; ++s) {
            for (uint32_t k = 0; k < d; ++k) {
                const double v = snapQ[static_cast<size_t>(s) * d + k];
                acc[k] += v * v;
            }
        }
        double maxRms = 0.0;
        for (uint32_t k = 0; k < d; ++k) {
            acc[k] = std::sqrt(acc[k] / snapCount);
            maxRms = std::max(maxRms, acc[k]);
        }
        for (uint32_t k = 0; k < d; ++k) {
            m.qScale[k] = static_cast<float>(std::max(acc[k], std::max(1e-3 * maxRms, 1e-9)));
        }
    }
    m.stats.snapshotCount = snapCount;
    m.stats.trajectoryCount = static_cast<uint32_t>(result.trajectories.size());
    result.timings.pcaSeconds = secondsSince(t0);
    logf(cfg, "[bake] PCA d=%u: explained variance %.5f, omega in [%.2f, %.2f] rad/s (%.2f s)", d,
         m.stats.explainedVariance, std::sqrt(m.omega2.front()), std::sqrt(m.omega2.back()), result.timings.pcaSeconds);

    // Network normalization.
    m.positionCenter = (box.lo + box.hi) * 0.5f;
    m.positionScale = std::max(1e-6f, 0.5f * static_cast<float>(size));

    // Decide the training backend.
    BakeBackend backend = cfg.backend;
    if (backend == BakeBackend::Auto) {
        backend = gpuBackendAvailable() ? BakeBackend::Gpu : BakeBackend::Cpu;
    } else if (backend == BakeBackend::Gpu && !gpuBackendAvailable()) {
        return Status::error(StatusCode::Unsupported, "bake: --backend gpu requested but no Vulkan device / build");
    }
    result.backendUsed = backend;
    m.stats.backendGpu = backend == BakeBackend::Gpu ? 1u : 0u;

    // 5. Residual decoder.
    t0 = Clock::now();
    std::vector<uint32_t> movable;
    for (uint32_t i = 0; i < n; ++i) {
        if (m.mesh.anchored[i] == 0u) {
            movable.push_back(i);
        }
    }
    if (cfg.trainDecoder && cfg.decoderSteps > 0u && !movable.empty()) {
        double r2 = 0.0;
        uint64_t cnt = 0;
        for (uint32_t s = 0; s < snapCount; ++s) {
            const float* q = snapQ.data() + static_cast<size_t>(s) * d;
            for (uint32_t i : movable) {
                const Vec3 r = snapU[static_cast<size_t>(s) * n + i] - m.linearDisplacement(i, std::span<const float>(q, d));
                r2 += dot(Vec3d(r), Vec3d(r));
                ++cnt;
            }
        }
        const double rms = std::sqrt(r2 / std::max<uint64_t>(1, 3 * cnt));
        if (rms > 1e-7) {
            m.residualScale = static_cast<float>(rms);
            const cynnl::NetworkConfig netCfg =
                makeDecoderNetworkConfig(d, cfg.decoderWidth, cfg.decoderLayers, cfg.seed + 11u);
            auto netR = cynnl::CpuNetwork::create(netCfg);
            if (!netR.ok()) {
                return netR.status();
            }
            m.decoder = std::move(netR).value();
            const uint32_t stride2 = d + 3u;
            auto makeBatch = [&](uint32_t step, uint32_t batch, std::span<float> in, std::span<float> tgt) {
                cynnl::Rng rng(cfg.seed * 1315423911ull + step * 2654435761ull + 17u);
                for (uint32_t b = 0; b < batch; ++b) {
                    const uint32_t s = rng.nextU32() % snapCount;
                    const uint32_t i = movable[rng.nextU32() % movable.size()];
                    const float* q = snapQ.data() + static_cast<size_t>(s) * d;
                    float* row = in.data() + static_cast<size_t>(b) * stride2;
                    for (uint32_t k = 0; k < d; ++k) {
                        row[k] = q[k] / m.qScale[k];
                    }
                    const Vec3 p = m.normalizedPosition(m.mesh.restPositions[i]);
                    row[d] = p.x;
                    row[d + 1u] = p.y;
                    row[d + 2u] = p.z;
                    const Vec3 r = (snapU[static_cast<size_t>(s) * n + i] - m.linearDisplacement(i, std::span<const float>(q, d))) *
                                   (1.0f / m.residualScale);
                    tgt[static_cast<size_t>(b) * 3u + 0] = r.x;
                    tgt[static_cast<size_t>(b) * 3u + 1] = r.y;
                    tgt[static_cast<size_t>(b) * 3u + 2] = r.z;
                }
            };
            bool trained = false;
#if CYNSB_HAS_VULKAN
            if (backend == BakeBackend::Gpu) {
                std::string device;
                Status st = detail::trainNetworkGpu(m.decoder, makeBatch, cfg.decoderSteps, cfg.decoderBatch, cfg.log, &device);
                if (!st.ok()) {
                    return st;
                }
                logf(cfg, "[bake] decoder trained on GPU (%s)", device.c_str());
                trained = true;
            }
#endif
            if (!trained) {
                std::vector<float> in(static_cast<size_t>(cfg.decoderBatch) * stride2);
                std::vector<float> tgt(static_cast<size_t>(cfg.decoderBatch) * 3u);
                for (uint32_t step = 0; step < cfg.decoderSteps; ++step) {
                    makeBatch(step, cfg.decoderBatch, in, tgt);
                    auto loss = m.decoder.tryTrainStep(in, tgt, cfg.decoderBatch);
                    if (!loss.ok()) {
                        return loss.status();
                    }
                    if (cfg.log && (step % 500u == 0u || step + 1u == cfg.decoderSteps)) {
                        logf(cfg, "[bake] decoder step %u/%u loss %.5f", step + 1u, cfg.decoderSteps, loss.value());
                    }
                }
            }
            m.hasDecoder = true;
            m.stats.decoderSteps = cfg.decoderSteps;
        }
    }
    result.timings.decoderSeconds = secondsSince(t0);

    // 6. Neural energy (Sobolev training on projected FEM forces).
    t0 = Clock::now();
    if (cfg.trainEnergy && cfg.energySteps > 0u && cfg.energySamples > 0u) {
        const uint32_t ns = cfg.energySamples;
        std::vector<float> sampleQ(static_cast<size_t>(ns) * d);
        {
            // Thirds: training coordinates, jittered ones, and a far field (2 sigma per mode) so the
            // learned energy stays faithful wherever the clamped dynamics can go.
            cynnl::Rng rng(cfg.seed + 101u);
            for (uint32_t s = 0; s < ns; ++s) {
                const uint32_t src = rng.nextU32() % snapCount;
                for (uint32_t k = 0; k < d; ++k) {
                    float v = snapQ[static_cast<size_t>(src) * d + k];
                    if (s % 3u == 1u) {
                        v += cfg.energyJitter * m.qScale[k] * gaussian(rng);
                    } else if (s % 3u == 2u) {
                        v = cfg.energyFarField * m.qScale[k] * gaussian(rng);
                    }
                    sampleQ[static_cast<size_t>(s) * d + k] = v;
                }
            }
        }
        // Exact targets g(q) = U_c^T dE_SNH/dx (X + U_c q).
        std::vector<float> sampleG(static_cast<size_t>(ns) * d);
        cynnl::parallelFor(ns, [&](uint32_t b, uint32_t e, uint32_t) {
            std::vector<Vec3d> x(n), g(n);
            for (uint32_t s = b; s < e; ++s) {
                const float* q = sampleQ.data() + static_cast<size_t>(s) * d;
                for (uint32_t i = 0; i < n; ++i) {
                    Vec3d u{};
                    for (uint32_t a = 0; a < 3; ++a) {
                        const float* row = ucModal.data() + (static_cast<size_t>(i) * 3u + a) * d;
                        double acc = 0.0;
                        for (uint32_t k = 0; k < d; ++k) {
                            acc += static_cast<double>(row[k]) * q[k];
                        }
                        u[static_cast<int>(a)] = acc;
                    }
                    x[i] = Vec3d(m.mesh.restPositions[i]) + u;
                }
                elasticEnergyGradient(m.mesh, rest, std::span<const Vec3d>(x), m.material, std::span<Vec3d>(g));
                float* out = sampleG.data() + static_cast<size_t>(s) * d;
                for (uint32_t k = 0; k < d; ++k) {
                    double acc = 0.0;
                    for (uint32_t i = 0; i < n; ++i) {
                        if (m.mesh.anchored[i] != 0u) {
                            continue;
                        }
                        for (uint32_t a = 0; a < 3; ++a) {
                            acc += static_cast<double>(ucModal[(static_cast<size_t>(i) * 3u + a) * d + k]) * g[i][static_cast<int>(a)];
                        }
                    }
                    out[k] = static_cast<float>(acc);
                }
            }
        }, 8u);
        // Non-linear part and its normalized form.
        std::vector<float> gHat(static_cast<size_t>(ns) * d);
        std::vector<float> gFull(static_cast<size_t>(ns) * d);
        double sq = 0.0;
        for (uint32_t s = 0; s < ns; ++s) {
            for (uint32_t k = 0; k < d; ++k) {
                const size_t idx = static_cast<size_t>(s) * d + k;
                const float full = sampleG[idx];
                const float gnl = full - m.omega2[k] * sampleQ[idx];
                gFull[idx] = full;
                gHat[idx] = gnl * m.qScale[k];
                sq += static_cast<double>(gHat[idx]) * gHat[idx];
            }
        }
        const double scale = std::sqrt(sq / (static_cast<double>(ns) * d));
        if (scale > 1e-12) {
            m.energyScale = static_cast<float>(scale);
            for (float& v : gHat) {
                v = static_cast<float>(v / scale);
            }
            auto netR = cynnl::CpuNetwork::create(makeEnergyNetworkConfig(d, cfg.energyWidth, cfg.energyLayers, cfg.seed + 23u));
            if (!netR.ok()) {
                return netR.status();
            }
            m.energy = std::move(netR).value();
            const uint32_t pairs = std::max(1u, cfg.energyPairs);
            const float eps = cfg.sobolevEpsilon;
            std::vector<float> in(static_cast<size_t>(2u * pairs) * d), out(2u * pairs), dl(2u * pairs);
            std::vector<uint32_t> ids(pairs);
            std::vector<float> dirDot(pairs);
            cynnl::Rng rng(cfg.seed + 202u);
            for (uint32_t step = 0; step < cfg.energySteps; ++step) {
                for (uint32_t p = 0; p < pairs; ++p) {
                    const uint32_t s = rng.nextU32() % ns;
                    ids[p] = s;
                    float dir[kMaxLatentDim];
                    float nrm = 0.0f;
                    for (uint32_t k = 0; k < d; ++k) {
                        dir[k] = gaussian(rng);
                        nrm += dir[k] * dir[k];
                    }
                    nrm = 1.0f / std::sqrt(std::max(nrm, 1e-12f));
                    float dd = 0.0f;
                    float* plus = in.data() + static_cast<size_t>(2u * p) * d;
                    float* minus = plus + d;
                    for (uint32_t k = 0; k < d; ++k) {
                        dir[k] *= nrm;
                        const float qh = sampleQ[static_cast<size_t>(s) * d + k] / m.qScale[k];
                        plus[k] = qh + eps * dir[k];
                        minus[k] = qh - eps * dir[k];
                        dd += dir[k] * gHat[static_cast<size_t>(s) * d + k];
                    }
                    dirDot[p] = dd;
                }
                Status st = m.energy.tryInfer(in, out, 2u * pairs, false);
                if (!st.ok()) {
                    return st;
                }
                double loss = 0.0;
                for (uint32_t p = 0; p < pairs; ++p) {
                    const float r = (out[2u * p] - out[2u * p + 1u]) / (2.0f * eps) - dirDot[p];
                    loss += static_cast<double>(r) * r;
                    const float g = r / (eps * static_cast<float>(pairs));
                    dl[2u * p] = g;
                    dl[2u * p + 1u] = -g;
                }
                loss /= pairs;
                auto tr = m.energy.trainStepFromOutputGrad(in, dl, 2u * pairs, 0u, 1.0f, static_cast<float>(loss));
                if (!tr.ok() && tr.status().code != StatusCode::OutOfRange) {
                    return tr.status();
                }
                if (cfg.log && (step % 500u == 0u || step + 1u == cfg.energySteps)) {
                    logf(cfg, "[bake] energy step %u/%u directional loss %.5f", step + 1u, cfg.energySteps, loss);
                }
            }
            m.hasEnergy = true;
            m.refreshEnergyAtRest();
            m.stats.energySteps = cfg.energySteps;
            // Relative error of the reduced elastic force (linear + neural vs FEM targets), measured
            // on normalized modes (force x qScale: the work of one standard deviation), the space
            // the network is trained in.
            EnergyEvaluator ev(m);
            double num = 0.0, den = 0.0, numLin = 0.0;
            std::vector<float> grad(d);
            for (uint32_t s = 0; s < ns; ++s) {
                const float* q = sampleQ.data() + static_cast<size_t>(s) * d;
                (void)ev.evaluate(std::span<const float>(q, d), grad);
                for (uint32_t k = 0; k < d; ++k) {
                    const double w = m.qScale[k];
                    const double exact = gFull[static_cast<size_t>(s) * d + k] * w;
                    const double lin = m.omega2[k] * q[k] * w;
                    const double nl = grad[k] * w;
                    num += (lin + nl - exact) * (lin + nl - exact);
                    numLin += (lin - exact) * (lin - exact);
                    den += exact * exact;
                }
            }
            const float errNeural = den > 0.0 ? static_cast<float>(std::sqrt(num / den)) : 0.0f;
            m.stats.linearForceRelError = den > 0.0 ? static_cast<float>(std::sqrt(numLin / den)) : 0.0f;
            logf(cfg, "[bake] reduced force rel. error: linear-only %.4f -> linear+neural %.4f",
                 m.stats.linearForceRelError, errNeural);
            // Validation gate: a network that does not clearly beat the linear model is dropped
            // (the dynamics then uses the exact quadratic energy of the condensed stiffness).
            if (!(errNeural < cfg.energyAcceptRatio * m.stats.linearForceRelError)) {
                logf(cfg, "[bake] energy network rejected (no gain over the linear stiffness)");
                m.hasEnergy = false;
                m.energy = cynnl::CpuNetwork{};
                m.energyScale = 0.0f;
                m.refreshEnergyAtRest();
                m.stats.energySteps = 0;
                m.stats.energyForceRelError = m.stats.linearForceRelError;
            } else {
                m.stats.energyForceRelError = errNeural;
            }
        }
    }
    result.timings.energySeconds = secondsSince(t0);

    // 7. Statistics of the decoder on the training trajectories.
    if (Status st = m.validate(); !st.ok()) {
        return st;
    }
    {
        auto pe = projectionError(model, result.trajectories);
        if (!pe.ok()) {
            return pe.status();
        }
        m.stats.decoderRmsLinearMm = pe.value().rmsLinearMm;
        m.stats.decoderRmsFullMm = pe.value().rmsFullMm;
        m.stats.decoderMaxFullMm = pe.value().maxFullMm;
        logf(cfg, "[bake] projection error: linear %.3f mm, linear+residual %.3f mm (max %.3f mm)",
             pe.value().rmsLinearMm, pe.value().rmsFullMm, pe.value().maxFullMm);
    }

    // 8. Contact restitution: grid search of the Poisson coefficient that best reproduces the FEM
    // rollouts (linear dynamics; only trajectories with contacts discriminate).
    const size_t gateCount = std::min<size_t>(std::max<uint32_t>(cfg.rolloutGateTrajectories, 1u),
                                              result.trajectories.size());
    if (cfg.calibrateRestitution && gateCount > 0 && !m.contactProxies.empty()) {
        const bool hadEnergy = m.hasEnergy;
        m.hasEnergy = false;
        float bestE = 0.0f;
        double bestErr = 0.0;
        for (int step = 0; step <= 9; ++step) {
            m.contactRestitution = 0.1f * static_cast<float>(step);
            double err = 0.0;
            for (size_t t = 0; t < gateCount; ++t) {
                auto rc = compareRollout(model, result.trajectories[t], StepperDesc{}, false);
                if (!rc.ok()) {
                    m.hasEnergy = hadEnergy;
                    return rc.status();
                }
                // Window of the first second: later bounces are chaotic (any restitution
                // mismatch shifts every following impact) and would only add noise.
                const auto& rms = rc.value().rmsErrorMm;
                const size_t window = std::min<size_t>(rms.size(), static_cast<size_t>(std::ceil(1.0f / cfg.frameDt)));
                double acc = 0.0;
                for (size_t f = 0; f < window; ++f) {
                    acc += rms[f];
                }
                err += rc.value().finite && window > 0 ? acc / static_cast<double>(window) : 1e30;
            }
            if (step == 0 || err < 0.98 * bestErr) {
                bestErr = err;
                bestE = m.contactRestitution;
            }
        }
        m.contactRestitution = bestE;
        m.hasEnergy = hadEnergy;
        logf(cfg, "[bake] contact restitution %.1f (mean RMS over the first second of %zu rollouts: %.3f mm)", bestE,
             gateCount, bestErr / static_cast<double>(gateCount));
    }

    // 9. Rollout gate: the energy network is integrated explicitly by the stepper; a stiffening
    // non-linear force can degrade long rollouts even when its pointwise error is small. Replay a
    // few training trajectories with and without it and keep it only when it clearly helps.
    if (m.hasEnergy && cfg.rolloutGate && !result.trajectories.empty()) {
        const size_t count = std::min<size_t>(std::max<uint32_t>(cfg.rolloutGateTrajectories, 1u),
                                              result.trajectories.size());
        double errWith = 0.0, errWithout = 0.0;
        bool stableWith = true;
        for (int pass = 0; pass < 2; ++pass) {
            m.hasEnergy = pass == 0;
            for (size_t t = 0; t < count; ++t) {
                auto rc = compareRollout(model, result.trajectories[t], StepperDesc{}, false);
                if (!rc.ok()) {
                    m.hasEnergy = true;
                    return rc.status();
                }
                const RolloutComparison& c = rc.value();
                const double e = c.finite ? c.meanRmsMm : 1e30;
                if (pass == 0) {
                    errWith += e;
                    stableWith = stableWith && c.finite && c.maxVolumeRatio < 1.5f && c.minVolumeRatio > 0.5f;
                } else {
                    errWithout += e;
                }
            }
        }
        errWith /= static_cast<double>(count);
        errWithout /= static_cast<double>(count);
        logf(cfg, "[bake] rollout gate (%zu trajectories): mean RMS %.3f mm with energy, %.3f mm linear only",
             count, errWith, errWithout);
        if (stableWith && errWith < cfg.rolloutAcceptRatio * errWithout) {
            m.hasEnergy = true;
        } else {
            logf(cfg, "[bake] energy network rejected by the rollout gate");
            m.hasEnergy = false;
            m.energy = cynnl::CpuNetwork{};
            m.energyScale = 0.0f;
            m.refreshEnergyAtRest();
            m.stats.energySteps = 0;
            m.stats.energyForceRelError = m.stats.linearForceRelError;
        }
    }
    result.timings.totalSeconds = secondsSince(tStart);
    result.model = std::move(model);
    return result;
}

Result<ProjectionError> projectionError(std::shared_ptr<const NsbModel> model, std::span<const FemTrajectory> trajectories) {
    auto decR = SubspaceDecoder::create(model, model->vertexCount());
    if (!decR.ok()) {
        return decR.status();
    }
    SubspaceDecoder dec = std::move(decR).value();
    const NsbModel& m = *model;
    const uint32_t n = m.vertexCount();
    std::vector<Vec3> u(n), lin(n), full(n);
    std::vector<float> q(m.latentDim);
    double sLin = 0.0, sFull = 0.0, maxFull = 0.0;
    uint64_t cnt = 0;
    for (const FemTrajectory& tr : trajectories) {
        for (uint32_t f = 0; f < tr.scenario.frames; ++f) {
            localDisplacements(m.mesh, m.restCom, tr.com[f], tr.rotation[f], tr.frame(f), u);
            projectToModes(m, u, q);
            Status st = dec.decodeDisplacements(q, lin, false);
            if (!st.ok()) return st;
            st = dec.decodeDisplacements(q, full, true);
            if (!st.ok()) return st;
            for (uint32_t i = 0; i < n; ++i) {
                if (m.mesh.anchored[i] != 0u) {
                    continue;
                }
                const double el = length(Vec3d(u[i] - lin[i]));
                const double ef = length(Vec3d(u[i] - full[i]));
                sLin += el * el;
                sFull += ef * ef;
                maxFull = std::max(maxFull, ef);
                ++cnt;
            }
        }
    }
    ProjectionError pe;
    if (cnt > 0) {
        pe.rmsLinearMm = static_cast<float>(1000.0 * std::sqrt(sLin / cnt));
        pe.rmsFullMm = static_cast<float>(1000.0 * std::sqrt(sFull / cnt));
        pe.maxFullMm = static_cast<float>(1000.0 * maxFull);
    }
    return pe;
}

Result<RolloutComparison> compareRollout(std::shared_ptr<const NsbModel> model, const FemTrajectory& reference,
                                         const StepperDesc& stepper, bool withResidual) {
    CpuSessionDesc sd;
    sd.stepper = stepper;
    sd.parallelBodies = false;
    auto sessR = CpuNsbSession::create(model, sd);
    if (!sessR.ok()) {
        return sessR.status();
    }
    CpuNsbSession session = std::move(sessR).value();
    const NsbModel& m = *model;
    const Scenario& sc = reference.scenario;
    BodyDesc bd;
    bd.transform.position = m.restCom + sc.translation;
    bd.transform.rotation = sc.rotation.normalized();
    bd.linearVelocity = sc.linearVelocity;
    bd.angularVelocity = sc.angularVelocity;
    auto bodyR = session.addBody(bd);
    if (!bodyR.ok()) {
        return bodyR.status();
    }
    const BodyHandle body = bodyR.value();
    const uint32_t n = m.vertexCount();
    std::vector<Vec3> linear(n), full(n);
    std::vector<VertexForce> forces;
    RolloutComparison rc;
    rc.frames = sc.frames;
    rc.rmsErrorMm.reserve(sc.frames);
    double sum = 0.0, stepSeconds = 0.0;
    double femMinVol = 1.0;
    uint32_t femMinFrame = 0;
    for (uint32_t f = 0; f < sc.frames; ++f) {
        const double fv = reference.volume[f] / reference.restVolume;
        if (fv < femMinVol) {
            femMinVol = fv;
            femMinFrame = f;
        }
    }
    rc.femMinVolumeRatio = static_cast<float>(femMinVol);
    rc.worstFrame = femMinFrame;
    for (uint32_t f = 0; f < sc.frames; ++f) {
        Status st = session.reconstruct(body, linear, false);
        if (!st.ok()) return st;
        scenarioFrame(sc, f, linear, session.colliders(), forces);
        for (const VertexForce& vf : forces) {
            session.addVertexForce(body, vf.vertex, vf.force);
        }
        const auto t0 = Clock::now();
        st = session.step(sc.frameDt);
        stepSeconds += secondsSince(t0);
        if (!st.ok()) return st;
        st = session.reconstruct(body, full, withResidual);
        if (!st.ok()) return st;
        const auto ref = reference.frame(f);
        double e2 = 0.0;
        for (uint32_t i = 0; i < n; ++i) {
            const Vec3d dv = Vec3d(full[i]) - Vec3d(ref[i]);
            if (!std::isfinite(dv.x + dv.y + dv.z)) {
                rc.finite = false;
            }
            e2 += dot(dv, dv);
        }
        const float rms = static_cast<float>(1000.0 * std::sqrt(e2 / n));
        rc.rmsErrorMm.push_back(rms);
        sum += rms;
        rc.maxRmsMm = std::max(rc.maxRmsMm, rms);
        const double vr = meshVolume(m.mesh, full) / reference.restVolume;
        rc.minVolumeRatio = std::min(rc.minVolumeRatio, static_cast<float>(vr));
        rc.maxVolumeRatio = std::max(rc.maxVolumeRatio, static_cast<float>(vr));
        if (f == femMinFrame) {
            rc.worstFramePositions = full;
        }
        if (f + 1u == sc.frames) {
            const ReducedState* s = session.state(body);
            Vec3d c{};
            for (uint32_t i = 0; i < n; ++i) {
                c += Vec3d(full[i]) * static_cast<double>(m.masses[i]);
            }
            c = c / static_cast<double>(m.totalMass);
            (void)s;
            rc.finalComErrorMm = static_cast<float>(1000.0 * length(c - Vec3d(reference.com[f])));
        }
    }
    rc.meanRmsMm = static_cast<float>(sum / std::max<uint32_t>(1u, sc.frames));
    rc.reducedSecondsPerStep = stepSeconds / std::max<uint32_t>(1u, sc.frames);
    rc.femSecondsPerStep = reference.femSeconds / std::max<uint32_t>(1u, sc.frames);
    return rc;
}

} // namespace cynsb::bake
