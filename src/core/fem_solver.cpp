// Copyright (c) 2026 CyNSB Contributors
// SPDX-License-Identifier: MIT

#include "cynsb/core/fem_solver.hpp"

#include <cynnl/core/thread_pool.hpp>

#include <algorithm>
#include <cmath>

namespace cynsb {

Result<FemSolver> FemSolver::create(const TetMesh& mesh, const FemSolverDesc& desc) {
    if (mesh.restPositions.empty() || mesh.tets.empty()) {
        return Status::error(StatusCode::InvalidArgument, "FemSolver: empty tet mesh");
    }
    if (!(desc.material.youngModulus > 0.0f) || !(desc.material.density > 0.0f) ||
        !(desc.material.poissonRatio >= 0.0f && desc.material.poissonRatio < 0.5f)) {
        return Status::error(StatusCode::InvalidArgument, "FemSolver: invalid material");
    }
    if (!(desc.contactStiffness > 0.0f) || !(desc.frictionVelocity > 0.0f)) {
        return Status::error(StatusCode::InvalidArgument, "FemSolver: contactStiffness and frictionVelocity must be > 0");
    }
    if (desc.substeps == 0u || desc.newtonIterations == 0u || desc.cgIterations == 0u) {
        return Status::error(StatusCode::InvalidArgument, "FemSolver: substeps and iterations must be >= 1");
    }
    for (const auto& t : mesh.tets) {
        for (uint32_t v : t) {
            if (v >= mesh.vertexCount()) {
                return Status::error(StatusCode::InvalidArgument, "FemSolver: tet index out of range");
            }
        }
        if (!(tetSignedVolume(mesh.restPositions, t) > 0.0f)) {
            return Status::error(StatusCode::InvalidArgument, "FemSolver: inverted or degenerate rest tet");
        }
    }
    FemSolver s;
    s.mesh_ = mesh;
    if (s.mesh_.anchored.size() != s.mesh_.restPositions.size()) {
        s.mesh_.anchored.assign(s.mesh_.restPositions.size(), 0u);
    }
    s.desc_ = desc;
    s.rest_ = computeTetRest(s.mesh_);
    s.mass_ = lumpedMasses(s.mesh_, desc.material.density);
    const size_t n = s.mesh_.restPositions.size();
    s.invMass_.resize(n);
    double m = 0.0;
    Vec3d com{};
    for (size_t i = 0; i < n; ++i) {
        s.invMass_[i] = (s.mesh_.anchored[i] != 0u || !(s.mass_[i] > 0.0f)) ? 0.0f : 1.0f / s.mass_[i];
        m += s.mass_[i];
        com += Vec3d(s.mesh_.restPositions[i]) * static_cast<double>(s.mass_[i]);
    }
    s.totalMass_ = static_cast<float>(m);
    s.restCom_ = Vec3(com / m);
    s.x_.resize(n);
    s.xPrev_.resize(n);
    s.v_.resize(n);
    s.force_.assign(n, Vec3{});
    s.inertia_.resize(n);
    const size_t tetCount = s.mesh_.tets.size();
    s.lin_.resize(tetCount);
    s.dmInvD_.resize(tetCount);
    for (size_t ti = 0; ti < tetCount; ++ti) {
        s.dmInvD_[ti] = Mat3d(s.rest_[ti].dmInv);
    }
    s.tetOut_.resize(tetCount * 4u);
    s.tetEnergy_.resize(tetCount);
    s.adjStart_.assign(n + 1, 0u);
    for (const auto& t : s.mesh_.tets) {
        for (uint32_t v : t) {
            ++s.adjStart_[v + 1];
        }
    }
    for (size_t i = 0; i < n; ++i) {
        s.adjStart_[i + 1] += s.adjStart_[i];
    }
    s.adjTets_.resize(s.adjStart_[n]);
    {
        std::vector<uint32_t> fill(s.adjStart_.begin(), s.adjStart_.end() - 1);
        for (uint32_t ti = 0; ti < static_cast<uint32_t>(tetCount); ++ti) {
            for (uint32_t c = 0; c < 4u; ++c) {
                s.adjTets_[fill[s.mesh_.tets[ti][c]]++] = (ti << 2) | c;
            }
        }
    }
    s.precond_.resize(n);
    s.contactH_.resize(n);
    for (auto* v : {&s.xd_, &s.yd_, &s.xt_, &s.grad_, &s.dir_, &s.r_, &s.z_, &s.p_, &s.ap_}) {
        v->assign(n, Vec3d{});
    }
    s.reset();
    return s;
}

void FemSolver::reset(const Vec3& translation, const Quat& rotation) {
    const Mat3 r = rotation.toMat3();
    for (size_t i = 0; i < x_.size(); ++i) {
        x_[i] = translation + restCom_ + r * (mesh_.restPositions[i] - restCom_);
        v_[i] = Vec3{};
    }
    clearForces();
}

void FemSolver::setRigidVelocity(const Vec3& linear, const Vec3& angular) {
    const Vec3 c = centerOfMass();
    for (size_t i = 0; i < x_.size(); ++i) {
        v_[i] = invMass_[i] > 0.0f ? linear + cross(angular, x_[i] - c) : Vec3{};
    }
}

void FemSolver::addVertexForce(uint32_t vertex, const Vec3& force) {
    if (vertex < force_.size()) {
        force_[vertex] += force;
    }
}

void FemSolver::clearForces() { std::fill(force_.begin(), force_.end(), Vec3{}); }

Vec3 FemSolver::centerOfMass() const noexcept {
    Vec3d c{};
    for (size_t i = 0; i < x_.size(); ++i) {
        c += Vec3d(x_[i]) * static_cast<double>(mass_[i]);
    }
    return Vec3(c / static_cast<double>(totalMass_));
}

FemEnergy FemSolver::energy() const {
    FemEnergy e;
    const Vec3d g(desc_.gravity);
    for (size_t i = 0; i < x_.size(); ++i) {
        const double m = mass_[i];
        e.kinetic += 0.5 * m * dot(Vec3d(v_[i]), Vec3d(v_[i]));
        e.gravitational -= m * dot(g, Vec3d(x_[i]));
    }
    e.elastic = elasticEnergy(mesh_, rest_, x_, desc_.material);
    return e;
}

void FemSolver::step(float dt) {
    if (!(dt > 0.0f)) {
        clearForces();
        return;
    }
    const float h = dt / static_cast<float>(desc_.substeps);
    const float damp = std::max(0.0f, 1.0f - desc_.damping * h);
    const size_t n = x_.size();
    stats_ = {};
    for (uint32_t s = 0; s < desc_.substeps; ++s) {
        for (size_t i = 0; i < n; ++i) {
            xPrev_[i] = x_[i];
            if (invMass_[i] == 0.0f) {
                inertia_[i] = x_[i];
                continue;
            }
            inertia_[i] = x_[i] + v_[i] * h + (desc_.gravity + force_[i] * invMass_[i]) * (h * h);
            x_[i] = inertia_[i]; // initial guess: the inertial (free-flight) prediction
        }
        solveElasticity(h);
        const float invH = 1.0f / h;
        for (size_t i = 0; i < n; ++i) {
            v_[i] = invMass_[i] == 0.0f ? Vec3{} : (x_[i] - xPrev_[i]) * (invH * damp);
        }
    }
    clearForces();
}

namespace {

double dot3(std::span<const Vec3d> a, std::span<const Vec3d> b) noexcept {
    double s = 0.0;
    for (size_t i = 0; i < a.size(); ++i) {
        s += dot(a[i], b[i]);
    }
    return s;
}

// Row r of Dm^-1 (dF = dx (x) b for corner r + 1), or minus their sum for corner 0.
Vec3d cornerVector(const Mat3d& dmInv, uint32_t corner) noexcept {
    if (corner == 0u) {
        return -Vec3d{dmInv(0, 0) + dmInv(1, 0) + dmInv(2, 0), dmInv(0, 1) + dmInv(1, 1) + dmInv(2, 1),
                      dmInv(0, 2) + dmInv(1, 2) + dmInv(2, 2)};
    }
    const int r = static_cast<int>(corner) - 1;
    return Vec3d{dmInv(r, 0), dmInv(r, 1), dmInv(r, 2)};
}

} // namespace

void FemSolver::updateLaggedContacts(double invH2) {
    const size_t nc = colliders_.size();
    lagN_.assign(x_.size() * nc, 0.0);
    for (size_t i = 0; i < x_.size(); ++i) {
        if (invMass_[i] == 0.0f) {
            continue;
        }
        const double k = static_cast<double>(desc_.contactStiffness) * mass_[i] * invH2;
        for (size_t c = 0; c < nc; ++c) {
            const float dist = queryCollider(colliders_[c], Vec3(xd_[i])).distance;
            lagN_[i * nc + c] = dist < 0.0f ? -k * dist : 0.0;
        }
    }
}

double FemSolver::contactTerms(std::span<const Vec3d> x, double invH2, std::span<Vec3d> grad,
                               std::span<Mat3d> hess) const {
    double e = 0.0;
    const size_t nc = colliders_.size();
    if (nc == 0u) {
        return e;
    }
    const double h = 1.0 / std::sqrt(invH2);
    const double eps = static_cast<double>(desc_.frictionVelocity) * h; // smoothing displacement
    for (size_t i = 0; i < x.size(); ++i) {
        if (invMass_[i] == 0.0f) {
            continue;
        }
        const double k = static_cast<double>(desc_.contactStiffness) * mass_[i] * invH2;
        for (size_t ci = 0; ci < nc; ++ci) {
            const Collider& c = colliders_[ci];
            const ColliderQuery q = queryCollider(c, Vec3(x[i]));
            const Vec3d nrm(q.normal);
            if (q.distance < 0.0f) {
                const double dist = q.distance;
                e += 0.5 * k * dist * dist;
                if (!grad.empty()) {
                    grad[i] += nrm * (k * dist);
                }
                if (!hess.empty()) {
                    hess[i] = hess[i] + outer(nrm, nrm) * k;
                }
            }
            // Smoothed Coulomb friction with the lagged normal force (IPC-style): mu N f0(|u_t|),
            // u_t the tangential displacement relative to the collider over the substep.
            const double muN = static_cast<double>(c.friction) * (lagN_.empty() ? 0.0 : lagN_[i * nc + ci]);
            if (muN <= 0.0) {
                continue;
            }
            const Vec3d u = x[i] - Vec3d(xPrev_[i]) - Vec3d(c.velocity) * h;
            const Vec3d ut = u - nrm * dot(nrm, u);
            const double y = length(ut);
            double f0 = y, f1OverY = y > 0.0 ? 1.0 / y : 0.0;
            if (y < eps) {
                f0 = y * y / eps - y * y * y / (3.0 * eps * eps) + eps / 3.0;
                f1OverY = 2.0 / eps - y / (eps * eps);
            }
            e += muN * f0;
            if (!grad.empty()) {
                grad[i] += ut * (muN * f1OverY);
            }
            if (!hess.empty()) {
                hess[i] = hess[i] + (Mat3d::identity() - outer(nrm, nrm)) * (muN * f1OverY);
            }
        }
    }
    return e;
}

namespace {
constexpr uint32_t kTetGrain = 8192u;  // small meshes stay serial (pool wake-ups cost more than they save)
constexpr uint32_t kVertexGrain = 16384u;
} // namespace

void FemSolver::gatherCorners(std::span<Vec3d> out) {
    const uint32_t n = static_cast<uint32_t>(out.size());
    cynnl::parallelFor(n, [&](uint32_t b, uint32_t e, uint32_t) {
        for (uint32_t i = b; i < e; ++i) {
            if (invMass_[i] == 0.0f) {
                continue;
            }
            Vec3d acc{};
            for (uint32_t a = adjStart_[i]; a < adjStart_[i + 1]; ++a) {
                acc += tetOut_[static_cast<size_t>(adjTets_[a] >> 2) * 4u + (adjTets_[a] & 3u)];
            }
            out[i] += acc;
        }
    }, kVertexGrain);
}

double FemSolver::elasticGradient(std::span<const Vec3d> x, std::span<Vec3d> grad) {
    const double mu = desc_.material.mu();
    const double lambda = desc_.material.lambdaSnh();
    const uint32_t tc = static_cast<uint32_t>(mesh_.tets.size());
    cynnl::parallelFor(tc, [&](uint32_t b, uint32_t e, uint32_t) {
        for (uint32_t ti = b; ti < e; ++ti) {
            const auto& t = mesh_.tets[ti];
            const Mat3d& dmInv = dmInvD_[ti];
            const double vol = rest_[ti].volume;
            const Mat3d f = Mat3d{x[t[1]] - x[t[0]], x[t[2]] - x[t[0]], x[t[3]] - x[t[0]]} * dmInv;
            tetEnergy_[ti] = vol * snhEnergyDensity(f, mu, lambda);
            const Mat3d h = snhPk1(f, mu, lambda) * transpose(dmInv) * vol;
            Vec3d* o = tetOut_.data() + static_cast<size_t>(ti) * 4u;
            o[0] = -(h.c[0] + h.c[1] + h.c[2]);
            o[1] = h.c[0];
            o[2] = h.c[1];
            o[3] = h.c[2];
        }
    }, kTetGrain);
    std::fill(grad.begin(), grad.end(), Vec3d{});
    gatherCorners(grad);
    double e = 0.0;
    for (double v : tetEnergy_) {
        e += v;
    }
    return e;
}

double FemSolver::potential(std::span<const Vec3d> x, double invH2) {
    const double mu = desc_.material.mu();
    const double lambda = desc_.material.lambdaSnh();
    const uint32_t tc = static_cast<uint32_t>(mesh_.tets.size());
    cynnl::parallelFor(tc, [&](uint32_t b, uint32_t e, uint32_t) {
        for (uint32_t ti = b; ti < e; ++ti) {
            const auto& t = mesh_.tets[ti];
            const Mat3d f = Mat3d{x[t[1]] - x[t[0]], x[t[2]] - x[t[0]], x[t[3]] - x[t[0]]} * dmInvD_[ti];
            tetEnergy_[ti] = rest_[ti].volume * snhEnergyDensity(f, mu, lambda);
        }
    }, kTetGrain);
    double e = contactTerms(x, invH2, {}, {});
    for (double v : tetEnergy_) {
        e += v;
    }
    for (size_t i = 0; i < x.size(); ++i) {
        if (invMass_[i] != 0.0f) {
            const Vec3d d = x[i] - yd_[i];
            e += 0.5 * static_cast<double>(mass_[i]) * invH2 * dot(d, d);
        }
    }
    return e;
}

void FemSolver::linearize(double invH2) {
    const double mu = desc_.material.mu();
    const double lambda = desc_.material.lambdaSnh();
    const uint32_t tc = static_cast<uint32_t>(mesh_.tets.size());
    cynnl::parallelFor(tc, [&](uint32_t b, uint32_t e, uint32_t) {
        for (uint32_t ti = b; ti < e; ++ti) {
            const auto& t = mesh_.tets[ti];
            const Mat3d ds{xd_[t[1]] - xd_[t[0]], xd_[t[2]] - xd_[t[0]], xd_[t[3]] - xd_[t[0]]};
            TetLinearization& l = lin_[ti];
            l.f = ds * dmInvD_[ti];
            l.cof = Mat3d{cross(l.f.c[1], l.f.c[2]), cross(l.f.c[2], l.f.c[0]), cross(l.f.c[0], l.f.c[1])};
            l.k = lambda * (dot(l.f.c[0], l.cof.c[0]) - 1.0) - mu;
        }
    }, kTetGrain);
    std::fill(contactH_.begin(), contactH_.end(), Mat3d{});
    (void)contactTerms(xd_, invH2, {}, contactH_);
    const uint32_t n = static_cast<uint32_t>(x_.size());
    cynnl::parallelFor(n, [&](uint32_t b, uint32_t e, uint32_t) {
        for (uint32_t i = b; i < e; ++i) {
            if (invMass_[i] == 0.0f) {
                precond_[i] = Mat3d{};
                continue;
            }
            // Exact diagonal 3x3 block (the det F curvature vanishes along a rank-one perturbation).
            const double mh = static_cast<double>(mass_[i]) * invH2;
            Mat3d blk = contactH_[i] + Mat3d::diag(mh, mh, mh);
            for (uint32_t a = adjStart_[i]; a < adjStart_[i + 1]; ++a) {
                const uint32_t ti = adjTets_[a] >> 2;
                const Vec3d bv = cornerVector(dmInvD_[ti], adjTets_[a] & 3u);
                const Vec3d g = lin_[ti].cof * bv;
                const double vol = rest_[ti].volume;
                const double bb = mu * dot(bv, bv) * vol;
                blk = blk + Mat3d::diag(bb, bb, bb) + outer(g, g) * (lambda * vol);
            }
            Mat3d inv;
            precond_[i] = inverse(blk, inv, 1e-300) ? inv : Mat3d::diag(1.0 / mh, 1.0 / mh, 1.0 / mh);
        }
    }, kVertexGrain);
}

void FemSolver::applyHessian(std::span<const Vec3d> v, std::span<Vec3d> out, double invH2) {
    const double mu = desc_.material.mu();
    const double lambda = desc_.material.lambdaSnh();
    const uint32_t tc = static_cast<uint32_t>(mesh_.tets.size());
    cynnl::parallelFor(tc, [&](uint32_t b, uint32_t e, uint32_t) {
        for (uint32_t ti = b; ti < e; ++ti) {
            const auto& t = mesh_.tets[ti];
            const Mat3d& dmInv = dmInvD_[ti];
            const TetLinearization& l = lin_[ti];
            const Mat3d df = Mat3d{v[t[1]] - v[t[0]], v[t[2]] - v[t[0]], v[t[3]] - v[t[0]]} * dmInv;
            const Mat3d dcof{cross(df.c[1], l.f.c[2]) + cross(l.f.c[1], df.c[2]),
                             cross(df.c[2], l.f.c[0]) + cross(l.f.c[2], df.c[0]),
                             cross(df.c[0], l.f.c[1]) + cross(l.f.c[0], df.c[1])};
            const Mat3d dp = df * mu + l.cof * (lambda * ddot(l.cof, df)) + dcof * l.k;
            const Mat3d h = dp * transpose(dmInv) * static_cast<double>(rest_[ti].volume);
            Vec3d* o = tetOut_.data() + static_cast<size_t>(ti) * 4u;
            o[0] = -(h.c[0] + h.c[1] + h.c[2]);
            o[1] = h.c[0];
            o[2] = h.c[1];
            o[3] = h.c[2];
        }
    }, kTetGrain);
    for (size_t i = 0; i < out.size(); ++i) {
        out[i] = invMass_[i] != 0.0f ? v[i] * (static_cast<double>(mass_[i]) * invH2) + contactH_[i] * v[i] : Vec3d{};
    }
    gatherCorners(out);
}

void FemSolver::solveElasticity(float h) {
    const size_t n = x_.size();
    const double invH2 = 1.0 / (static_cast<double>(h) * h);
    for (size_t i = 0; i < n; ++i) {
        xd_[i] = Vec3d(x_[i]);
        yd_[i] = Vec3d(inertia_[i]);
    }
    for (uint32_t it = 0; it < desc_.newtonIterations; ++it) {
        // Gradient of G (zero on fixed vertices).
        updateLaggedContacts(invH2);
        (void)elasticGradient(xd_, grad_);
        ++stats_.newtonIterations;
        for (size_t i = 0; i < n; ++i) {
            grad_[i] = invMass_[i] != 0.0f ? grad_[i] + (xd_[i] - yd_[i]) * (static_cast<double>(mass_[i]) * invH2)
                                           : Vec3d{};
        }
        (void)contactTerms(xd_, invH2, grad_, {});
        for (size_t i = 0; i < n; ++i) {
            if (invMass_[i] == 0.0f) {
                grad_[i] = Vec3d{};
            }
        }
        linearize(invH2);
        // PCG on H d = -grad, truncated at negative curvature.
        for (size_t i = 0; i < n; ++i) {
            r_[i] = -grad_[i];
            z_[i] = precond_[i] * r_[i];
            p_[i] = z_[i];
            dir_[i] = Vec3d{};
        }
        double rz = dot3(r_, z_);
        const double r0 = std::sqrt(dot3(r_, r_));
        if (!(r0 > 0.0)) {
            break;
        }
        const double tol = static_cast<double>(desc_.cgTolerance) * r0;
        for (uint32_t k = 0; k < desc_.cgIterations; ++k) {
            applyHessian(p_, ap_, invH2);
            ++stats_.cgIterations;
            const double pap = dot3(p_, ap_);
            if (!(pap > 0.0)) {
                if (k == 0u) {
                    std::copy(z_.begin(), z_.end(), dir_.begin()); // preconditioned steepest descent
                }
                break;
            }
            const double alpha = rz / pap;
            for (size_t i = 0; i < n; ++i) {
                dir_[i] += p_[i] * alpha;
                r_[i] -= ap_[i] * alpha;
            }
            if (std::sqrt(dot3(r_, r_)) <= tol) {
                break;
            }
            for (size_t i = 0; i < n; ++i) {
                z_[i] = precond_[i] * r_[i];
            }
            const double rzNew = dot3(r_, z_);
            const double beta = rzNew / rz;
            rz = rzNew;
            for (size_t i = 0; i < n; ++i) {
                p_[i] = z_[i] + p_[i] * beta;
            }
        }
        // Armijo backtracking on G.
        double slope = dot3(grad_, dir_);
        if (!(slope < 0.0)) {
            for (size_t i = 0; i < n; ++i) {
                dir_[i] = -(precond_[i] * grad_[i]);
            }
            slope = dot3(grad_, dir_);
            if (!(slope < 0.0)) {
                break;
            }
        }
        const double g0 = potential(xd_, invH2);
        double alpha = 1.0;
        bool accepted = false;
        for (int ls = 0; ls < 12; ++ls) {
            for (size_t i = 0; i < n; ++i) {
                xt_[i] = xd_[i] + dir_[i] * alpha;
            }
            const double g1 = potential(xt_, invH2);
            if (std::isfinite(g1) && g1 <= g0 + 1e-4 * alpha * slope) {
                accepted = true;
                break;
            }
            alpha *= 0.5;
        }
        if (!accepted) {
            break;
        }
        double maxStep = 0.0;
        for (size_t i = 0; i < n; ++i) {
            maxStep = std::max(maxStep, length(dir_[i]) * alpha);
        }
        std::swap(xd_, xt_);
        if (maxStep < desc_.newtonTolerance) {
            break;
        }
    }
    for (size_t i = 0; i < n; ++i) {
        if (invMass_[i] != 0.0f) {
            x_[i] = Vec3(xd_[i]);
        }
    }
}

} // namespace cynsb
