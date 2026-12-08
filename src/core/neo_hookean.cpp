// Copyright (c) 2026 CyNSB Contributors
// SPDX-License-Identifier: MIT

#include "cynsb/core/neo_hookean.hpp"

#include <algorithm>
#include <cmath>
#include <vector>

namespace cynsb {

Material defaultMaterial(ShapeKind kind) noexcept {
    switch (kind) {
    case ShapeKind::Ball: return Material{3.0e5f, 0.45f, 1100.0f};  // soft rubber
    case ShapeKind::Beam: return Material{1.0e7f, 0.40f, 1000.0f};  // stiff foam / soft polymer
    case ShapeKind::Tire: return Material{1.5e6f, 0.45f, 1100.0f};  // tire rubber
    case ShapeKind::Custom: break;
    }
    return Material{};
}

std::vector<TetRest> computeTetRest(const TetMesh& mesh) {
    std::vector<TetRest> rest(mesh.tets.size());
    for (size_t i = 0; i < mesh.tets.size(); ++i) {
        const auto& t = mesh.tets[i];
        const auto& x = mesh.restPositions;
        const Mat3d dm{Vec3d(x[t[1]] - x[t[0]]), Vec3d(x[t[2]] - x[t[0]]), Vec3d(x[t[3]] - x[t[0]])};
        Mat3d inv;
        inverse(dm, inv);
        rest[i].dmInv = Mat3(inv);
        rest[i].volume = static_cast<float>(std::fabs(determinant(dm)) / 6.0);
    }
    return rest;
}

namespace {

template <typename T>
double energyImpl(const TetMesh& mesh, std::span<const TetRest> rest, std::span<const Vec3T<T>> x,
                  const Material& mat) {
    const T mu = static_cast<T>(mat.mu());
    const T lambda = static_cast<T>(mat.lambdaSnh());
    double e = 0.0;
    for (size_t i = 0; i < mesh.tets.size(); ++i) {
        const Mat3T<T> f = deformationGradient<T>(x, mesh.tets[i], Mat3T<T>(rest[i].dmInv));
        e += static_cast<double>(rest[i].volume) * static_cast<double>(snhEnergyDensity(f, mu, lambda));
    }
    return e;
}

template <typename T>
double gradientImpl(const TetMesh& mesh, std::span<const TetRest> rest, std::span<const Vec3T<T>> x,
                    const Material& mat, std::span<Vec3T<T>> grad) {
    const T mu = static_cast<T>(mat.mu());
    const T lambda = static_cast<T>(mat.lambdaSnh());
    std::fill(grad.begin(), grad.end(), Vec3T<T>{});
    double e = 0.0;
    for (size_t i = 0; i < mesh.tets.size(); ++i) {
        const auto& t = mesh.tets[i];
        const Mat3T<T> dmInv(rest[i].dmInv);
        const Mat3T<T> f = deformationGradient<T>(x, t, dmInv);
        const T vol = static_cast<T>(rest[i].volume);
        e += static_cast<double>(vol) * static_cast<double>(snhEnergyDensity(f, mu, lambda));
        // dE/dDs = V P Dm^-T ; columns are dE/dx1..dx3, dE/dx0 = -(sum).
        const Mat3T<T> h = snhPk1(f, mu, lambda) * transpose(dmInv) * vol;
        grad[t[1]] += h.c[0];
        grad[t[2]] += h.c[1];
        grad[t[3]] += h.c[2];
        grad[t[0]] -= h.c[0] + h.c[1] + h.c[2];
    }
    return e;
}

} // namespace

double elasticEnergy(const TetMesh& mesh, std::span<const TetRest> rest, std::span<const Vec3> x, const Material& mat) {
    return energyImpl<float>(mesh, rest, x, mat);
}
double elasticEnergy(const TetMesh& mesh, std::span<const TetRest> rest, std::span<const Vec3d> x, const Material& mat) {
    return energyImpl<double>(mesh, rest, x, mat);
}
double elasticEnergyGradient(const TetMesh& mesh, std::span<const TetRest> rest, std::span<const Vec3> x,
                             const Material& mat, std::span<Vec3> grad) {
    return gradientImpl<float>(mesh, rest, x, mat, grad);
}
double elasticEnergyGradient(const TetMesh& mesh, std::span<const TetRest> rest, std::span<const Vec3d> x,
                             const Material& mat, std::span<Vec3d> grad) {
    return gradientImpl<double>(mesh, rest, x, mat, grad);
}

void restStiffnessProduct(const TetMesh& mesh, std::span<const TetRest> rest, const Material& mat,
                          std::span<const Vec3d> u, std::span<Vec3d> out) {
    const double mu = mat.mu();
    const double lambdaL = mat.lambdaLame();
    std::fill(out.begin(), out.end(), Vec3d{});
    for (size_t ti = 0; ti < mesh.tets.size(); ++ti) {
        const auto& t = mesh.tets[ti];
        const Mat3d dmInv(rest[ti].dmInv);
        const Mat3d df = Mat3d{u[t[1]] - u[t[0]], u[t[2]] - u[t[0]], u[t[3]] - u[t[0]]} * dmInv;
        const double tr = trace(df);
        const Mat3d dp = (df + transpose(df)) * mu + Mat3d::diag(tr, tr, tr) * lambdaL;
        const Mat3d h = dp * transpose(dmInv) * static_cast<double>(rest[ti].volume);
        out[t[0]] -= h.c[0] + h.c[1] + h.c[2];
        out[t[1]] += h.c[0];
        out[t[2]] += h.c[1];
        out[t[3]] += h.c[2];
    }
}

double solveRestStiffness(const TetMesh& mesh, std::span<const TetRest> rest, const Material& mat,
                          std::span<const Vec3d> f, std::span<Vec3d> y, double relTolerance, uint32_t maxIterations,
                          double shift, std::span<const float> masses) {
    const size_t n = mesh.restPositions.size();
    const double mu = mat.mu();
    const double lambda = static_cast<double>(mat.lambdaLame()) + mu;
    auto fixed = [&](size_t i) { return i < mesh.anchored.size() && mesh.anchored[i] != 0u; };
    // Block-Jacobi: exact vertex blocks sum_t V (mu |b|^2 I + (lambda_L + mu) b b^T).
    std::vector<Mat3d> pre(n);
    for (size_t ti = 0; ti < mesh.tets.size(); ++ti) {
        const auto& t = mesh.tets[ti];
        const Mat3d dmInv(rest[ti].dmInv);
        const double vol = rest[ti].volume;
        for (uint32_t c = 0; c < 4u; ++c) {
            Vec3d b;
            if (c == 0u) {
                b = -Vec3d{dmInv(0, 0) + dmInv(1, 0) + dmInv(2, 0), dmInv(0, 1) + dmInv(1, 1) + dmInv(2, 1),
                           dmInv(0, 2) + dmInv(1, 2) + dmInv(2, 2)};
            } else {
                const int r = static_cast<int>(c) - 1;
                b = Vec3d{dmInv(r, 0), dmInv(r, 1), dmInv(r, 2)};
            }
            const double bb = mu * dot(b, b) * vol;
            pre[t[c]] = pre[t[c]] + Mat3d::diag(bb, bb, bb) + outer(b, b) * (lambda * vol);
        }
    }
    const bool shifted = shift != 0.0 && masses.size() == n;
    for (size_t i = 0; i < n; ++i) {
        if (shifted) {
            const double sm = shift * masses[i];
            pre[i] = pre[i] + Mat3d::diag(sm, sm, sm);
        }
        Mat3d inv;
        pre[i] = (!fixed(i) && inverse(pre[i], inv, 1e-300)) ? inv : Mat3d{};
    }
    std::vector<Vec3d> r(n), z(n), p(n), ap(n);
    auto dotv = [&](const std::vector<Vec3d>& a, const std::vector<Vec3d>& b) {
        double s = 0.0;
        for (size_t i = 0; i < n; ++i) s += dot(a[i], b[i]);
        return s;
    };
    for (size_t i = 0; i < n; ++i) {
        y[i] = Vec3d{};
        r[i] = fixed(i) ? Vec3d{} : f[i];
        z[i] = pre[i] * r[i];
        p[i] = z[i];
    }
    double rz = dotv(r, z);
    const double r0 = std::sqrt(dotv(r, r));
    if (!(r0 > 0.0)) {
        return 0.0;
    }
    double rel = 1.0;
    for (uint32_t it = 0; it < maxIterations; ++it) {
        restStiffnessProduct(mesh, rest, mat, p, ap);
        for (size_t i = 0; i < n; ++i) {
            if (fixed(i)) {
                ap[i] = Vec3d{};
            } else if (shifted) {
                ap[i] += p[i] * (shift * masses[i]);
            }
        }
        const double pap = dotv(p, ap);
        if (!(pap > 0.0)) {
            break;
        }
        const double alpha = rz / pap;
        for (size_t i = 0; i < n; ++i) {
            y[i] += p[i] * alpha;
            r[i] -= ap[i] * alpha;
        }
        rel = std::sqrt(dotv(r, r)) / r0;
        if (rel <= relTolerance) {
            break;
        }
        for (size_t i = 0; i < n; ++i) {
            z[i] = pre[i] * r[i];
        }
        const double rzNew = dotv(r, z);
        const double beta = rzNew / rz;
        rz = rzNew;
        for (size_t i = 0; i < n; ++i) {
            p[i] = z[i] + p[i] * beta;
        }
    }
    return rel;
}

} // namespace cynsb
