// Copyright (c) 2026 CyNSB Contributors
// SPDX-License-Identifier: MIT
//
// Stable Neo-Hookean: rest stability, rotation invariance, PK1 and mesh gradient checked by
// central finite differences (double precision), inversion robustness, linearization.

#include <ostream>
#include "cynsb/core/neo_hookean.hpp"

#include <cynnl/core/types.hpp>
#include <doctest/doctest.h>


#include <cmath>
#include <vector>

using namespace cynsb;

namespace {

Mat3d randomMatrix(cynnl::Rng& rng, double amp) {
    Mat3d m = Mat3d::identity();
    for (int j = 0; j < 3; ++j)
        for (int i = 0; i < 3; ++i)
            m(i, j) += amp * rng.nextUniform(-1.0f, 1.0f);
    return m;
}

// Exact (double) rotation by Rodrigues' formula: R = I + sin(a) K + (1 - cos(a)) K^2.
Mat3d randomRotation(cynnl::Rng& rng) {
    const Vec3d axis = normalizeOr(Vec3d{rng.nextUniform(-1.0f, 1.0f), rng.nextUniform(-1.0f, 1.0f),
                                         rng.nextUniform(-1.0f, 1.0f)}, Vec3d{0.0, 1.0, 0.0});
    const double a = rng.nextUniform(-3.0f, 3.0f);
    const Mat3d k = skew(axis);
    return Mat3d::identity() + k * std::sin(a) + (k * k) * (1.0 - std::cos(a));
}

} // namespace

TEST_CASE("SNH: rest-stable (Psi(I) = 0, P(I) = 0)") {
    const Material mat = defaultMaterial(ShapeKind::Ball);
    const double mu = mat.mu(), lambda = mat.lambdaSnh();
    const Mat3d id = Mat3d::identity();
    CHECK(std::fabs(snhEnergyDensity(id, mu, lambda)) < 1e-9);
    const Mat3d p = snhPk1(id, mu, lambda);
    CHECK(frobeniusSq(p) < 1e-12);
}

TEST_CASE("SNH: invariance under rigid rotation") {
    cynnl::Rng rng(7);
    const Material mat = defaultMaterial(ShapeKind::Tire);
    const double mu = mat.mu(), lambda = mat.lambdaSnh();
    for (int t = 0; t < 200; ++t) {
        const Mat3d f = randomMatrix(rng, 0.6);
        const Mat3d r = randomRotation(rng);
        const double e0 = snhEnergyDensity(f, mu, lambda);
        const double e1 = snhEnergyDensity(Mat3d(r * f), mu, lambda);
        CHECK(std::fabs(e1 - e0) <= 1e-9 * (std::fabs(e0) + mu));
        // The whole mesh energy is invariant too: P(RF) = R P(F).
        const Mat3d p0 = snhPk1(f, mu, lambda);
        const Mat3d p1 = snhPk1(Mat3d(r * f), mu, lambda);
        CHECK(std::sqrt(frobeniusSq(p1 - r * p0)) <= 1e-9 * (std::sqrt(frobeniusSq(p0)) + mu));
    }
}

TEST_CASE("SNH: PK1 stress matches central finite differences of the energy density") {
    cynnl::Rng rng(11);
    const Material mat = defaultMaterial(ShapeKind::Ball);
    const double mu = mat.mu(), lambda = mat.lambdaSnh();
    double worst = 0.0;
    for (int t = 0; t < 100; ++t) {
        // Includes strongly compressed and inverted elements (det F < 0).
        Mat3d f = randomMatrix(rng, 0.8);
        if (t % 5 == 0) {
            f.c[2] = f.c[2] * -0.5;
        }
        const Mat3d p = snhPk1(f, mu, lambda);
        const double h = 1e-6;
        double err2 = 0.0, ref2 = 0.0;
        for (int j = 0; j < 3; ++j) {
            for (int i = 0; i < 3; ++i) {
                Mat3d fp = f, fm = f;
                fp(i, j) += h;
                fm(i, j) -= h;
                const double fd = (snhEnergyDensity(fp, mu, lambda) - snhEnergyDensity(fm, mu, lambda)) / (2.0 * h);
                err2 += (fd - p(i, j)) * (fd - p(i, j));
                ref2 += p(i, j) * p(i, j);
            }
        }
        worst = std::max(worst, std::sqrt(err2 / std::max(ref2, mu * mu * 1e-6)));
    }
    MESSAGE("worst relative PK1 finite-difference error: " << worst);
    CHECK(worst < 1e-6);
}

TEST_CASE("SNH: mesh energy gradient matches finite differences (ball, beam, tire)") {
    for (ShapeKind kind : {ShapeKind::Ball, ShapeKind::Beam, ShapeKind::Tire}) {
        TetMesh mesh = kind == ShapeKind::Ball ? makeBallMesh({0.1f, 3}) :
                       kind == ShapeKind::Beam ? makeBeamMesh({1.0f, 0.1f, 0.1f, 4, 2, 2}) :
                                                 makeTireMesh({0.3f, 0.1f, 0.065f, 8, 6, 1, 0.55f});
        const Material mat = defaultMaterial(kind);
        const auto rest = computeTetRest(mesh);
        cynnl::Rng rng(3u + static_cast<uint32_t>(kind));
        std::vector<Vec3d> x(mesh.vertexCount());
        for (uint32_t i = 0; i < mesh.vertexCount(); ++i) {
            x[i] = Vec3d(mesh.restPositions[i]) +
                   Vec3d{rng.nextUniform(-1.f, 1.f), rng.nextUniform(-1.f, 1.f), rng.nextUniform(-1.f, 1.f)} * 0.01;
        }
        std::vector<Vec3d> g(mesh.vertexCount());
        elasticEnergyGradient(mesh, rest, std::span<const Vec3d>(x), mat, std::span<Vec3d>(g));
        double err2 = 0.0, ref2 = 0.0;
        const double h = 1e-7;
        for (uint32_t i = 0; i < mesh.vertexCount(); i += 3) {
            for (int a = 0; a < 3; ++a) {
                std::vector<Vec3d> xp = x, xm = x;
                xp[i][a] += h;
                xm[i][a] -= h;
                const double fd = (elasticEnergy(mesh, rest, std::span<const Vec3d>(xp), mat) -
                                   elasticEnergy(mesh, rest, std::span<const Vec3d>(xm), mat)) / (2.0 * h);
                err2 += (fd - g[i][a]) * (fd - g[i][a]);
                ref2 += g[i][a] * g[i][a];
            }
        }
        const double rel = std::sqrt(err2 / ref2);
        MESSAGE(shapeKindName(kind) << ": relative gradient error " << rel);
        CHECK(rel < 1e-5);
    }
}

TEST_CASE("SNH: inversion keeps a finite energy and a restoring force") {
    const Material mat = defaultMaterial(ShapeKind::Ball);
    const double mu = mat.mu(), lambda = mat.lambdaSnh();
    double prev = -1.0;
    // Squash one axis from s = 1 through 0 to -1: energy grows monotonically and stays finite.
    for (int k = 0; k <= 40; ++k) {
        const double s = 1.0 - 0.05 * k;
        const double e = snhEnergyDensity(Mat3d::diag(1.0, 1.0, s), mu, lambda);
        CHECK(std::isfinite(e));
        CHECK(e > prev);
        prev = e;
        if (k > 0) {
            const Mat3d p = snhPk1(Mat3d::diag(1.0, 1.0, s), mu, lambda);
            CHECK(p(2, 2) < 0.0); // pushes s back up (dPsi/ds < 0 while compressed / inverted)
        }
    }
}

TEST_CASE("SNH: small strains reproduce linear elasticity") {
    const Material mat{1.0e6f, 0.3f, 1000.0f};
    const double mu = mat.mu(), lambda = mat.lambdaSnh(), lambdaL = mat.lambdaLame();
    cynnl::Rng rng(5);
    for (int t = 0; t < 20; ++t) {
        Mat3d hm;
        for (int j = 0; j < 3; ++j)
            for (int i = 0; i < 3; ++i)
                hm(i, j) = 1e-4 * rng.nextUniform(-1.0f, 1.0f);
        const Mat3d eps = (hm + transpose(hm)) * 0.5;
        const double lin = mu * frobeniusSq(eps) + 0.5 * lambdaL * trace(eps) * trace(eps);
        const double snh = snhEnergyDensity(Mat3d(Mat3d::identity() + hm), mu, lambda);
        CHECK(std::fabs(snh - lin) <= 2e-3 * lin);
    }
}
