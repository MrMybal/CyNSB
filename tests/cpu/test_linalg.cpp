// Copyright (c) 2026 CyNSB Contributors
// SPDX-License-Identifier: MIT

#include <ostream>
#include "cynsb/core/linalg.hpp"

#include <cynnl/core/types.hpp>
#include <doctest/doctest.h>


#include <cmath>
#include <vector>

using namespace cynsb;

TEST_CASE("symmetricEigen: reconstruction and ordering") {
    cynnl::Rng rng(1);
    const uint32_t n = 12;
    std::vector<double> a(n * n);
    for (uint32_t i = 0; i < n; ++i)
        for (uint32_t j = i; j < n; ++j)
            a[i * n + j] = a[j * n + i] = rng.nextUniform(-1.0f, 1.0f);
    std::vector<double> vals, vecs;
    symmetricEigen(a, n, vals, vecs);
    for (uint32_t k = 1; k < n; ++k) {
        CHECK(vals[k - 1] >= vals[k]);
    }
    // A v = lambda v and V^T V = I
    for (uint32_t c = 0; c < n; ++c) {
        for (uint32_t r = 0; r < n; ++r) {
            double av = 0.0;
            for (uint32_t k = 0; k < n; ++k) av += a[r * n + k] * vecs[k * n + c];
            CHECK(std::fabs(av - vals[c] * vecs[r * n + c]) < 1e-9);
        }
        for (uint32_t c2 = 0; c2 < n; ++c2) {
            double d = 0.0;
            for (uint32_t r = 0; r < n; ++r) d += vecs[r * n + c] * vecs[r * n + c2];
            CHECK(std::fabs(d - (c == c2 ? 1.0 : 0.0)) < 1e-9);
        }
    }
}

TEST_CASE("principalComponents recovers a planted low-rank subspace and ignores fixed directions") {
    cynnl::Rng rng(2);
    const uint32_t dim = 300, count = 400, rank = 5;
    std::vector<double> planted(dim * rank);
    for (double& v : planted) v = rng.nextUniform(-1.0f, 1.0f);
    orthonormalizeColumns(planted, dim, rank);
    std::vector<double> fixedDir(dim);
    for (double& v : fixedDir) v = rng.nextUniform(-1.0f, 1.0f);
    orthonormalizeColumns(fixedDir, dim, 1, planted, rank);
    std::vector<float> x(static_cast<size_t>(dim) * count);
    for (uint32_t s = 0; s < count; ++s) {
        double coef[rank];
        for (uint32_t k = 0; k < rank; ++k) coef[k] = (rank - k) * rng.nextUniform(-1.0f, 1.0f);
        const double big = 10.0 * rng.nextUniform(-1.0f, 1.0f); // along the fixed direction: must be removed
        for (uint32_t i = 0; i < dim; ++i) {
            double v = big * fixedDir[i];
            for (uint32_t k = 0; k < rank; ++k) v += coef[k] * planted[k * dim + i];
            x[static_cast<size_t>(s) * dim + i] = static_cast<float>(v + 1e-4 * rng.nextUniform(-1.0f, 1.0f));
        }
    }
    const PcaResult pca = principalComponents(x, dim, count, rank, 12, 3, fixedDir, 1);
    REQUIRE(pca.k == rank);
    // Every planted direction lies in the span of the found basis.
    for (uint32_t k = 0; k < rank; ++k) {
        double inSpan = 0.0;
        for (uint32_t c = 0; c < rank; ++c) {
            double d = 0.0;
            for (uint32_t i = 0; i < dim; ++i) d += planted[k * dim + i] * pca.basis[c * dim + i];
            inSpan += d * d;
        }
        CHECK(inSpan > 0.999);
    }
    // ... and the basis is orthogonal to the fixed direction.
    for (uint32_t c = 0; c < rank; ++c) {
        double d = 0.0;
        for (uint32_t i = 0; i < dim; ++i) d += fixedDir[i] * pca.basis[c * dim + i];
        CHECK(std::fabs(d) < 1e-9);
    }
    CHECK(pca.variance[0] >= pca.variance[rank - 1]);
}
