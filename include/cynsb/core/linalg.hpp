// Copyright (c) 2026 CyNSB Contributors
// SPDX-License-Identifier: MIT
//
// Dense linear algebra used by the bake (double precision, no dependency):
//   * symmetricEigen      : cyclic Jacobi eigen-decomposition of a small symmetric matrix.
//   * orthonormalizeColumns: modified Gram-Schmidt (twice) with optional fixed constraint columns.
//   * principalComponents : top-k PCA of a snapshot matrix by randomized subspace iteration +
//                           Rayleigh-Ritz (never forms the dim x dim covariance).
// Parallel loops run through cynnl::parallelFor (host executor aware).

#pragma once

#include <cstdint>
#include <span>
#include <vector>

namespace cynsb {

// Eigen-decomposition of the symmetric n x n matrix a (row-major). Eigenvalues are sorted in
// DESCENDING order; eigenvectors are the columns of vecs (row-major n x n: vecs[r * n + c] is
// component r of eigenvector c).
void symmetricEigen(std::span<const double> a, uint32_t n, std::vector<double>& values, std::vector<double>& vecs);

// Orthonormalizes the k columns of q (column-major: column j = q[j*dim .. j*dim+dim)) after
// removing their components along the orthonormal columns of `fixed` (column-major, same dim).
// Columns that become numerically zero are replaced by a random direction orthogonal to the
// rest. Returns the number of columns that had to be replaced.
uint32_t orthonormalizeColumns(std::span<double> q, uint32_t dim, uint32_t k,
                               std::span<const double> fixed = {}, uint32_t fixedCount = 0, uint64_t seed = 7);

struct PcaResult {
    uint32_t dim = 0;
    uint32_t k = 0;
    std::vector<double> basis;    // column-major dim x k, orthonormal
    std::vector<double> variance; // k eigenvalues of X X^T / count (descending)
    double totalVariance = 0.0;   // trace(X X^T) / count
};

// Top-k principal directions of the count snapshots of dimension dim stored snapshot-major
// (snapshot s = x[s*dim .. s*dim+dim)). The snapshots are used as given (no mean removal).
// Components along the orthonormal columns of `fixed` are projected out first.
[[nodiscard]] PcaResult principalComponents(std::span<const float> snapshots, uint32_t dim, uint32_t count,
                                            uint32_t k, uint32_t iterations = 14, uint64_t seed = 42,
                                            std::span<const double> fixed = {}, uint32_t fixedCount = 0);

} // namespace cynsb
