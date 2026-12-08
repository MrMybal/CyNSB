// Copyright (c) 2026 CyNSB Contributors
// SPDX-License-Identifier: MIT

#include "cynsb/core/linalg.hpp"

#include <cynnl/core/thread_pool.hpp>
#include <cynnl/core/types.hpp>

#include <algorithm>
#include <cmath>
#include <numeric>

namespace cynsb {

void symmetricEigen(std::span<const double> a, uint32_t n, std::vector<double>& values, std::vector<double>& vecs) {
    std::vector<double> m(a.begin(), a.begin() + static_cast<size_t>(n) * n);
    std::vector<double> v(static_cast<size_t>(n) * n, 0.0);
    for (uint32_t i = 0; i < n; ++i) {
        v[static_cast<size_t>(i) * n + i] = 1.0;
    }
    auto at = [n](std::vector<double>& x, uint32_t r, uint32_t c) -> double& { return x[static_cast<size_t>(r) * n + c]; };
    for (uint32_t sweep = 0; sweep < 100; ++sweep) {
        double off = 0.0, diag = 0.0;
        for (uint32_t p = 0; p < n; ++p) {
            diag += at(m, p, p) * at(m, p, p);
            for (uint32_t q = p + 1; q < n; ++q) {
                off += at(m, p, q) * at(m, p, q);
            }
        }
        if (off <= 1e-30 * std::max(diag, 1e-300)) {
            break;
        }
        for (uint32_t p = 0; p + 1 < n; ++p) {
            for (uint32_t q = p + 1; q < n; ++q) {
                const double apq = at(m, p, q);
                if (std::fabs(apq) < 1e-300) {
                    continue;
                }
                const double app = at(m, p, p), aqq = at(m, q, q);
                const double theta = (aqq - app) / (2.0 * apq);
                const double t = (theta >= 0.0 ? 1.0 : -1.0) / (std::fabs(theta) + std::sqrt(theta * theta + 1.0));
                const double c = 1.0 / std::sqrt(t * t + 1.0);
                const double s = t * c;
                for (uint32_t r = 0; r < n; ++r) {
                    const double mrp = at(m, r, p), mrq = at(m, r, q);
                    at(m, r, p) = c * mrp - s * mrq;
                    at(m, r, q) = s * mrp + c * mrq;
                }
                for (uint32_t r = 0; r < n; ++r) {
                    const double mpr = at(m, p, r), mqr = at(m, q, r);
                    at(m, p, r) = c * mpr - s * mqr;
                    at(m, q, r) = s * mpr + c * mqr;
                }
                for (uint32_t r = 0; r < n; ++r) {
                    const double vrp = at(v, r, p), vrq = at(v, r, q);
                    at(v, r, p) = c * vrp - s * vrq;
                    at(v, r, q) = s * vrp + c * vrq;
                }
            }
        }
    }
    std::vector<uint32_t> order(n);
    std::iota(order.begin(), order.end(), 0u);
    std::sort(order.begin(), order.end(), [&](uint32_t i, uint32_t j) { return at(m, i, i) > at(m, j, j); });
    values.resize(n);
    vecs.assign(static_cast<size_t>(n) * n, 0.0);
    for (uint32_t c = 0; c < n; ++c) {
        values[c] = at(m, order[c], order[c]);
        for (uint32_t r = 0; r < n; ++r) {
            vecs[static_cast<size_t>(r) * n + c] = at(v, r, order[c]);
        }
    }
}

uint32_t orthonormalizeColumns(std::span<double> q, uint32_t dim, uint32_t k, std::span<const double> fixed,
                               uint32_t fixedCount, uint64_t seed) {
    cynnl::Rng rng(seed);
    uint32_t replaced = 0;
    auto col = [&](std::span<double> m, uint32_t j) { return m.subspan(static_cast<size_t>(j) * dim, dim); };
    auto projectOut = [&](std::span<double> x, std::span<const double> b) {
        double d = 0.0;
        for (uint32_t i = 0; i < dim; ++i) {
            d += x[i] * b[i];
        }
        for (uint32_t i = 0; i < dim; ++i) {
            x[i] -= d * b[i];
        }
    };
    for (uint32_t j = 0; j < k; ++j) {
        std::span<double> x = col(q, j);
        double before = 0.0;
        for (double e : x) {
            before += e * e;
        }
        for (int attempt = 0; attempt < 4; ++attempt) {
            for (int pass = 0; pass < 2; ++pass) {
                for (uint32_t f = 0; f < fixedCount; ++f) {
                    projectOut(x, fixed.subspan(static_cast<size_t>(f) * dim, dim));
                }
                for (uint32_t p = 0; p < j; ++p) {
                    projectOut(x, col(q, p));
                }
            }
            double nrm = 0.0;
            for (double e : x) {
                nrm += e * e;
            }
            if (nrm > 1e-20 * std::max(before, 1e-300) && nrm > 1e-200) {
                const double inv = 1.0 / std::sqrt(nrm);
                for (double& e : x) {
                    e *= inv;
                }
                break;
            }
            ++replaced;
            for (double& e : x) {
                e = static_cast<double>(rng.nextUniform(-1.0f, 1.0f));
            }
            before = 0.0;
            for (double e : x) {
                before += e * e;
            }
        }
    }
    return replaced;
}

PcaResult principalComponents(std::span<const float> snapshots, uint32_t dim, uint32_t count, uint32_t k,
                              uint32_t iterations, uint64_t seed, std::span<const double> fixed, uint32_t fixedCount) {
    PcaResult res;
    res.dim = dim;
    k = std::min(k, std::min(dim, count));
    res.k = k;
    if (k == 0u) {
        return res;
    }
    const uint32_t p = std::min(dim, k + std::max<uint32_t>(8u, k / 2u));

    // Working copy with the fixed directions projected out (double precision).
    std::vector<double> x(static_cast<size_t>(dim) * count);
    cynnl::parallelFor(count, [&](uint32_t b, uint32_t e, uint32_t) {
        for (uint32_t s = b; s < e; ++s) {
            double* xs = x.data() + static_cast<size_t>(s) * dim;
            const float* src = snapshots.data() + static_cast<size_t>(s) * dim;
            for (uint32_t i = 0; i < dim; ++i) {
                xs[i] = src[i];
            }
            for (uint32_t f = 0; f < fixedCount; ++f) {
                const double* fb = fixed.data() + static_cast<size_t>(f) * dim;
                double d = 0.0;
                for (uint32_t i = 0; i < dim; ++i) {
                    d += xs[i] * fb[i];
                }
                for (uint32_t i = 0; i < dim; ++i) {
                    xs[i] -= d * fb[i];
                }
            }
        }
    }, 16u);
    double total = 0.0;
    for (double e : x) {
        total += e * e;
    }
    res.totalVariance = total / static_cast<double>(count);

    std::vector<double> q(static_cast<size_t>(dim) * p);
    cynnl::Rng rng(seed);
    for (double& e : q) {
        e = static_cast<double>(rng.nextUniform(-1.0f, 1.0f));
    }
    orthonormalizeColumns(q, dim, p, fixed, fixedCount, seed + 1u);

    std::vector<double> y(static_cast<size_t>(count) * p);
    // y = X^T q  (count x p, row-major)
    auto projectSnapshots = [&]() {
        cynnl::parallelFor(count, [&](uint32_t b, uint32_t e, uint32_t) {
            for (uint32_t s = b; s < e; ++s) {
                const double* xs = x.data() + static_cast<size_t>(s) * dim;
                for (uint32_t j = 0; j < p; ++j) {
                    const double* qj = q.data() + static_cast<size_t>(j) * dim;
                    double d = 0.0;
                    for (uint32_t i = 0; i < dim; ++i) {
                        d += xs[i] * qj[i];
                    }
                    y[static_cast<size_t>(s) * p + j] = d;
                }
            }
        }, 16u);
    };
    for (uint32_t it = 0; it < iterations; ++it) {
        projectSnapshots();
        // q = X y  (dim x p, column-major), parallel over blocks of rows.
        cynnl::parallelFor(dim, [&](uint32_t b, uint32_t e, uint32_t) {
            std::vector<double> acc(static_cast<size_t>(e - b) * p, 0.0);
            for (uint32_t s = 0; s < count; ++s) {
                const double* xs = x.data() + static_cast<size_t>(s) * dim;
                const double* ys = y.data() + static_cast<size_t>(s) * p;
                for (uint32_t i = b; i < e; ++i) {
                    const double xv = xs[i];
                    if (xv == 0.0) {
                        continue;
                    }
                    double* a = acc.data() + static_cast<size_t>(i - b) * p;
                    for (uint32_t j = 0; j < p; ++j) {
                        a[j] += xv * ys[j];
                    }
                }
            }
            for (uint32_t i = b; i < e; ++i) {
                for (uint32_t j = 0; j < p; ++j) {
                    q[static_cast<size_t>(j) * dim + i] = acc[static_cast<size_t>(i - b) * p + j];
                }
            }
        }, 32u);
        orthonormalizeColumns(q, dim, p, fixed, fixedCount, seed + 2u + it);
    }
    // Rayleigh-Ritz: S = y^T y / count (p x p), eigenvectors rotate q.
    projectSnapshots();
    std::vector<double> sm(static_cast<size_t>(p) * p, 0.0);
    for (uint32_t s = 0; s < count; ++s) {
        const double* ys = y.data() + static_cast<size_t>(s) * p;
        for (uint32_t a = 0; a < p; ++a) {
            for (uint32_t b2 = a; b2 < p; ++b2) {
                sm[static_cast<size_t>(a) * p + b2] += ys[a] * ys[b2];
            }
        }
    }
    for (uint32_t a = 0; a < p; ++a) {
        for (uint32_t b2 = a; b2 < p; ++b2) {
            sm[static_cast<size_t>(a) * p + b2] /= static_cast<double>(count);
            sm[static_cast<size_t>(b2) * p + a] = sm[static_cast<size_t>(a) * p + b2];
        }
    }
    std::vector<double> evals, evecs;
    symmetricEigen(sm, p, evals, evecs);
    res.basis.assign(static_cast<size_t>(dim) * k, 0.0);
    res.variance.assign(evals.begin(), evals.begin() + k);
    for (uint32_t c = 0; c < k; ++c) {
        double* dst = res.basis.data() + static_cast<size_t>(c) * dim;
        for (uint32_t j = 0; j < p; ++j) {
            const double w = evecs[static_cast<size_t>(j) * p + c];
            const double* qj = q.data() + static_cast<size_t>(j) * dim;
            for (uint32_t i = 0; i < dim; ++i) {
                dst[i] += w * qj[i];
            }
        }
    }
    orthonormalizeColumns(res.basis, dim, k, fixed, fixedCount, seed + 999u);
    return res;
}

} // namespace cynsb
