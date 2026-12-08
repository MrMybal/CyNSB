// Copyright (c) 2026 CyNSB Contributors
// SPDX-License-Identifier: MIT

#include "cynsb/core/visual_mesh.hpp"

#include <cynnl/core/thread_pool.hpp>

#include <algorithm>
#include <cmath>
#include <limits>
#include <unordered_map>

namespace cynsb {

namespace {

// Analytic shape the subdivided surface is projected back onto.
struct ShapeProjector {
    ShapeKind kind = ShapeKind::Custom;
    Vec3 center{};
    float radius = 0.0f;                         // Ball
    float major = 0.0f, rhoMin = 0.0f, rhoMax = 0.0f; // Tire (axle along Z through the origin)

    explicit ShapeProjector(const NsbModel& m) : kind(m.shape) {
        const Aabb box = computeAabb(m.mesh.restPositions);
        if (kind == ShapeKind::Ball) {
            center = (box.lo + box.hi) * 0.5f;
            radius = 0.5f * (box.hi.x - box.lo.x);
        } else if (kind == ShapeKind::Tire) {
            float rMin = std::numeric_limits<float>::max(), rMax = 0.0f;
            for (const Vec3& x : m.mesh.restPositions) {
                const float r = std::sqrt(x.x * x.x + x.y * x.y);
                rMin = std::min(rMin, r);
                rMax = std::max(rMax, r);
            }
            major = 0.5f * (rMin + rMax);
            rhoMin = std::numeric_limits<float>::max();
            for (const Vec3& x : m.mesh.restPositions) {
                const float rho = length(x - tubeCentre(x));
                rhoMax = std::max(rhoMax, rho);
                rhoMin = std::min(rhoMin, rho);
            }
        }
    }

    [[nodiscard]] Vec3 tubeCentre(const Vec3& p) const noexcept {
        const float rxy = std::max(1e-9f, std::sqrt(p.x * p.x + p.y * p.y));
        return {p.x / rxy * major, p.y / rxy * major, 0.0f};
    }

    [[nodiscard]] Vec3 operator()(const Vec3& p) const noexcept {
        if (kind == ShapeKind::Ball) {
            return center + normalizeOr(p - center, Vec3{0.0f, 1.0f, 0.0f}) * radius;
        }
        if (kind == ShapeKind::Tire) {
            const Vec3 c = tubeCentre(p);
            const Vec3 o = p - c;
            const float target = length(o) > 0.5f * (rhoMin + rhoMax) ? rhoMax : rhoMin;
            return c + normalizeOr(o, Vec3{0.0f, 0.0f, 1.0f}) * target;
        }
        return p;
    }
};

} // namespace

VisualMesh makeVisualMesh(const NsbModel& model, uint32_t targetVertices) {
    VisualMesh vm;
    // Start from the tet surface (compact vertex numbering).
    std::unordered_map<uint32_t, uint32_t> remap;
    for (const auto& f : model.mesh.surface) {
        std::array<uint32_t, 3> t{};
        for (int k = 0; k < 3; ++k) {
            auto it = remap.find(f[k]);
            if (it == remap.end()) {
                it = remap.emplace(f[k], static_cast<uint32_t>(vm.positions.size())).first;
                vm.positions.push_back(model.mesh.restPositions[f[k]]);
            }
            t[k] = it->second;
        }
        vm.triangles.push_back(t);
    }
    while (vm.positions.size() < targetVertices && vm.positions.size() < (1u << 24)) {
        std::unordered_map<uint64_t, uint32_t> mids;
        mids.reserve(vm.triangles.size() * 2u);
        auto mid = [&](uint32_t a, uint32_t b) {
            const uint64_t key = a < b ? (static_cast<uint64_t>(a) << 32) | b : (static_cast<uint64_t>(b) << 32) | a;
            auto it = mids.find(key);
            if (it != mids.end()) {
                return it->second;
            }
            const uint32_t idx = static_cast<uint32_t>(vm.positions.size());
            vm.positions.push_back((vm.positions[a] + vm.positions[b]) * 0.5f);
            mids.emplace(key, idx);
            return idx;
        };
        std::vector<std::array<uint32_t, 3>> next;
        next.reserve(vm.triangles.size() * 4u);
        for (const auto& t : vm.triangles) {
            const uint32_t ab = mid(t[0], t[1]), bc = mid(t[1], t[2]), ca = mid(t[2], t[0]);
            next.push_back({t[0], ab, ca});
            next.push_back({ab, t[1], bc});
            next.push_back({ca, bc, t[2]});
            next.push_back({ab, bc, ca});
        }
        vm.triangles = std::move(next);
    }
    if (model.shape == ShapeKind::Ball || model.shape == ShapeKind::Tire) {
        const ShapeProjector project(model);
        for (Vec3& p : vm.positions) {
            p = project(p);
        }
    }
    return vm;
}

Result<EmbeddedVisualMesh> EmbeddedVisualMesh::create(std::shared_ptr<const NsbModel> model, VisualMesh mesh) {
    if (!model) {
        return Status::error(StatusCode::InvalidArgument, "EmbeddedVisualMesh: null model");
    }
    const uint32_t nv = mesh.vertexCount();
    if (nv == 0u) {
        return Status::error(StatusCode::InvalidArgument, "EmbeddedVisualMesh: empty visual mesh");
    }
    for (const auto& t : mesh.triangles) {
        if (t[0] >= nv || t[1] >= nv || t[2] >= nv) {
            return Status::error(StatusCode::InvalidArgument, "EmbeddedVisualMesh: triangle index out of range");
        }
    }
    const NsbModel& m = *model;
    const uint32_t d = m.latentDim;
    const auto& X = m.mesh.restPositions;

    // Uniform grid over the tets' bounding boxes.
    const Aabb box = computeAabb(X);
    const Vec3 ext = box.hi - box.lo;
    const float pad = 0.05f * std::max({ext.x, ext.y, ext.z}) + 1e-6f;
    const Vec3 lo = box.lo - Vec3{pad, pad, pad};
    const Vec3 hi = box.hi + Vec3{pad, pad, pad};
    constexpr int G = 24;
    const Vec3 cell = (hi - lo) * (1.0f / G);
    auto cellOf = [&](const Vec3& p, int& i, int& j, int& k) {
        i = std::clamp(static_cast<int>((p.x - lo.x) / cell.x), 0, G - 1);
        j = std::clamp(static_cast<int>((p.y - lo.y) / cell.y), 0, G - 1);
        k = std::clamp(static_cast<int>((p.z - lo.z) / cell.z), 0, G - 1);
    };
    std::vector<std::vector<uint32_t>> grid(static_cast<size_t>(G) * G * G);
    std::vector<Mat3> invDm(m.mesh.tets.size());
    for (uint32_t t = 0; t < m.mesh.tetCount(); ++t) {
        const auto& tet = m.mesh.tets[t];
        Vec3 tlo = X[tet[0]], thi = X[tet[0]];
        for (int a = 1; a < 4; ++a) {
            tlo = vmin(tlo, X[tet[a]]);
            thi = vmax(thi, X[tet[a]]);
        }
        int i0, j0, k0, i1, j1, k1;
        cellOf(tlo, i0, j0, k0);
        cellOf(thi, i1, j1, k1);
        for (int k = k0; k <= k1; ++k)
            for (int j = j0; j <= j1; ++j)
                for (int i = i0; i <= i1; ++i)
                    grid[(static_cast<size_t>(k) * G + j) * G + i].push_back(t);
        const Mat3d dm{Vec3d(X[tet[1]] - X[tet[0]]), Vec3d(X[tet[2]] - X[tet[0]]), Vec3d(X[tet[3]] - X[tet[0]])};
        Mat3d inv;
        inverse(dm, inv);
        invDm[t] = Mat3(inv);
    }
    auto bary = [&](uint32_t t, const Vec3& p, float w[4]) {
        const Vec3 l = invDm[t] * (p - X[m.mesh.tets[t][0]]);
        w[1] = l.x;
        w[2] = l.y;
        w[3] = l.z;
        w[0] = 1.0f - l.x - l.y - l.z;
        return std::min({w[0], w[1], w[2], w[3]});
    };

    EmbeddedVisualMesh e;
    e.embedding_.resize(nv);
    cynnl::parallelFor(nv, [&](uint32_t b, uint32_t en, uint32_t) {
        for (uint32_t v = b; v < en; ++v) {
            const Vec3& p = mesh.positions[v];
            int ci, cj, ck;
            cellOf(p, ci, cj, ck);
            float best = -std::numeric_limits<float>::max();
            TetEmbedding emb;
            auto consider = [&](uint32_t t) {
                float w[4];
                const float s = bary(t, p, w);
                if (s > best) {
                    best = s;
                    emb.tet = t;
                    std::copy(w, w + 4, emb.weights);
                }
            };
            for (int r = 0; r <= G && best < -1e-4f; ++r) {
                for (int k = std::max(0, ck - r); k <= std::min(G - 1, ck + r); ++k)
                    for (int j = std::max(0, cj - r); j <= std::min(G - 1, cj + r); ++j)
                        for (int i = std::max(0, ci - r); i <= std::min(G - 1, ci + r); ++i) {
                            if (std::max({std::abs(i - ci), std::abs(j - cj), std::abs(k - ck)}) != r) {
                                continue;
                            }
                            for (uint32_t t : grid[(static_cast<size_t>(k) * G + j) * G + i]) {
                                consider(t);
                            }
                        }
                // A point outside the mesh: stop after the first ring that found candidates (+1).
                if (best > -std::numeric_limits<float>::max() && r >= 1) {
                    break;
                }
            }
            e.embedding_[v] = emb;
        }
    }, 256u);

    e.basis_.assign(static_cast<size_t>(nv) * 3u * d, 0.0f);
    e.restLocal_.resize(nv);
    for (uint32_t v = 0; v < nv; ++v) {
        const TetEmbedding& emb = e.embedding_[v];
        const auto& tet = m.mesh.tets[emb.tet];
        float* dst = e.basis_.data() + static_cast<size_t>(v) * 3u * d;
        for (int a = 0; a < 4; ++a) {
            const float w = emb.weights[a];
            const float* src = m.basis.data() + static_cast<size_t>(tet[a]) * 3u * d;
            for (uint32_t c = 0; c < 3u * d; ++c) {
                dst[c] += w * src[c];
            }
        }
        e.restLocal_[v] = mesh.positions[v] - m.restCom;
    }

    // CSR adjacency vertex -> triangles.
    e.adjOffsets_.assign(nv + 1u, 0u);
    for (const auto& t : mesh.triangles) {
        for (uint32_t a : t) {
            ++e.adjOffsets_[a + 1u];
        }
    }
    for (uint32_t v = 0; v < nv; ++v) {
        e.adjOffsets_[v + 1u] += e.adjOffsets_[v];
    }
    e.adjTriangles_.resize(e.adjOffsets_[nv]);
    std::vector<uint32_t> fill(e.adjOffsets_.begin(), e.adjOffsets_.end() - 1);
    for (uint32_t ti = 0; ti < mesh.triangles.size(); ++ti) {
        for (uint32_t a : mesh.triangles[ti]) {
            e.adjTriangles_[fill[a]++] = ti;
        }
    }
    e.scratch_.resize(nv);
    e.mesh_ = std::move(mesh);
    e.model_ = std::move(model);
    return e;
}

void EmbeddedVisualMesh::computeNormals(std::span<const Vec3> positions, std::span<Vec3> normals) const {
    const uint32_t nv = mesh_.vertexCount();
    cynnl::parallelFor(nv, [&](uint32_t b, uint32_t en, uint32_t) {
        for (uint32_t v = b; v < en; ++v) {
            Vec3 n{};
            for (uint32_t a = adjOffsets_[v]; a < adjOffsets_[v + 1u]; ++a) {
                const auto& t = mesh_.triangles[adjTriangles_[a]];
                n += cross(positions[t[1]] - positions[t[0]], positions[t[2]] - positions[t[0]]);
            }
            normals[v] = normalizeOr(n, Vec3{0.0f, 1.0f, 0.0f});
        }
    }, 1024u);
}

Status EmbeddedVisualMesh::reconstruct(SubspaceDecoder& decoder, const BodyTransform& xf, std::span<const float> q,
                                       std::span<Vec3> positions, std::span<Vec3> normals, bool withResidual) const {
    const uint32_t nv = mesh_.vertexCount();
    const uint32_t d = model_->latentDim;
    if (positions.size() < nv || normals.size() < nv || q.size() < d) {
        return Status::error(StatusCode::InvalidArgument, "EmbeddedVisualMesh: span too small");
    }
    std::vector<Vec3>& u = scratch_;
    for (uint32_t v = 0; v < nv; ++v) {
        const float* b = basis_.data() + static_cast<size_t>(v) * 3u * d;
        float acc[3] = {0.0f, 0.0f, 0.0f};
        for (uint32_t a = 0; a < 3; ++a) {
            for (uint32_t k = 0; k < d; ++k) {
                acc[a] += b[a * d + k] * q[k];
            }
        }
        u[v] = {acc[0], acc[1], acc[2]};
    }
    if (withResidual && model_->hasDecoder) {
        // The decoder is evaluated where it was trained - on the simulation vertices (zero on
        // anchored ones) - and interpolated with the tet embedding, like the basis.
        const NsbModel& m = *model_;
        std::vector<Vec3> res(m.vertexCount(), Vec3{});
        Status st = decoder.addResidual(q, m.mesh.restPositions, res);
        if (!st.ok()) {
            return st;
        }
        for (uint32_t v = 0; v < nv; ++v) {
            const TetEmbedding& emb = embedding_[v];
            const auto& tet = m.mesh.tets[emb.tet];
            for (int a = 0; a < 4; ++a) {
                if (m.mesh.anchored[tet[a]] == 0u) {
                    u[v] += res[tet[a]] * emb.weights[a];
                }
            }
        }
    }
    const Mat3 r = xf.rotation.toMat3();
    for (uint32_t v = 0; v < nv; ++v) {
        positions[v] = xf.position + r * (restLocal_[v] + u[v]);
    }
    computeNormals(positions, normals);
    return Status::success();
}

} // namespace cynsb
