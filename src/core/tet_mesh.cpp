// Copyright (c) 2026 CyNSB Contributors
// SPDX-License-Identifier: MIT

#include "cynsb/core/tet_mesh.hpp"

#include <algorithm>
#include <cmath>
#include <numbers>
#include <unordered_map>

namespace cynsb {

namespace {

// Freudenthal (Kuhn) split of a hexahedral cell into 6 tets. corner(i, j, k) returns the vertex
// index of the cell corner with local coordinates (i, j, k) in {0, 1}^3. The split is conforming
// between neighbouring cells because every cell uses the same main diagonal (0,0,0)-(1,1,1).
template <typename CornerFn>
void splitCell(std::vector<std::array<uint32_t, 4>>& tets, CornerFn&& corner) {
    static constexpr int kPerms[6][3] = {{0, 1, 2}, {0, 2, 1}, {1, 0, 2}, {1, 2, 0}, {2, 0, 1}, {2, 1, 0}};
    for (const auto& p : kPerms) {
        int c[3] = {0, 0, 0};
        std::array<uint32_t, 4> t{};
        t[0] = corner(0, 0, 0);
        c[p[0]] = 1;
        t[1] = corner(c[0], c[1], c[2]);
        c[p[1]] = 1;
        t[2] = corner(c[0], c[1], c[2]);
        t[3] = corner(1, 1, 1);
        tets.push_back(t);
    }
}

void finalizeMesh(TetMesh& mesh) {
    if (mesh.anchored.size() != mesh.restPositions.size()) {
        mesh.anchored.assign(mesh.restPositions.size(), 0u);
    }
    orientTets(mesh);
    extractSurface(mesh);
}

uint64_t faceKey(uint32_t a, uint32_t b, uint32_t c) noexcept {
    uint32_t v[3] = {a, b, c};
    std::sort(v, v + 3);
    return (static_cast<uint64_t>(v[0]) << 42) | (static_cast<uint64_t>(v[1]) << 21) | static_cast<uint64_t>(v[2]);
}

} // namespace

bool TetMesh::hasAnchors() const noexcept {
    return std::any_of(anchored.begin(), anchored.end(), [](uint8_t a) { return a != 0u; });
}

TetMesh makeBallMesh(const BallMeshDesc& desc) {
    TetMesh mesh;
    const uint32_t n = std::max<uint32_t>(2u, desc.cellsPerAxis);
    const uint32_t np = n + 1u;
    mesh.restPositions.resize(static_cast<size_t>(np) * np * np);
    for (uint32_t k = 0; k < np; ++k) {
        for (uint32_t j = 0; j < np; ++j) {
            for (uint32_t i = 0; i < np; ++i) {
                const Vec3d p{-1.0 + 2.0 * i / n, -1.0 + 2.0 * j / n, -1.0 + 2.0 * k / n};
                const double rho = std::max({std::fabs(p.x), std::fabs(p.y), std::fabs(p.z)});
                Vec3d q{0.0, 0.0, 0.0};
                if (rho > 0.0) {
                    // Cube surface -> sphere surface ("elliptical grid" mapping), scaled by rho.
                    const Vec3d s = p / rho;
                    const double x2 = s.x * s.x, y2 = s.y * s.y, z2 = s.z * s.z;
                    q = Vec3d{s.x * std::sqrt(std::max(0.0, 1.0 - y2 / 2.0 - z2 / 2.0 + y2 * z2 / 3.0)),
                              s.y * std::sqrt(std::max(0.0, 1.0 - z2 / 2.0 - x2 / 2.0 + z2 * x2 / 3.0)),
                              s.z * std::sqrt(std::max(0.0, 1.0 - x2 / 2.0 - y2 / 2.0 + x2 * y2 / 3.0))} * rho;
                }
                mesh.restPositions[(static_cast<size_t>(k) * np + j) * np + i] = Vec3(q * static_cast<double>(desc.radius));
            }
        }
    }
    for (uint32_t k = 0; k < n; ++k) {
        for (uint32_t j = 0; j < n; ++j) {
            for (uint32_t i = 0; i < n; ++i) {
                splitCell(mesh.tets, [&](int a, int b, int c) {
                    return static_cast<uint32_t>(((k + c) * np + (j + b)) * np + (i + a));
                });
            }
        }
    }
    mesh.anchored.assign(mesh.restPositions.size(), 0u);
    finalizeMesh(mesh);
    return mesh;
}

TetMesh makeBeamMesh(const BeamMeshDesc& desc) {
    TetMesh mesh;
    const uint32_t nx = std::max<uint32_t>(1u, desc.cellsX);
    const uint32_t ny = std::max<uint32_t>(1u, desc.cellsY);
    const uint32_t nz = std::max<uint32_t>(1u, desc.cellsZ);
    const uint32_t px = nx + 1u, py = ny + 1u, pz = nz + 1u;
    mesh.restPositions.resize(static_cast<size_t>(px) * py * pz);
    mesh.anchored.assign(mesh.restPositions.size(), 0u);
    for (uint32_t k = 0; k < pz; ++k) {
        for (uint32_t j = 0; j < py; ++j) {
            for (uint32_t i = 0; i < px; ++i) {
                const size_t idx = (static_cast<size_t>(k) * py + j) * px + i;
                mesh.restPositions[idx] = Vec3{desc.length * static_cast<float>(i) / static_cast<float>(nx),
                                               desc.height * (static_cast<float>(j) / static_cast<float>(ny) - 0.5f),
                                               desc.width * (static_cast<float>(k) / static_cast<float>(nz) - 0.5f)};
                mesh.anchored[idx] = (i == 0u) ? 1u : 0u;
            }
        }
    }
    for (uint32_t k = 0; k < nz; ++k) {
        for (uint32_t j = 0; j < ny; ++j) {
            for (uint32_t i = 0; i < nx; ++i) {
                splitCell(mesh.tets, [&](int a, int b, int c) {
                    return static_cast<uint32_t>(((k + c) * py + (j + b)) * px + (i + a));
                });
            }
        }
    }
    finalizeMesh(mesh);
    return mesh;
}

TetMesh makeTireMesh(const TireMeshDesc& desc) {
    TetMesh mesh;
    const uint32_t nu = std::max<uint32_t>(6u, desc.segmentsMajor);
    const uint32_t nv = std::max<uint32_t>(6u, desc.segmentsTube);
    const uint32_t nr = std::max<uint32_t>(1u, desc.layers);
    const uint32_t pr = nr + 1u;
    const double twoPi = 2.0 * std::numbers::pi;
    mesh.restPositions.resize(static_cast<size_t>(nu) * nv * pr);
    mesh.anchored.assign(mesh.restPositions.size(), 0u);
    auto index = [&](uint32_t u, uint32_t v, uint32_t r) {
        return static_cast<uint32_t>((static_cast<size_t>(r) * nv + (v % nv)) * nu + (u % nu));
    };
    for (uint32_t r = 0; r < pr; ++r) {
        const double rho = desc.tubeInnerRadius + (desc.tubeOuterRadius - desc.tubeInnerRadius) * r / nr;
        for (uint32_t v = 0; v < nv; ++v) {
            const double av = twoPi * v / nv;
            for (uint32_t u = 0; u < nu; ++u) {
                const double au = twoPi * u / nu;
                const Vec3d radial{std::cos(au), std::sin(au), 0.0};
                const Vec3d centre = radial * static_cast<double>(desc.majorRadius);
                const Vec3d p = centre + radial * (rho * std::cos(av)) + Vec3d{0.0, 0.0, rho * std::sin(av)};
                const uint32_t idx = index(u, v, r);
                mesh.restPositions[idx] = Vec3(p);
                // v = pi points to the axle: the rim (bead seat) is clamped to the wheel.
                const double dv = std::fabs(av - std::numbers::pi);
                mesh.anchored[idx] = (dv <= desc.rimAngle + 1e-6) ? 1u : 0u;
            }
        }
    }
    for (uint32_t r = 0; r < nr; ++r) {
        for (uint32_t v = 0; v < nv; ++v) {
            for (uint32_t u = 0; u < nu; ++u) {
                splitCell(mesh.tets, [&](int a, int b, int c) { return index(u + a, v + b, r + c); });
            }
        }
    }
    finalizeMesh(mesh);
    return mesh;
}

TetMesh makeShapeMesh(ShapeKind kind) {
    switch (kind) {
    case ShapeKind::Ball: return makeBallMesh();
    case ShapeKind::Beam: return makeBeamMesh();
    case ShapeKind::Tire: return makeTireMesh();
    case ShapeKind::Custom: break;
    }
    return makeBallMesh();
}

float tetSignedVolume(std::span<const Vec3> x, const std::array<uint32_t, 4>& t) noexcept {
    const Vec3 a = x[t[1]] - x[t[0]];
    const Vec3 b = x[t[2]] - x[t[0]];
    const Vec3 c = x[t[3]] - x[t[0]];
    return dot(a, cross(b, c)) / 6.0f;
}

double meshVolume(const TetMesh& mesh, std::span<const Vec3> x) noexcept {
    double v = 0.0;
    for (const auto& t : mesh.tets) {
        const Vec3d a = Vec3d(x[t[1]]) - Vec3d(x[t[0]]);
        const Vec3d b = Vec3d(x[t[2]]) - Vec3d(x[t[0]]);
        const Vec3d c = Vec3d(x[t[3]]) - Vec3d(x[t[0]]);
        v += dot(a, cross(b, c)) / 6.0;
    }
    return v;
}

uint32_t orientTets(TetMesh& mesh, float eps) {
    uint32_t degenerate = 0;
    for (auto& t : mesh.tets) {
        const float v = tetSignedVolume(mesh.restPositions, t);
        if (v < 0.0f) {
            std::swap(t[2], t[3]);
        }
        if (std::fabs(v) <= eps) {
            ++degenerate;
        }
    }
    return degenerate;
}

void extractSurface(TetMesh& mesh) {
    struct FaceInfo {
        uint32_t count = 0;
        std::array<uint32_t, 3> f{};
        uint32_t opposite = 0;
    };
    std::unordered_map<uint64_t, FaceInfo> faces;
    faces.reserve(mesh.tets.size() * 4u);
    static constexpr int kFaces[4][4] = {{1, 2, 3, 0}, {0, 3, 2, 1}, {0, 1, 3, 2}, {0, 2, 1, 3}};
    for (const auto& t : mesh.tets) {
        for (const auto& fi : kFaces) {
            const uint32_t a = t[fi[0]], b = t[fi[1]], c = t[fi[2]];
            FaceInfo& info = faces[faceKey(a, b, c)];
            ++info.count;
            info.f = {a, b, c};
            info.opposite = t[fi[3]];
        }
    }
    mesh.surface.clear();
    for (const auto& [key, info] : faces) {
        (void)key;
        if (info.count != 1u) {
            continue;
        }
        std::array<uint32_t, 3> f = info.f;
        const Vec3& p0 = mesh.restPositions[f[0]];
        const Vec3 n = cross(mesh.restPositions[f[1]] - p0, mesh.restPositions[f[2]] - p0);
        if (dot(n, mesh.restPositions[info.opposite] - p0) > 0.0f) {
            std::swap(f[1], f[2]);
        }
        mesh.surface.push_back(f);
    }
    // Deterministic order (unordered_map iteration order is implementation-defined).
    std::sort(mesh.surface.begin(), mesh.surface.end(), [](const auto& a, const auto& b) {
        auto ka = a, kb = b;
        std::sort(ka.begin(), ka.end());
        std::sort(kb.begin(), kb.end());
        return ka < kb;
    });
}

std::vector<float> lumpedMasses(const TetMesh& mesh, float density) {
    std::vector<double> m(mesh.restPositions.size(), 0.0);
    for (const auto& t : mesh.tets) {
        const double v = std::fabs(static_cast<double>(tetSignedVolume(mesh.restPositions, t)));
        for (uint32_t k = 0; k < 4; ++k) {
            m[t[k]] += density * v * 0.25;
        }
    }
    std::vector<float> out(m.size());
    for (size_t i = 0; i < m.size(); ++i) {
        out[i] = static_cast<float>(m[i]);
    }
    return out;
}

std::vector<uint32_t> surfaceVertices(const TetMesh& mesh) {
    std::vector<uint32_t> v;
    v.reserve(mesh.surface.size() * 3u);
    for (const auto& f : mesh.surface) {
        v.insert(v.end(), f.begin(), f.end());
    }
    std::sort(v.begin(), v.end());
    v.erase(std::unique(v.begin(), v.end()), v.end());
    return v;
}

void computeSurfaceNormals(const TetMesh& mesh, std::span<const Vec3> x, std::span<Vec3> normals) {
    std::fill(normals.begin(), normals.end(), Vec3{0.0f, 0.0f, 0.0f});
    for (const auto& f : mesh.surface) {
        const Vec3 n = cross(x[f[1]] - x[f[0]], x[f[2]] - x[f[0]]);
        normals[f[0]] += n;
        normals[f[1]] += n;
        normals[f[2]] += n;
    }
    for (auto& n : normals) {
        const float l = length(n);
        n = l > 1e-20f ? n / l : Vec3{0.0f, 0.0f, 0.0f};
    }
}

Aabb computeAabb(std::span<const Vec3> x) noexcept {
    if (x.empty()) {
        return {};
    }
    Aabb b{x[0], x[0]};
    for (const Vec3& p : x) {
        b.lo = vmin(b.lo, p);
        b.hi = vmax(b.hi, p);
    }
    return b;
}

} // namespace cynsb
