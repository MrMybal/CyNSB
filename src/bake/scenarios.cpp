// Copyright (c) 2026 CyNSB Contributors
// SPDX-License-Identifier: MIT

#include "cynsb/bake/scenarios.hpp"

#include <cynnl/core/types.hpp>

#include <algorithm>
#include <cmath>
#include <numbers>

namespace cynsb::bake {

namespace {

Vec3 randomUnit(cynnl::Rng& rng) {
    for (;;) {
        const Vec3 v{rng.nextUniform(-1.0f, 1.0f), rng.nextUniform(-1.0f, 1.0f), rng.nextUniform(-1.0f, 1.0f)};
        const float l = length(v);
        if (l > 0.1f && l <= 1.0f) {
            return v / l;
        }
    }
}

std::vector<Scenario> ballScenarios(const TetMesh& mesh, uint32_t count, uint32_t frames, uint64_t seed) {
    const Aabb box = computeAabb(mesh.restPositions);
    const float radius = 0.5f * (box.hi.y - box.lo.y);
    cynnl::Rng rng(seed);
    std::vector<Scenario> out;
    for (uint32_t i = 0; i < count; ++i) {
        Scenario s;
        s.frames = frames;
        s.colliders.push_back(Collider::plane({0.0f, 1.0f, 0.0f}, 0.0f, 0.7f));
        if (i == 0u) {
            s.name = "ball_drop_1m";
            s.translation = {0.0f, radius + 1.0f, 0.0f};
        } else {
            s.name = "ball_random_" + std::to_string(i);
            const float h = rng.nextUniform(0.2f, 1.3f);
            s.translation = {rng.nextUniform(-0.2f, 0.2f), radius + h, rng.nextUniform(-0.2f, 0.2f)};
            s.rotation = Quat::fromAxisAngle(randomUnit(rng), rng.nextUniform(0.0f, 3.1f));
            s.linearVelocity = {rng.nextUniform(-1.5f, 1.5f), rng.nextUniform(-3.0f, 0.5f), rng.nextUniform(-1.5f, 1.5f)};
            s.angularVelocity = randomUnit(rng) * rng.nextUniform(0.0f, 8.0f);
            s.colliders[0].friction = rng.nextUniform(0.3f, 0.9f);
            if (i % 3u == 2u) {
                // Off-axis impact on a static sphere.
                s.colliders.push_back(Collider::sphere({rng.nextUniform(-0.1f, 0.1f), 0.12f, 0.0f}, 0.12f, 0.6f));
            }
            if (i % 4u == 3u) {
                // Wall the ball bounces against.
                s.colliders.push_back(Collider::box({0.6f, 0.5f, 0.0f}, {0.05f, 0.5f, 1.0f}, Quat{}, 0.5f));
                s.linearVelocity.x = std::fabs(s.linearVelocity.x) + 1.5f;
            }
        }
        out.push_back(std::move(s));
    }
    return out;
}

std::vector<Scenario> beamScenarios(const TetMesh& mesh, uint32_t count, uint32_t frames, uint64_t seed) {
    const Aabb box = computeAabb(mesh.restPositions);
    const float length = box.hi.x - box.lo.x;
    std::vector<uint32_t> tip;
    for (uint32_t v = 0; v < mesh.vertexCount(); ++v) {
        if (mesh.restPositions[v].x >= box.hi.x - 1e-4f * length) {
            tip.push_back(v);
        }
    }
    const Vec3 tipCentre{box.hi.x, 0.5f * (box.lo.y + box.hi.y), 0.5f * (box.lo.z + box.hi.z)};
    const float duration = static_cast<float>(frames) / 60.0f;
    cynnl::Rng rng(seed);
    std::vector<Scenario> out;
    for (uint32_t i = 0; i < count; ++i) {
        Scenario s;
        s.frames = frames;
        ForceProgram f;
        f.vertices = tip;
        f.axisPoint = tipCentre;
        f.tStart = 0.0f;
        f.tEnd = 0.4f * duration;
        switch (i % 6u) {
        case 0: s.name = "beam_gravity_release"; break;
        case 1:
            s.name = "beam_tip_down";
            f.totalForce = {0.0f, -rng.nextUniform(20.0f, 80.0f), 0.0f};
            break;
        case 2:
            s.name = "beam_tip_up";
            f.totalForce = {0.0f, rng.nextUniform(30.0f, 100.0f), 0.0f};
            break;
        case 3:
            s.name = "beam_tip_side";
            f.totalForce = {0.0f, 0.0f, (rng.nextUniform01() < 0.5f ? -1.0f : 1.0f) * rng.nextUniform(20.0f, 80.0f)};
            break;
        case 4:
            s.name = "beam_torsion";
            f.torque = (rng.nextUniform01() < 0.5f ? -1.0f : 1.0f) * rng.nextUniform(8.0f, 30.0f);
            break;
        default:
            s.name = "beam_combined";
            f.totalForce = randomUnit(rng) * rng.nextUniform(10.0f, 70.0f);
            f.totalForce.x *= 0.3f;
            f.torque = rng.nextUniform(-20.0f, 20.0f);
            f.tStart = rng.nextUniform(0.0f, 0.2f) * duration;
            f.tEnd = f.tStart + rng.nextUniform(0.15f, 0.5f) * duration;
            break;
        }
        if (i >= 6u && i % 6u != 0u) {
            s.name += "_" + std::to_string(i);
            f.totalForce = f.totalForce * rng.nextUniform(0.5f, 1.2f);
            f.torque *= rng.nextUniform(0.5f, 1.2f);
        }
        if (i % 6u != 0u) {
            s.forces.push_back(std::move(f));
        }
        out.push_back(std::move(s));
    }
    return out;
}

std::vector<Scenario> tireScenarios(const TetMesh& mesh, uint32_t count, uint32_t frames, uint64_t seed) {
    const Aabb box = computeAabb(mesh.restPositions);
    const float bottom = box.lo.y;
    const float duration = static_cast<float>(frames) / 60.0f;
    std::vector<uint32_t> tread;
    for (uint32_t v = 0; v < mesh.vertexCount(); ++v) {
        if (mesh.restPositions[v].y >= box.hi.y - 0.06f * (box.hi.y - box.lo.y)) {
            tread.push_back(v);
        }
    }
    cynnl::Rng rng(seed);
    std::vector<Scenario> out;
    for (uint32_t i = 0; i < count; ++i) {
        Scenario s;
        s.frames = frames;
        s.colliders.push_back(Collider::plane({0.0f, 1.0f, 0.0f}, bottom - 0.01f, 0.9f));
        const float depth = i == 0u ? 0.05f : rng.nextUniform(0.01f, 0.07f);
        const float t1 = i == 0u ? 0.35f * duration : rng.nextUniform(0.15f, 0.45f) * duration;
        const float hold = i == 0u ? 0.25f * duration : rng.nextUniform(0.05f, 0.3f) * duration;
        const float t2 = rng.nextUniform(0.05f, 0.2f) * duration;
        PlaneProgram p;
        p.collider = 0u;
        p.keys = {{0.0f, bottom - 0.01f}, {t1, bottom + depth}, {t1 + hold, bottom + depth},
                  {t1 + hold + t2, bottom - 0.01f}};
        s.planes.push_back(std::move(p));
        s.name = i == 0u ? "tire_load" : "tire_random_" + std::to_string(i);
        if (i > 0u && i % 3u == 1u) {
            // Rolling road: the plate slides under the tire (shear in the contact patch).
            s.colliders[0].velocity = {rng.nextUniform(-1.0f, 1.0f), 0.0f, 0.0f};
        }
        if (i > 0u && i % 3u == 2u) {
            ForceProgram f;
            f.vertices = tread;
            f.totalForce = {rng.nextUniform(-150.0f, 150.0f), rng.nextUniform(-200.0f, 0.0f), rng.nextUniform(-250.0f, 250.0f)};
            f.tStart = rng.nextUniform(0.0f, 0.5f) * duration;
            f.tEnd = f.tStart + rng.nextUniform(0.1f, 0.4f) * duration;
            s.forces.push_back(std::move(f));
        }
        out.push_back(std::move(s));
    }
    return out;
}

} // namespace

std::vector<Scenario> makeScenarios(ShapeKind shape, const TetMesh& mesh, uint32_t count, uint32_t frames,
                                    uint64_t seed) {
    switch (shape) {
    case ShapeKind::Ball: return ballScenarios(mesh, count, frames, seed);
    case ShapeKind::Beam: return beamScenarios(mesh, count, frames, seed);
    case ShapeKind::Tire: return tireScenarios(mesh, count, frames, seed);
    case ShapeKind::Custom: break;
    }
    return ballScenarios(mesh, count, frames, seed);
}

void scenarioFrame(const Scenario& sc, uint32_t frame, std::span<const Vec3> positions,
                   std::vector<Collider>& colliders, std::vector<VertexForce>& forces) {
    const float t = static_cast<float>(frame) * sc.frameDt;
    colliders = sc.colliders;
    for (const PlaneProgram& p : sc.planes) {
        if (p.collider >= colliders.size() || p.keys.empty()) {
            continue;
        }
        Collider& c = colliders[p.collider];
        float offset = p.keys.back().second;
        float rate = 0.0f;
        if (t <= p.keys.front().first) {
            offset = p.keys.front().second;
        } else {
            for (size_t k = 0; k + 1 < p.keys.size(); ++k) {
                const auto [ta, oa] = p.keys[k];
                const auto [tb, ob] = p.keys[k + 1];
                if (t >= ta && t < tb) {
                    const float a = (t - ta) / std::max(tb - ta, 1e-6f);
                    offset = oa + (ob - oa) * a;
                    rate = (ob - oa) / std::max(tb - ta, 1e-6f);
                    break;
                }
            }
        }
        c.offset = offset;
        c.velocity = sc.colliders[p.collider].velocity + c.normal * rate;
    }
    forces.clear();
    for (const ForceProgram& f : sc.forces) {
        if (t < f.tStart || t >= f.tEnd || f.vertices.empty()) {
            continue;
        }
        const Vec3 per = f.totalForce * (1.0f / static_cast<float>(f.vertices.size()));
        float sumR2 = 0.0f;
        if (f.torque != 0.0f) {
            for (uint32_t v : f.vertices) {
                const Vec3 r = positions[v] - f.axisPoint;
                const Vec3 rp = r - f.axis * dot(r, f.axis);
                sumR2 += dot(rp, rp);
            }
        }
        const float c = sumR2 > 1e-12f ? f.torque / sumR2 : 0.0f;
        for (uint32_t v : f.vertices) {
            Vec3 force = per;
            if (c != 0.0f) {
                const Vec3 r = positions[v] - f.axisPoint;
                const Vec3 rp = r - f.axis * dot(r, f.axis);
                force += cross(f.axis, rp) * c;
            }
            forces.push_back({v, force});
        }
    }
}

} // namespace cynsb::bake
