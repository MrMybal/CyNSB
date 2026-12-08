// Copyright (c) 2026 CyNSB Contributors
// SPDX-License-Identifier: MIT
//
// Analytic static / kinematic colliders shared by the reference FEM and the reduced stepper:
// half-space planes, spheres and oriented boxes. The host moves them between frames (a rising
// ground plate, a falling piston...) by writing their fields; CyNSB never owns a physics world.

#pragma once

#include "cynsb/core/math.hpp"

#include <cstdint>
#include <span>
#include <vector>

namespace cynsb {

enum class ColliderType : uint32_t {
    Plane = 0,  // solid half-space {x : dot(n, x) < offset}
    Sphere = 1, // solid ball
    Box = 2     // solid oriented box
};

struct Collider {
    ColliderType type = ColliderType::Plane;
    Vec3 normal{0.0f, 1.0f, 0.0f}; // Plane: unit normal pointing out of the solid
    float offset = 0.0f;           // Plane: dot(normal, x) == offset on the surface
    Vec3 center{0.0f, 0.0f, 0.0f}; // Sphere / Box
    float radius = 0.5f;           // Sphere
    Vec3 halfExtents{0.5f, 0.5f, 0.5f}; // Box
    Quat rotation{};               // Box orientation (local -> world)
    Vec3 velocity{0.0f, 0.0f, 0.0f};    // surface velocity (kinematic colliders), used for friction
    float friction = 0.6f;         // Coulomb coefficient

    [[nodiscard]] static Collider plane(const Vec3& normal, float offset, float friction = 0.6f) noexcept;
    [[nodiscard]] static Collider sphere(const Vec3& center, float radius, float friction = 0.6f) noexcept;
    [[nodiscard]] static Collider box(const Vec3& center, const Vec3& halfExtents,
                                      const Quat& rotation = {}, float friction = 0.6f) noexcept;
};

// Signed distance (> 0 outside) from p to the collider surface and the outward unit normal at the
// closest surface point.
struct ColliderQuery {
    float distance = 0.0f;
    Vec3 normal{0.0f, 1.0f, 0.0f};
};

[[nodiscard]] ColliderQuery queryCollider(const Collider& c, const Vec3& p) noexcept;

} // namespace cynsb
