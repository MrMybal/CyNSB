// Copyright (c) 2026 CyNSB Contributors
// SPDX-License-Identifier: MIT

#include "cynsb/core/colliders.hpp"

#include <algorithm>
#include <cmath>

namespace cynsb {

Collider Collider::plane(const Vec3& normal, float offset, float friction) noexcept {
    Collider c;
    c.type = ColliderType::Plane;
    c.normal = normalizeOr(normal, Vec3{0.0f, 1.0f, 0.0f});
    c.offset = offset;
    c.friction = friction;
    return c;
}

Collider Collider::sphere(const Vec3& center, float radius, float friction) noexcept {
    Collider c;
    c.type = ColliderType::Sphere;
    c.center = center;
    c.radius = radius;
    c.friction = friction;
    return c;
}

Collider Collider::box(const Vec3& center, const Vec3& halfExtents, const Quat& rotation, float friction) noexcept {
    Collider c;
    c.type = ColliderType::Box;
    c.center = center;
    c.halfExtents = halfExtents;
    c.rotation = rotation.normalized();
    c.friction = friction;
    return c;
}

ColliderQuery queryCollider(const Collider& c, const Vec3& p) noexcept {
    ColliderQuery q;
    switch (c.type) {
    case ColliderType::Plane:
        q.normal = c.normal;
        q.distance = dot(c.normal, p) - c.offset;
        return q;
    case ColliderType::Sphere: {
        const Vec3 d = p - c.center;
        const float l = length(d);
        q.normal = l > 1e-12f ? d / l : Vec3{0.0f, 1.0f, 0.0f};
        q.distance = l - c.radius;
        return q;
    }
    case ColliderType::Box: {
        const Mat3 r = c.rotation.toMat3();
        const Vec3 local = transpose(r) * (p - c.center);
        const Vec3 h = c.halfExtents;
        const Vec3 d{std::fabs(local.x) - h.x, std::fabs(local.y) - h.y, std::fabs(local.z) - h.z};
        const float maxD = std::max({d.x, d.y, d.z});
        Vec3 nLocal{0.0f, 0.0f, 0.0f};
        if (maxD > 0.0f) {
            // Outside: distance to the box, normal from the closest point.
            const Vec3 o{std::max(d.x, 0.0f), std::max(d.y, 0.0f), std::max(d.z, 0.0f)};
            const float l = length(o);
            q.distance = l;
            nLocal = Vec3{std::copysign(o.x, local.x), std::copysign(o.y, local.y), std::copysign(o.z, local.z)};
            nLocal = l > 1e-12f ? nLocal / l : Vec3{0.0f, 1.0f, 0.0f};
        } else {
            // Inside: push out through the nearest face.
            q.distance = maxD;
            if (maxD == d.x) {
                nLocal = Vec3{std::copysign(1.0f, local.x), 0.0f, 0.0f};
            } else if (maxD == d.y) {
                nLocal = Vec3{0.0f, std::copysign(1.0f, local.y), 0.0f};
            } else {
                nLocal = Vec3{0.0f, 0.0f, std::copysign(1.0f, local.z)};
            }
        }
        q.normal = r * nLocal;
        return q;
    }
    }
    return q;
}

} // namespace cynsb
