// Copyright (c) 2026 CyNSB Contributors
// SPDX-License-Identifier: MIT

#include "cynsb/core/math.hpp"

namespace cynsb {

Quat quatFromMat3(const Mat3& m) noexcept {
    const float tr = m(0, 0) + m(1, 1) + m(2, 2);
    Quat q;
    if (tr > 0.0f) {
        const float s = std::sqrt(tr + 1.0f) * 2.0f;
        q.w = 0.25f * s;
        q.x = (m(2, 1) - m(1, 2)) / s;
        q.y = (m(0, 2) - m(2, 0)) / s;
        q.z = (m(1, 0) - m(0, 1)) / s;
    } else if (m(0, 0) > m(1, 1) && m(0, 0) > m(2, 2)) {
        const float s = std::sqrt(1.0f + m(0, 0) - m(1, 1) - m(2, 2)) * 2.0f;
        q.w = (m(2, 1) - m(1, 2)) / s;
        q.x = 0.25f * s;
        q.y = (m(0, 1) + m(1, 0)) / s;
        q.z = (m(0, 2) + m(2, 0)) / s;
    } else if (m(1, 1) > m(2, 2)) {
        const float s = std::sqrt(1.0f + m(1, 1) - m(0, 0) - m(2, 2)) * 2.0f;
        q.w = (m(0, 2) - m(2, 0)) / s;
        q.x = (m(0, 1) + m(1, 0)) / s;
        q.y = 0.25f * s;
        q.z = (m(1, 2) + m(2, 1)) / s;
    } else {
        const float s = std::sqrt(1.0f + m(2, 2) - m(0, 0) - m(1, 1)) * 2.0f;
        q.w = (m(1, 0) - m(0, 1)) / s;
        q.x = (m(0, 2) + m(2, 0)) / s;
        q.y = (m(1, 2) + m(2, 1)) / s;
        q.z = 0.25f * s;
    }
    return q.normalized();
}

void extractRotation(const Mat3& a, Quat& q, uint32_t maxIterations) noexcept {
    for (uint32_t it = 0; it < maxIterations; ++it) {
        const Mat3 r = q.toMat3();
        const Vec3 num = cross(r.c[0], a.c[0]) + cross(r.c[1], a.c[1]) + cross(r.c[2], a.c[2]);
        const float den = std::fabs(dot(r.c[0], a.c[0]) + dot(r.c[1], a.c[1]) + dot(r.c[2], a.c[2])) + 1.0e-9f;
        const Vec3 omega = num * (1.0f / den);
        const float w = length(omega);
        if (w < 1.0e-9f) {
            break;
        }
        q = (Quat::fromAxisAngle(omega / w, w) * q).normalized();
    }
}

} // namespace cynsb
