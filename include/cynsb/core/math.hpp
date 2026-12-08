// Copyright (c) 2026 CyNSB Contributors
// SPDX-License-Identifier: MIT
//
// Small fixed-size linear algebra (header-only, no dependency): Vec3T, Mat3T (column-major
// storage, columns c[0..2]) and Quat. Templated on the scalar so the reference FEM can run in
// float (simulation) or double (finite-difference verification).

#pragma once

#include <algorithm>
#include <cmath>
#include <cstdint>

namespace cynsb {

template <typename T>
struct Vec3T {
    T x{}, y{}, z{};

    constexpr Vec3T() noexcept = default;
    constexpr Vec3T(T x_, T y_, T z_) noexcept : x(x_), y(y_), z(z_) {}
    template <typename U>
    constexpr explicit Vec3T(const Vec3T<U>& o) noexcept
        : x(static_cast<T>(o.x)), y(static_cast<T>(o.y)), z(static_cast<T>(o.z)) {}

    constexpr T& operator[](int i) noexcept { return i == 0 ? x : (i == 1 ? y : z); }
    constexpr T operator[](int i) const noexcept { return i == 0 ? x : (i == 1 ? y : z); }

    constexpr Vec3T operator+(const Vec3T& o) const noexcept { return {x + o.x, y + o.y, z + o.z}; }
    constexpr Vec3T operator-(const Vec3T& o) const noexcept { return {x - o.x, y - o.y, z - o.z}; }
    constexpr Vec3T operator-() const noexcept { return {-x, -y, -z}; }
    constexpr Vec3T operator*(T s) const noexcept { return {x * s, y * s, z * s}; }
    constexpr Vec3T operator/(T s) const noexcept { return {x / s, y / s, z / s}; }
    constexpr Vec3T& operator+=(const Vec3T& o) noexcept { x += o.x; y += o.y; z += o.z; return *this; }
    constexpr Vec3T& operator-=(const Vec3T& o) noexcept { x -= o.x; y -= o.y; z -= o.z; return *this; }
    constexpr Vec3T& operator*=(T s) noexcept { x *= s; y *= s; z *= s; return *this; }
};

template <typename T>
constexpr Vec3T<T> operator*(T s, const Vec3T<T>& v) noexcept { return v * s; }

template <typename T>
constexpr T dot(const Vec3T<T>& a, const Vec3T<T>& b) noexcept { return a.x * b.x + a.y * b.y + a.z * b.z; }

template <typename T>
constexpr Vec3T<T> cross(const Vec3T<T>& a, const Vec3T<T>& b) noexcept {
    return {a.y * b.z - a.z * b.y, a.z * b.x - a.x * b.z, a.x * b.y - a.y * b.x};
}

template <typename T>
inline T length(const Vec3T<T>& a) noexcept { return std::sqrt(dot(a, a)); }

template <typename T>
inline Vec3T<T> normalizeOr(const Vec3T<T>& a, const Vec3T<T>& fallback) noexcept {
    const T l = length(a);
    return l > T(1e-20) ? a / l : fallback;
}

template <typename T>
constexpr Vec3T<T> vmin(const Vec3T<T>& a, const Vec3T<T>& b) noexcept {
    return {std::min(a.x, b.x), std::min(a.y, b.y), std::min(a.z, b.z)};
}
template <typename T>
constexpr Vec3T<T> vmax(const Vec3T<T>& a, const Vec3T<T>& b) noexcept {
    return {std::max(a.x, b.x), std::max(a.y, b.y), std::max(a.z, b.z)};
}

// 3x3 matrix, column-major: c[j] is column j. m(i, j) = row i, column j.
template <typename T>
struct Mat3T {
    Vec3T<T> c[3]{};

    constexpr Mat3T() noexcept = default;
    constexpr Mat3T(const Vec3T<T>& c0, const Vec3T<T>& c1, const Vec3T<T>& c2) noexcept : c{c0, c1, c2} {}
    template <typename U>
    constexpr explicit Mat3T(const Mat3T<U>& o) noexcept : c{Vec3T<T>(o.c[0]), Vec3T<T>(o.c[1]), Vec3T<T>(o.c[2])} {}

    static constexpr Mat3T identity() noexcept { return {{T(1), T(0), T(0)}, {T(0), T(1), T(0)}, {T(0), T(0), T(1)}}; }
    static constexpr Mat3T zero() noexcept { return {}; }
    static constexpr Mat3T diag(T a, T b, T d) noexcept { return {{a, T(0), T(0)}, {T(0), b, T(0)}, {T(0), T(0), d}}; }

    constexpr T operator()(int i, int j) const noexcept { return c[j][i]; }
    constexpr T& operator()(int i, int j) noexcept { return c[j][i]; }

    constexpr Vec3T<T> row(int i) const noexcept { return {c[0][i], c[1][i], c[2][i]}; }

    constexpr Mat3T operator+(const Mat3T& o) const noexcept { return {c[0] + o.c[0], c[1] + o.c[1], c[2] + o.c[2]}; }
    constexpr Mat3T operator-(const Mat3T& o) const noexcept { return {c[0] - o.c[0], c[1] - o.c[1], c[2] - o.c[2]}; }
    constexpr Mat3T operator*(T s) const noexcept { return {c[0] * s, c[1] * s, c[2] * s}; }
    constexpr Vec3T<T> operator*(const Vec3T<T>& v) const noexcept { return c[0] * v.x + c[1] * v.y + c[2] * v.z; }
    constexpr Mat3T operator*(const Mat3T& o) const noexcept { return {(*this) * o.c[0], (*this) * o.c[1], (*this) * o.c[2]}; }
    constexpr Mat3T& operator+=(const Mat3T& o) noexcept { c[0] += o.c[0]; c[1] += o.c[1]; c[2] += o.c[2]; return *this; }
};

template <typename T>
constexpr Mat3T<T> transpose(const Mat3T<T>& m) noexcept { return {m.row(0), m.row(1), m.row(2)}; }

template <typename T>
constexpr T determinant(const Mat3T<T>& m) noexcept { return dot(m.c[0], cross(m.c[1], m.c[2])); }

// Cofactor matrix: d det(F) / dF = [f1 x f2, f2 x f0, f0 x f1] (columns).
template <typename T>
constexpr Mat3T<T> cofactor(const Mat3T<T>& m) noexcept {
    return {cross(m.c[1], m.c[2]), cross(m.c[2], m.c[0]), cross(m.c[0], m.c[1])};
}

template <typename T>
constexpr T frobeniusSq(const Mat3T<T>& m) noexcept { return dot(m.c[0], m.c[0]) + dot(m.c[1], m.c[1]) + dot(m.c[2], m.c[2]); }

template <typename T>
constexpr T trace(const Mat3T<T>& m) noexcept { return m.c[0].x + m.c[1].y + m.c[2].z; }

// Double contraction A : B = sum_ij A_ij B_ij.
template <typename T>
constexpr T ddot(const Mat3T<T>& a, const Mat3T<T>& b) noexcept {
    return dot(a.c[0], b.c[0]) + dot(a.c[1], b.c[1]) + dot(a.c[2], b.c[2]);
}

// Inverse; returns false (and zero) when |det| <= eps.
template <typename T>
inline bool inverse(const Mat3T<T>& m, Mat3T<T>& out, T eps = T(0)) noexcept {
    const T det = determinant(m);
    if (!(std::fabs(det) > eps)) {
        out = Mat3T<T>::zero();
        return false;
    }
    const Mat3T<T> cof = cofactor(m); // adj(m) = cof(m)^T
    out = transpose(cof) * (T(1) / det);
    return true;
}

template <typename T>
constexpr Mat3T<T> outer(const Vec3T<T>& a, const Vec3T<T>& b) noexcept {
    return {a * b.x, a * b.y, a * b.z};
}

template <typename T>
constexpr Mat3T<T> skew(const Vec3T<T>& w) noexcept {
    return {{T(0), w.z, -w.y}, {-w.z, T(0), w.x}, {w.y, -w.x, T(0)}};
}

using Vec3 = Vec3T<float>;
using Vec3d = Vec3T<double>;
using Mat3 = Mat3T<float>;
using Mat3d = Mat3T<double>;

// ---------------------------------------------------------------------------
// Unit quaternion (w, x, y, z): rotation R(q) v = q v q*.
// ---------------------------------------------------------------------------
struct Quat {
    float w = 1.0f, x = 0.0f, y = 0.0f, z = 0.0f;

    static constexpr Quat identity() noexcept { return {}; }

    static Quat fromAxisAngle(const Vec3& axis, float angle) noexcept {
        const Vec3 a = normalizeOr(axis, Vec3{0.0f, 1.0f, 0.0f});
        const float s = std::sin(0.5f * angle);
        return {std::cos(0.5f * angle), a.x * s, a.y * s, a.z * s};
    }

    constexpr Quat operator*(const Quat& o) const noexcept {
        return {w * o.w - x * o.x - y * o.y - z * o.z,
                w * o.x + x * o.w + y * o.z - z * o.y,
                w * o.y - x * o.z + y * o.w + z * o.x,
                w * o.z + x * o.y - y * o.x + z * o.w};
    }

    [[nodiscard]] Quat normalized() const noexcept {
        const float n = std::sqrt(w * w + x * x + y * y + z * z);
        if (!(n > 1e-20f)) {
            return identity();
        }
        const float inv = 1.0f / n;
        return {w * inv, x * inv, y * inv, z * inv};
    }

    [[nodiscard]] Mat3 toMat3() const noexcept {
        const float xx = x * x, yy = y * y, zz = z * z;
        const float xy = x * y, xz = x * z, yz = y * z;
        const float wx = w * x, wy = w * y, wz = w * z;
        return {{1.0f - 2.0f * (yy + zz), 2.0f * (xy + wz), 2.0f * (xz - wy)},
                {2.0f * (xy - wz), 1.0f - 2.0f * (xx + zz), 2.0f * (yz + wx)},
                {2.0f * (xz + wy), 2.0f * (yz - wx), 1.0f - 2.0f * (xx + yy)}};
    }

    [[nodiscard]] Vec3 rotate(const Vec3& v) const noexcept { return toMat3() * v; }

    // Integrates an angular velocity omega (world frame) over dt: q <- normalize(q + dt/2 [0,omega] q).
    [[nodiscard]] Quat integrated(const Vec3& omega, float dt) const noexcept {
        const Quat wq{0.0f, omega.x, omega.y, omega.z};
        const Quat dq = wq * (*this);
        const float h = 0.5f * dt;
        return Quat{w + h * dq.w, x + h * dq.x, y + h * dq.y, z + h * dq.z}.normalized();
    }
};

// Rotation matrix -> quaternion (Shepperd).
Quat quatFromMat3(const Mat3& m) noexcept;

// Rotational part of A (polar decomposition A = R S), by the iterative quaternion method of
// Mueller et al. 2016 ("A Robust Method to Extract the Rotational Part of Deformations"),
// warm-started from `q` (updated in place). Robust to degenerate / inverted A.
void extractRotation(const Mat3& a, Quat& q, uint32_t maxIterations = 32) noexcept;

} // namespace cynsb
