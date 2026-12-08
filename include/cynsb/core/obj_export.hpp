// Copyright (c) 2026 CyNSB Contributors
// SPDX-License-Identifier: MIT
//
// Minimal Wavefront .obj writer (positions, optional normals, triangles) for comparisons.

#pragma once

#include "cynsb/core/fem_solver.hpp"
#include "cynsb/core/math.hpp"

#include <array>
#include <filesystem>
#include <span>
#include <string_view>

namespace cynsb {

[[nodiscard]] Status writeObj(const std::filesystem::path& path, std::span<const Vec3> positions,
                              std::span<const std::array<uint32_t, 3>> triangles,
                              std::span<const Vec3> normals = {}, std::string_view comment = {});

} // namespace cynsb
