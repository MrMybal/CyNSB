// Copyright (c) 2026 CyNSB Contributors
// SPDX-License-Identifier: MIT

#include "cynsb/core/obj_export.hpp"

#include <cstdio>
#include <string>

namespace cynsb {

Status writeObj(const std::filesystem::path& path, std::span<const Vec3> positions,
                std::span<const std::array<uint32_t, 3>> triangles, std::span<const Vec3> normals,
                std::string_view comment) {
    std::error_code ec;
    if (path.has_parent_path()) {
        std::filesystem::create_directories(path.parent_path(), ec);
    }
    std::FILE* f = std::fopen(path.string().c_str(), "wb");
    if (f == nullptr) {
        return Status::error(StatusCode::IoError, "cannot open " + path.string());
    }
    std::fprintf(f, "# CyNSB export\n");
    if (!comment.empty()) {
        std::fprintf(f, "# %.*s\n", static_cast<int>(comment.size()), comment.data());
    }
    for (const Vec3& p : positions) {
        std::fprintf(f, "v %.6f %.6f %.6f\n", p.x, p.y, p.z);
    }
    const bool hasNormals = normals.size() == positions.size();
    if (hasNormals) {
        for (const Vec3& n : normals) {
            std::fprintf(f, "vn %.5f %.5f %.5f\n", n.x, n.y, n.z);
        }
    }
    for (const auto& t : triangles) {
        if (hasNormals) {
            std::fprintf(f, "f %u//%u %u//%u %u//%u\n", t[0] + 1u, t[0] + 1u, t[1] + 1u, t[1] + 1u, t[2] + 1u, t[2] + 1u);
        } else {
            std::fprintf(f, "f %u %u %u\n", t[0] + 1u, t[1] + 1u, t[2] + 1u);
        }
    }
    const bool ok = std::fclose(f) == 0;
    return ok ? Status::success() : Status::error(StatusCode::IoError, "write failed: " + path.string());
}

} // namespace cynsb
