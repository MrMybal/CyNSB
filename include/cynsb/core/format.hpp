// Copyright (c) 2026 CyNSB Contributors
// SPDX-License-Identifier: MIT
//
// .cynsb binary format (version 1) - see docs/DESIGN.md for the full specification.
//
//   [0, 64)        header: magic "CYNSB\0\r\n", formatVersion, flags, sectionCount, headerSize,
//                  totalFileSize, payloadCrc32 (bytes [64, end)), headerCrc32 (bytes [0, 36))
//   [64, ...)      section table: sectionCount x 32 bytes (FourCC tag, flags, offset, size, crc32)
//   64-aligned     section payloads, each protected by its own CRC32:
//                    META  scalars (shape, mode, dims, material, damping, scales, stats)
//                    MESH  rest positions, tets, surface, anchors, masses, contact proxies
//                    BASE  basis (N x 3 x d), omega2, qScale, gravity moments
//                    DECN  residual decoder (.cynnl image)       [flag 1]
//                    ENRG  non-linear energy network (.cynnl)    [flag 2]
// Little-endian, CRC32 = IEEE 802.3 (cynnl::crc32). Readers require strict version equality and
// reject unknown/duplicate tags, misaligned or overlapping sections and any CRC mismatch.
// cynsb::core never touches Vulkan: the format is pure data.

#pragma once

#include "cynsb/core/model.hpp"

#include <cstdint>
#include <filesystem>
#include <span>
#include <vector>

namespace cynsb {

inline constexpr uint32_t kCynsbFormatVersion = 1u;
inline constexpr uint64_t kCynsbSectionAlignment = 64ull;
inline constexpr uint64_t kCynsbMaxFileSize = 1ull << 31;

inline constexpr uint32_t kCynsbFlagDecoder = 1u;
inline constexpr uint32_t kCynsbFlagEnergy = 2u;

struct CynsbFileHeader {
    char magic[8];          // "CYNSB\0\r\n"
    uint32_t formatVersion; // kCynsbFormatVersion
    uint32_t flags;         // kCynsbFlag*
    uint32_t sectionCount;
    uint32_t headerSize;    // 64
    uint64_t totalFileSize;
    uint32_t payloadCrc32;  // CRC32 over [headerSize, totalFileSize)
    uint32_t headerCrc32;   // CRC32 over [0, 36)
    uint8_t reserved[24];
};
static_assert(sizeof(CynsbFileHeader) == 64, "CynsbFileHeader must be 64 bytes");

struct CynsbSectionEntry {
    char tag[4];
    uint32_t flags;
    uint64_t offset;   // 64-byte aligned, from the start of the file
    uint64_t byteSize;
    uint32_t crc32;
    uint32_t reserved;
};
static_assert(sizeof(CynsbSectionEntry) == 32, "CynsbSectionEntry must be 32 bytes");

[[nodiscard]] Result<std::vector<uint8_t>> serializeModel(const NsbModel& model);
[[nodiscard]] Result<NsbModel> deserializeModel(std::span<const uint8_t> bytes);

// Atomic save ("<path>.tmp" then rename).
[[nodiscard]] Status saveModel(const NsbModel& model, const std::filesystem::path& path);
[[nodiscard]] Result<NsbModel> loadModel(const std::filesystem::path& path);

} // namespace cynsb
