// Copyright (c) 2026 CyNSB Contributors
// SPDX-License-Identifier: MIT
//
// .cynsb: round trip (bit-exact re-serialization, identical network outputs), CRC32 corruption
// detection (header, section payload), truncation, version and flag checks.

#include <ostream>
#include "test_helpers.hpp"

#include "cynsb/core/format.hpp"

#include <doctest/doctest.h>


#include <cstring>
#include <filesystem>

using namespace cynsb;

TEST_CASE(".cynsb round trip is bit exact and keeps the networks") {
    auto m = test::makeSyntheticModel(6, true);
    auto bytes = serializeModel(*m);
    REQUIRE(bytes.ok());
    auto back = deserializeModel(bytes.value());
    REQUIRE(back.ok());
    const NsbModel& b = back.value();
    CHECK(b.latentDim == m->latentDim);
    CHECK(b.vertexCount() == m->vertexCount());
    CHECK(b.basis == m->basis);
    CHECK(b.omega2 == m->omega2);
    CHECK(b.mesh.surface == m->mesh.surface);
    CHECK(b.hasDecoder);
    CHECK(b.hasEnergy);
    auto again = serializeModel(b);
    REQUIRE(again.ok());
    CHECK(again.value() == bytes.value());
    // Same network outputs.
    std::vector<float> in(m->latentDim + 3u, 0.25f), o1(3), o2(3);
    m->decoder.infer(in, o1, 1u);
    b.decoder.infer(in, o2, 1u);
    CHECK(o1 == o2);
}

TEST_CASE(".cynsb rejects corrupted, truncated and mismatching files") {
    auto m = test::makeSyntheticModel(5, true);
    auto bytesR = serializeModel(*m);
    REQUIRE(bytesR.ok());
    const std::vector<uint8_t> bytes = bytesR.value();

    SUBCASE("payload bit flip -> checksum mismatch") {
        for (size_t off : {size_t(200), bytes.size() / 2, bytes.size() - 70}) {
            auto bad = bytes;
            bad[off] ^= 0x10u;
            auto r = deserializeModel(bad);
            CHECK_FALSE(r.ok());
            CHECK(r.status().code == StatusCode::ChecksumMismatch);
        }
    }
    SUBCASE("header bit flip -> checksum mismatch") {
        auto bad = bytes;
        bad[12] ^= 0x01u;
        auto r = deserializeModel(bad);
        CHECK_FALSE(r.ok());
        CHECK(r.status().code == StatusCode::ChecksumMismatch);
    }
    SUBCASE("bad magic") {
        auto bad = bytes;
        bad[0] = 'X';
        CHECK(deserializeModel(bad).status().code == StatusCode::InvalidFormat);
    }
    SUBCASE("truncated") {
        for (size_t len : {size_t(0), size_t(63), size_t(64), bytes.size() - 1}) {
            auto r = deserializeModel(std::span<const uint8_t>(bytes.data(), len));
            CHECK_FALSE(r.ok());
        }
    }
    SUBCASE("other version (with valid CRCs) -> unsupported") {
        auto bad = bytes;
        CynsbFileHeader h;
        std::memcpy(&h, bad.data(), sizeof(h));
        h.formatVersion = 2u;
        std::memcpy(bad.data(), &h, sizeof(h));
        h.headerCrc32 = cynnl::crc32(std::span<const uint8_t>(bad.data(), 36));
        std::memcpy(bad.data(), &h, sizeof(h));
        CHECK(deserializeModel(bad).status().code == StatusCode::Unsupported);
    }
}

TEST_CASE(".cynsb save / load through the filesystem") {
    auto m = test::makeSyntheticModel(4, false);
    const auto path = std::filesystem::temp_directory_path() / "cynsb_test_roundtrip.cynsb";
    REQUIRE(saveModel(*m, path).ok());
    auto r = loadModel(path);
    REQUIRE(r.ok());
    CHECK_FALSE(r.value().hasDecoder);
    CHECK(r.value().basis == m->basis);
    std::filesystem::remove(path);
    CHECK_FALSE(loadModel(path).ok());
}
