// Copyright (c) 2026 CyNSB Contributors
// SPDX-License-Identifier: MIT

#include "cynsb/core/format.hpp"

#include <cynnl/core/serializer.hpp>

#include <algorithm>
#include <bit>
#include <cstring>
#include <cstddef>
#include <fstream>
#include <optional>
#include <string>

static_assert(std::endian::native == std::endian::little, "CyNSB requires a little-endian host");

namespace cynsb {

namespace {

constexpr char kMagic[8] = {'C', 'Y', 'N', 'S', 'B', '\0', '\r', '\n'};

class Writer {
public:
    void u32(uint32_t v) { raw(&v, 4); }
    void f32(float v) { raw(&v, 4); }
    void vec3(const Vec3& v) { f32(v.x); f32(v.y); f32(v.z); }
    void raw(const void* p, size_t n) {
        const auto* b = static_cast<const uint8_t*>(p);
        data.insert(data.end(), b, b + n);
    }
    template <typename T>
    void array(const std::vector<T>& v) { raw(v.data(), v.size() * sizeof(T)); }
    void pad4() { while (data.size() % 4u) data.push_back(0u); }
    std::vector<uint8_t> data;
};

class Reader {
public:
    explicit Reader(std::span<const uint8_t> b) : bytes_(b) {}
    bool u32(uint32_t& v) { return raw(&v, 4); }
    bool f32(float& v) { return raw(&v, 4); }
    bool vec3(Vec3& v) { return f32(v.x) && f32(v.y) && f32(v.z); }
    bool raw(void* p, size_t n) {
        if (n > bytes_.size() - pos_) {
            return false;
        }
        std::memcpy(p, bytes_.data() + pos_, n);
        pos_ += n;
        return true;
    }
    template <typename T>
    bool array(std::vector<T>& v, size_t count) {
        if (count > (bytes_.size() - pos_) / sizeof(T)) {
            return false;
        }
        v.resize(count);
        return raw(v.data(), count * sizeof(T));
    }
    bool pad4() {
        while (pos_ % 4u) {
            if (pos_ >= bytes_.size()) return false;
            ++pos_;
        }
        return true;
    }
    [[nodiscard]] bool atEnd() const noexcept { return pos_ == bytes_.size(); }

private:
    std::span<const uint8_t> bytes_;
    size_t pos_ = 0;
};

struct Section {
    char tag[4];
    std::vector<uint8_t> data;
};

std::vector<uint8_t> writeMeta(const NsbModel& m) {
    Writer w;
    w.u32(static_cast<uint32_t>(m.shape));
    w.u32(static_cast<uint32_t>(m.mode));
    w.u32(m.latentDim);
    w.u32(m.mesh.vertexCount());
    w.u32(m.mesh.tetCount());
    w.u32(static_cast<uint32_t>(m.mesh.surface.size()));
    w.u32(static_cast<uint32_t>(m.contactProxies.size()));
    w.u32(0u);
    w.f32(m.material.youngModulus);
    w.f32(m.material.poissonRatio);
    w.f32(m.material.density);
    w.f32(m.damping.alpha);
    w.f32(m.damping.beta);
    w.f32(m.contactRestitution);
    w.vec3(m.positionCenter);
    w.f32(m.positionScale);
    w.f32(m.residualScale);
    w.f32(m.energyScale);
    w.f32(m.energyAtRest);
    w.vec3(m.restCom);
    w.f32(m.totalMass);
    for (int c = 0; c < 3; ++c) {
        w.vec3(m.restInertia.c[c]);
    }
    const BakeStats& s = m.stats;
    w.f32(s.decoderRmsLinearMm);
    w.f32(s.decoderRmsFullMm);
    w.f32(s.decoderMaxFullMm);
    w.f32(s.energyForceRelError);
    w.f32(s.linearForceRelError);
    w.f32(s.explainedVariance);
    w.u32(s.snapshotCount);
    w.u32(s.trajectoryCount);
    w.u32(s.decoderSteps);
    w.u32(s.energySteps);
    w.u32(s.backendGpu);
    return std::move(w.data);
}

struct MetaCounts {
    uint32_t vertices = 0, tets = 0, surface = 0, proxies = 0;
};

bool readMeta(std::span<const uint8_t> b, NsbModel& m, MetaCounts& c) {
    Reader r(b);
    uint32_t shape = 0, mode = 0, reserved = 0;
    bool ok = r.u32(shape) && r.u32(mode) && r.u32(m.latentDim) && r.u32(c.vertices) && r.u32(c.tets) &&
              r.u32(c.surface) && r.u32(c.proxies) && r.u32(reserved);
    ok = ok && r.f32(m.material.youngModulus) && r.f32(m.material.poissonRatio) && r.f32(m.material.density) &&
         r.f32(m.damping.alpha) && r.f32(m.damping.beta) && r.f32(m.contactRestitution) && r.vec3(m.positionCenter) && r.f32(m.positionScale) &&
         r.f32(m.residualScale) && r.f32(m.energyScale) && r.f32(m.energyAtRest) && r.vec3(m.restCom) &&
         r.f32(m.totalMass);
    for (int col = 0; col < 3 && ok; ++col) {
        ok = r.vec3(m.restInertia.c[col]);
    }
    BakeStats& s = m.stats;
    ok = ok && r.f32(s.decoderRmsLinearMm) && r.f32(s.decoderRmsFullMm) && r.f32(s.decoderMaxFullMm) &&
         r.f32(s.energyForceRelError) && r.f32(s.linearForceRelError) && r.f32(s.explainedVariance) && r.u32(s.snapshotCount) &&
         r.u32(s.trajectoryCount) && r.u32(s.decoderSteps) && r.u32(s.energySteps) && r.u32(s.backendGpu);
    if (!ok || !r.atEnd() || shape > static_cast<uint32_t>(ShapeKind::Custom) ||
        mode > static_cast<uint32_t>(BodyMode::Anchored) || reserved != 0u) {
        return false;
    }
    m.shape = static_cast<ShapeKind>(shape);
    m.mode = static_cast<BodyMode>(mode);
    return true;
}

std::vector<uint8_t> writeMesh(const NsbModel& m) {
    Writer w;
    w.array(m.mesh.restPositions);
    w.array(m.mesh.tets);
    w.array(m.mesh.surface);
    w.array(m.mesh.anchored);
    w.pad4();
    w.array(m.masses);
    w.array(m.contactProxies);
    return std::move(w.data);
}

bool readMesh(std::span<const uint8_t> b, NsbModel& m, const MetaCounts& c) {
    Reader r(b);
    const bool ok = r.array(m.mesh.restPositions, c.vertices) && r.array(m.mesh.tets, c.tets) &&
                    r.array(m.mesh.surface, c.surface) && r.array(m.mesh.anchored, c.vertices) && r.pad4() &&
                    r.array(m.masses, c.vertices) && r.array(m.contactProxies, c.proxies);
    return ok && r.atEnd();
}

std::vector<uint8_t> writeBase(const NsbModel& m) {
    Writer w;
    w.array(m.basis);
    w.array(m.omega2);
    w.array(m.qScale);
    w.array(m.gravityMoments);
    return std::move(w.data);
}

bool readBase(std::span<const uint8_t> b, NsbModel& m, const MetaCounts& c) {
    Reader r(b);
    const size_t d = m.latentDim;
    const bool ok = r.array(m.basis, static_cast<size_t>(c.vertices) * 3u * d) && r.array(m.omega2, d) &&
                    r.array(m.qScale, d) && r.array(m.gravityMoments, d * 3u);
    return ok && r.atEnd();
}

void putU32(std::vector<uint8_t>& b, size_t off, uint32_t v) { std::memcpy(b.data() + off, &v, 4); }

} // namespace

Result<std::vector<uint8_t>> serializeModel(const NsbModel& model) {
    if (Status st = model.validate(); !st.ok()) {
        return st;
    }
    std::vector<Section> sections;
    sections.push_back({{'M', 'E', 'T', 'A'}, writeMeta(model)});
    sections.push_back({{'M', 'E', 'S', 'H'}, writeMesh(model)});
    sections.push_back({{'B', 'A', 'S', 'E'}, writeBase(model)});
    uint32_t flags = 0u;
    if (model.hasDecoder) {
        auto bytes = cynnl::serializeNetwork(model.decoder, cynnl::SaveFlags::Default);
        if (!bytes.ok()) {
            return bytes.status();
        }
        sections.push_back({{'D', 'E', 'C', 'N'}, std::move(bytes).value()});
        flags |= kCynsbFlagDecoder;
    }
    if (model.hasEnergy) {
        auto bytes = cynnl::serializeNetwork(model.energy, cynnl::SaveFlags::Default);
        if (!bytes.ok()) {
            return bytes.status();
        }
        sections.push_back({{'E', 'N', 'R', 'G'}, std::move(bytes).value()});
        flags |= kCynsbFlagEnergy;
    }

    const uint64_t tableOffset = sizeof(CynsbFileHeader);
    uint64_t cursor = cynnl::alignUp64(tableOffset + sections.size() * sizeof(CynsbSectionEntry), kCynsbSectionAlignment);
    std::vector<CynsbSectionEntry> table(sections.size());
    for (size_t i = 0; i < sections.size(); ++i) {
        CynsbSectionEntry& e = table[i];
        std::memset(&e, 0, sizeof(e));
        std::memcpy(e.tag, sections[i].tag, 4);
        e.offset = cursor;
        e.byteSize = sections[i].data.size();
        e.crc32 = cynnl::crc32(sections[i].data);
        cursor = cynnl::alignUp64(cursor + e.byteSize, kCynsbSectionAlignment);
    }
    std::vector<uint8_t> out(cursor, 0u);
    std::memcpy(out.data() + tableOffset, table.data(), table.size() * sizeof(CynsbSectionEntry));
    for (size_t i = 0; i < sections.size(); ++i) {
        if (!sections[i].data.empty()) {
            std::memcpy(out.data() + table[i].offset, sections[i].data.data(), sections[i].data.size());
        }
    }
    CynsbFileHeader h;
    std::memset(&h, 0, sizeof(h));
    std::memcpy(h.magic, kMagic, 8);
    h.formatVersion = kCynsbFormatVersion;
    h.flags = flags;
    h.sectionCount = static_cast<uint32_t>(sections.size());
    h.headerSize = sizeof(CynsbFileHeader);
    h.totalFileSize = out.size();
    h.payloadCrc32 = cynnl::crc32(std::span<const uint8_t>(out).subspan(sizeof(CynsbFileHeader)));
    std::memcpy(out.data(), &h, sizeof(h));
    h.headerCrc32 = cynnl::crc32(std::span<const uint8_t>(out.data(), 36));
    putU32(out, offsetof(CynsbFileHeader, headerCrc32), h.headerCrc32);
    return out;
}

Result<NsbModel> deserializeModel(std::span<const uint8_t> bytes) {
    auto fail = [](StatusCode c, const char* msg) { return Status::error(c, std::string(".cynsb: ") + msg); };
    if (bytes.size() < sizeof(CynsbFileHeader)) {
        return fail(StatusCode::InvalidFormat, "file too small");
    }
    CynsbFileHeader h;
    std::memcpy(&h, bytes.data(), sizeof(h));
    if (std::memcmp(h.magic, kMagic, 8) != 0) {
        return fail(StatusCode::InvalidFormat, "bad magic");
    }
    if (cynnl::crc32(bytes.subspan(0, 36)) != h.headerCrc32) {
        return fail(StatusCode::ChecksumMismatch, "header CRC32 mismatch");
    }
    if (h.formatVersion != kCynsbFormatVersion) {
        return fail(StatusCode::Unsupported, "unsupported format version");
    }
    if (h.headerSize != sizeof(CynsbFileHeader) || h.totalFileSize != bytes.size() ||
        h.totalFileSize > kCynsbMaxFileSize ||
        std::any_of(std::begin(h.reserved), std::end(h.reserved), [](uint8_t b) { return b != 0u; }) ||
        (h.flags & ~(kCynsbFlagDecoder | kCynsbFlagEnergy)) != 0u || h.sectionCount == 0u || h.sectionCount > 16u) {
        return fail(StatusCode::InvalidFormat, "invalid header fields");
    }
    if (cynnl::crc32(bytes.subspan(sizeof(CynsbFileHeader))) != h.payloadCrc32) {
        return fail(StatusCode::ChecksumMismatch, "payload CRC32 mismatch");
    }
    const uint64_t tableEnd = sizeof(CynsbFileHeader) + static_cast<uint64_t>(h.sectionCount) * sizeof(CynsbSectionEntry);
    if (tableEnd > bytes.size()) {
        return fail(StatusCode::InvalidFormat, "section table out of bounds");
    }
    std::vector<CynsbSectionEntry> table(h.sectionCount);
    std::memcpy(table.data(), bytes.data() + sizeof(CynsbFileHeader), table.size() * sizeof(CynsbSectionEntry));

    std::optional<std::span<const uint8_t>> meta, mesh, base, decn, enrg;
    std::vector<std::pair<uint64_t, uint64_t>> ranges;
    for (const auto& e : table) {
        if (e.reserved != 0u || e.flags != 0u || e.offset % kCynsbSectionAlignment != 0u || e.offset < tableEnd ||
            e.offset > bytes.size() || e.byteSize > bytes.size() - e.offset) {
            return fail(StatusCode::InvalidFormat, "invalid section entry");
        }
        std::span<const uint8_t> payload = bytes.subspan(e.offset, e.byteSize);
        if (cynnl::crc32(payload) != e.crc32) {
            return fail(StatusCode::ChecksumMismatch, "section CRC32 mismatch");
        }
        ranges.emplace_back(e.offset, e.offset + e.byteSize);
        std::optional<std::span<const uint8_t>>* slot = nullptr;
        if (std::memcmp(e.tag, "META", 4) == 0) slot = &meta;
        else if (std::memcmp(e.tag, "MESH", 4) == 0) slot = &mesh;
        else if (std::memcmp(e.tag, "BASE", 4) == 0) slot = &base;
        else if (std::memcmp(e.tag, "DECN", 4) == 0) slot = &decn;
        else if (std::memcmp(e.tag, "ENRG", 4) == 0) slot = &enrg;
        if (slot == nullptr) {
            return fail(StatusCode::InvalidFormat, "unknown section tag");
        }
        if (slot->has_value()) {
            return fail(StatusCode::InvalidFormat, "duplicate section");
        }
        *slot = payload;
    }
    std::sort(ranges.begin(), ranges.end());
    for (size_t i = 1; i < ranges.size(); ++i) {
        if (ranges[i].first < ranges[i - 1].second) {
            return fail(StatusCode::InvalidFormat, "overlapping sections");
        }
    }
    if (!meta || !mesh || !base) {
        return fail(StatusCode::InvalidFormat, "missing META / MESH / BASE section");
    }
    if (((h.flags & kCynsbFlagDecoder) != 0u) != decn.has_value() ||
        ((h.flags & kCynsbFlagEnergy) != 0u) != enrg.has_value()) {
        return fail(StatusCode::InvalidFormat, "header flags disagree with the sections");
    }

    NsbModel m;
    MetaCounts counts;
    if (!readMeta(*meta, m, counts)) {
        return fail(StatusCode::InvalidFormat, "invalid META section");
    }
    if (m.latentDim < kMinLatentDim || m.latentDim > kMaxLatentDim || counts.vertices == 0u || counts.tets == 0u) {
        return fail(StatusCode::InvalidFormat, "invalid dimensions");
    }
    if (!readMesh(*mesh, m, counts)) {
        return fail(StatusCode::InvalidFormat, "invalid MESH section");
    }
    if (!readBase(*base, m, counts)) {
        return fail(StatusCode::InvalidFormat, "invalid BASE section");
    }
    if (decn) {
        auto net = cynnl::deserializeNetwork(*decn);
        if (!net.ok()) {
            return net.status();
        }
        m.decoder = std::move(net).value();
        m.hasDecoder = true;
    }
    if (enrg) {
        auto net = cynnl::deserializeNetwork(*enrg);
        if (!net.ok()) {
            return net.status();
        }
        m.energy = std::move(net).value();
        m.hasEnergy = true;
    }
    if (Status st = m.validate(); !st.ok()) {
        return st;
    }
    m.refreshEnergyGradientAtRest(); // derived data (not stored)
    return m;
}

Status saveModel(const NsbModel& model, const std::filesystem::path& path) {
    auto bytes = serializeModel(model);
    if (!bytes.ok()) {
        return bytes.status();
    }
    std::filesystem::path tmp = path;
    tmp += ".tmp";
    {
        std::ofstream f(tmp, std::ios::binary | std::ios::trunc);
        if (!f) {
            return Status::error(StatusCode::IoError, "cannot open " + tmp.string());
        }
        const auto& b = bytes.value();
        f.write(reinterpret_cast<const char*>(b.data()), static_cast<std::streamsize>(b.size()));
        f.close();
        if (!f) {
            return Status::error(StatusCode::IoError, "write failed: " + tmp.string());
        }
    }
    std::error_code ec;
    std::filesystem::rename(tmp, path, ec);
    if (ec) {
        std::filesystem::remove(path, ec);
        std::filesystem::rename(tmp, path, ec);
        if (ec) {
            return Status::error(StatusCode::IoError, "rename failed: " + path.string());
        }
    }
    return Status::success();
}

Result<NsbModel> loadModel(const std::filesystem::path& path) {
    std::error_code ec;
    const auto size = std::filesystem::file_size(path, ec);
    if (ec) {
        return Status::error(StatusCode::IoError, "cannot stat " + path.string());
    }
    if (size > kCynsbMaxFileSize) {
        return Status::error(StatusCode::InvalidFormat, "file too large: " + path.string());
    }
    std::ifstream f(path, std::ios::binary);
    if (!f) {
        return Status::error(StatusCode::IoError, "cannot open " + path.string());
    }
    std::vector<uint8_t> bytes(static_cast<size_t>(size));
    f.read(reinterpret_cast<char*>(bytes.data()), static_cast<std::streamsize>(bytes.size()));
    if (!f) {
        return Status::error(StatusCode::IoError, "read failed: " + path.string());
    }
    return deserializeModel(bytes);
}

} // namespace cynsb
