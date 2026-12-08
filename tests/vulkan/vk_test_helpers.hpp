// Copyright (c) 2026 CyNSB Contributors
// SPDX-License-Identifier: MIT
//
// Shared headless Vulkan device for the CyNSB GPU tests. Without a Vulkan 1.3 device with FP16
// support the tests are skipped (reported with MESSAGE), never failed: the CPU suite covers the
// physics, these tests cover the GPU paths.

#pragma once

#include <cynnl/vk/headless_host.hpp>

#include <memory>
#include <string>

namespace cynsb::test {

inline cynnl::vk::HeadlessHost* vkHost(std::string* why = nullptr) {
    static std::unique_ptr<cynnl::vk::HeadlessHost> host;
    static std::string error;
    static bool tried = false;
    if (!tried) {
        tried = true;
        cynnl::vk::HeadlessHostOptions o{};
        o.printDeviceSummary = true;
        auto r = cynnl::vk::HeadlessHost::create(o);
        if (r.ok()) {
            if (r.value()->ctx().capabilities().supportsFp16) {
                host = std::move(r).value();
            } else {
                error = "device without shaderFloat16 / shaderInt16";
            }
        } else {
            error = r.status().message;
        }
    }
    if (why) {
        *why = error;
    }
    return host.get();
}

} // namespace cynsb::test
