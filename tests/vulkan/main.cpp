// Copyright (c) 2026 CyNSB Contributors
// SPDX-License-Identifier: MIT

#define DOCTEST_CONFIG_IMPLEMENT
#include <doctest/doctest.h>

#include <cynnl/core/thread_pool.hpp>

int main(int argc, char** argv) {
    doctest::Context ctx;
    ctx.applyCommandLine(argc, argv);
    const int res = ctx.run();
    cynnl::shutdownThreadPool();
    return res;
}
