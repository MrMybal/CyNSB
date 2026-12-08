# Copyright (c) 2026 CyNSB Contributors
# SPDX-License-Identifier: MIT

add_executable(cynsb-tests-vulkan
    main.cpp
    test_vk_parity.cpp
    test_vk_bake.cpp
)
target_link_libraries(cynsb-tests-vulkan PRIVATE cynsb::bake cynsb::vk cynnl::vk_headless doctest::doctest)
target_include_directories(cynsb-tests-vulkan PRIVATE "${PROJECT_SOURCE_DIR}/tests/cpu")
cynsb_configure_target(cynsb-tests-vulkan)
add_test(NAME cynsb-tests-vulkan COMMAND cynsb-tests-vulkan)
