# Copyright (c) 2026 CyNSB Contributors
# SPDX-License-Identifier: MIT
#
# cynsb-bench: CPU stepper latency (1 / 16 / 64 bodies) vs the full FEM, accuracy of the reduced
# rollouts, OBJ dumps (--dump-meshes) and, with cynsb::vk, GPU reconstruction (10k / 50k vertices).

add_executable(cynsb-bench main.cpp)
target_link_libraries(cynsb-bench PRIVATE cynsb::bake)
if(TARGET cynsb::vk AND TARGET cynnl::vk_headless)
    target_link_libraries(cynsb-bench PRIVATE cynsb::vk cynnl::vk_headless)
    target_compile_definitions(cynsb-bench PRIVATE CYNSB_BENCH_GPU=1)
else()
    target_compile_definitions(cynsb-bench PRIVATE CYNSB_BENCH_GPU=0)
endif()
cynsb_configure_target(cynsb-bench)
