# Copyright (c) 2026 CyNSB Contributors
# SPDX-License-Identifier: MIT
#
# cynsb_vk (ALIAS cynsb::vk): Vulkan 1.3/1.4 + Slang runtime of CyNSB on top of cynnl::vk.
# Kernels (shaders/kernels/*.slang) import the public modules `cynnl` (CyNNL) and `cynsb`
# (shaders/public/cynsb.slang) and are compiled by cynnl_add_slang_shader() to SPIR-V 1.6.

cynnl_resolve_slangc()

set(CYNSB_SHADER_GEN_DIR "${CMAKE_CURRENT_BINARY_DIR}/generated_shaders")
set(CYNSB_SPIRV_OUTPUT_DIR "${CMAKE_CURRENT_BINARY_DIR}/spirv" CACHE PATH
    "Directory of compiled CyNSB SPIR-V programs (<name>.spv)")
file(MAKE_DIRECTORY "${CYNSB_SHADER_GEN_DIR}" "${CYNSB_SPIRV_OUTPUT_DIR}")
set(CYNNL_SLANG_WARNINGS_AS_ERRORS ${CYNSB_WARNINGS_AS_ERRORS})

set(_cynsb_programs cynsb_residual cynsb_reconstruct cynsb_normals)
set(_cynsb_spirv_files "")
set(_cynsb_spirv_headers "")
foreach(_name IN LISTS _cynsb_programs)
    cynnl_add_slang_shader(
        NAME ${_name}
        SOURCE "${PROJECT_SOURCE_DIR}/shaders/kernels/${_name}.slang"
        ENTRY main
        STAGE compute
        PROFILE spirv_1_6
        NAMESPACE "cynsb::shaders"
        INCLUDE_DIRS "${CYNSB_PUBLIC_SLANG_DIR}"
        EXTRA_ARGS -fvk-use-scalar-layout
        OUTPUT_DIR "${CYNSB_SPIRV_OUTPUT_DIR}"
        OUTPUT_HEADER "${CYNSB_SHADER_GEN_DIR}/${_name}_spv.hpp"
        DEPENDS "${CYNSB_PUBLIC_SLANG_DIR}/cynsb.slang"
    )
    list(APPEND _cynsb_spirv_files "${CYNSB_SPIRV_OUTPUT_DIR}/${_name}.spv")
    list(APPEND _cynsb_spirv_headers "${CYNSB_SHADER_GEN_DIR}/${_name}_spv.hpp")
endforeach()
add_custom_target(cynsb_spirv ALL DEPENDS ${_cynsb_spirv_files})

set(_cynsb_vk_embedded "")
if(CYNSB_EMBED_SPIRV)
    set(_cynsb_vk_embedded ${_cynsb_spirv_headers})
endif()

add_library(cynsb_vk STATIC vk_session.cpp ${_cynsb_vk_embedded})
add_library(cynsb::vk ALIAS cynsb_vk)
add_dependencies(cynsb_vk cynsb_spirv)
target_compile_definitions(cynsb_vk PRIVATE
    CYNSB_EMBEDDED_SPIRV=$<BOOL:${CYNSB_EMBED_SPIRV}>
    CYNSB_SPIRV_OUTPUT_DIR="${CYNSB_SPIRV_OUTPUT_DIR}"
)
target_include_directories(cynsb_vk
    PUBLIC
        $<BUILD_INTERFACE:${PROJECT_SOURCE_DIR}/include>
        $<BUILD_INTERFACE:${CYNSB_GENERATED_INCLUDE_DIR}>
        $<INSTALL_INTERFACE:${CMAKE_INSTALL_INCLUDEDIR}>
    PRIVATE
        "${CYNSB_SHADER_GEN_DIR}"
)
target_compile_features(cynsb_vk PUBLIC cxx_std_20)
target_link_libraries(cynsb_vk PUBLIC cynsb::core cynnl::vk)
set_target_properties(cynsb_vk PROPERTIES
    EXPORT_NAME vk
    DEBUG_POSTFIX d
    CYNSB_SPIRV_OUTPUT_DIR "${CYNSB_SPIRV_OUTPUT_DIR}"
)
cynsb_configure_target(cynsb_vk)
