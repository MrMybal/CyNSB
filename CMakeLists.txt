cmake_minimum_required(VERSION 3.23)

project(CyNSB
    VERSION 0.1.0
    DESCRIPTION "Cy Neural Soft-Body - real-time neural subspace soft-body dynamics built on CyNNL 0.4.0 (C++20 + Slang + Vulkan 1.3/1.4)"
    LANGUAGES C CXX
)

# ---------------------------------------------------------------------------
# Options
# ---------------------------------------------------------------------------
option(CYNSB_ENABLE_VULKAN      "Build Vulkan 1.3/1.4 + Slang runtime (cynsb_vk)"            ON)
option(CYNSB_EMBED_SPIRV        "Embed compiled SPIR-V shaders into cynsb_vk"                 ON)
option(CYNSB_BUILD_BAKE_CLI     "Build the cynsb-bake CLI executable"                         ${PROJECT_IS_TOP_LEVEL})
option(CYNSB_BUILD_TESTS        "Build cynsb-tests-cpu (and cynsb-tests-vulkan with Vulkan)"  ${PROJECT_IS_TOP_LEVEL})
option(CYNSB_BUILD_BENCHMARKS   "Build cynsb-bench (CPU part always, GPU part with Vulkan)"   ${PROJECT_IS_TOP_LEVEL})
option(CYNSB_WARNINGS_AS_ERRORS "Treat compiler warnings as errors (/WX, -Werror)"            OFF)
option(CYNSB_INSTALL            "Generate install rules and the CyNSB CMake package (requires CYNSB_USE_INSTALLED_CYNNL=ON)" OFF)

set(CYNSB_PUBLIC_SLANG_DIR "${PROJECT_SOURCE_DIR}/shaders/public"
    CACHE PATH "Directory containing the CyNSB public Slang module (import cynsb;)")

if(PROJECT_IS_TOP_LEVEL)
    set(CMAKE_CXX_STANDARD 20)
    set(CMAKE_CXX_STANDARD_REQUIRED ON)
    set(CMAKE_CXX_EXTENSIONS OFF)
    set(CMAKE_EXPORT_COMPILE_COMMANDS ON)
endif()

include(GNUInstallDirs)

# Include by path so CyNNL's own CMAKE_MODULE_PATH lookups are never shadowed.
include("${CMAKE_CURRENT_SOURCE_DIR}/cmake/ImportCyNNL.cmake")

# ---------------------------------------------------------------------------
# Warning / optimization flags helper (PRIVATE so nothing leaks to consumers)
# ---------------------------------------------------------------------------
function(cynsb_configure_target target_name)
    if(MSVC)
        target_compile_options(${target_name} PRIVATE /W4 /permissive- /Zc:__cplusplus)
        if(CMAKE_GENERATOR MATCHES "Visual Studio")
            target_compile_options(${target_name} PRIVATE /MP)
        endif()
        if(CYNSB_WARNINGS_AS_ERRORS)
            target_compile_options(${target_name} PRIVATE /WX)
        endif()
        target_compile_definitions(${target_name} PRIVATE NOMINMAX _CRT_SECURE_NO_WARNINGS)
    else()
        target_compile_options(${target_name} PRIVATE -Wall -Wextra -Wpedantic -Wno-missing-field-initializers)
        if(CYNSB_WARNINGS_AS_ERRORS)
            target_compile_options(${target_name} PRIVATE -Werror)
        endif()
    endif()
endfunction()

# ---------------------------------------------------------------------------
# Generated version header
# ---------------------------------------------------------------------------
set(CYNSB_GENERATED_INCLUDE_DIR "${PROJECT_BINARY_DIR}/include")
configure_file(include/cynsb/version.hpp.in "${CYNSB_GENERATED_INCLUDE_DIR}/cynsb/version.hpp" @ONLY)

# ---------------------------------------------------------------------------
# Target: cynsb_core (ALIAS cynsb::core) - 100% C++20, zero Vulkan
# ---------------------------------------------------------------------------
add_library(cynsb_core STATIC
    src/core/math.cpp
    src/core/tet_mesh.cpp
    src/core/neo_hookean.cpp
    src/core/colliders.cpp
    src/core/fem_solver.cpp
    src/core/linalg.cpp
    src/core/model.cpp
    src/core/format.cpp
    src/core/decoder.cpp
    src/core/energy_net.cpp
    src/core/stepper.cpp
    src/core/cpu_session.cpp
    src/core/visual_mesh.cpp
    src/core/obj_export.cpp
)
add_library(cynsb::core ALIAS cynsb_core)

target_include_directories(cynsb_core
    PUBLIC
        $<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/include>
        $<BUILD_INTERFACE:${CYNSB_GENERATED_INCLUDE_DIR}>
        $<INSTALL_INTERFACE:${CMAKE_INSTALL_INCLUDEDIR}>
)
target_compile_features(cynsb_core PUBLIC cxx_std_20)
target_link_libraries(cynsb_core PUBLIC cynnl::core)
set_target_properties(cynsb_core PROPERTIES EXPORT_NAME core DEBUG_POSTFIX d)
cynsb_configure_target(cynsb_core)

# ---------------------------------------------------------------------------
# Target: cynsb_vk (ALIAS cynsb::vk) - Vulkan 1.3/1.4 + Slang (optional)
# ---------------------------------------------------------------------------
if(CYNSB_ENABLE_VULKAN AND EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/src/vk/CMakeLists.txt")
    add_subdirectory(src/vk)
endif()

# ---------------------------------------------------------------------------
# Target: cynsb_bake (ALIAS cynsb::bake) + CLI cynsb-bake
# ---------------------------------------------------------------------------
add_library(cynsb_bake STATIC
    src/bake/scenarios.cpp
    src/bake/baker.cpp
)
add_library(cynsb::bake ALIAS cynsb_bake)

target_include_directories(cynsb_bake
    PUBLIC
        $<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/include>
        $<BUILD_INTERFACE:${CYNSB_GENERATED_INCLUDE_DIR}>
        $<INSTALL_INTERFACE:${CMAKE_INSTALL_INCLUDEDIR}>
)
target_compile_features(cynsb_bake PUBLIC cxx_std_20)
target_link_libraries(cynsb_bake PUBLIC cynsb::core)
if(CYNSB_ENABLE_VULKAN AND TARGET cynsb::vk)
    target_sources(cynsb_bake PRIVATE src/bake/gpu_trainer.cpp)
    target_link_libraries(cynsb_bake PUBLIC cynsb::vk)
    target_compile_definitions(cynsb_bake PUBLIC CYNSB_HAS_VULKAN=1)
    if(TARGET cynnl::vk_headless)
        target_link_libraries(cynsb_bake PUBLIC cynnl::vk_headless)
        target_compile_definitions(cynsb_bake PUBLIC CYNSB_HAS_VK_HEADLESS=1)
    else()
        target_compile_definitions(cynsb_bake PUBLIC CYNSB_HAS_VK_HEADLESS=0)
    endif()
else()
    target_compile_definitions(cynsb_bake PUBLIC CYNSB_HAS_VULKAN=0 CYNSB_HAS_VK_HEADLESS=0)
endif()
set_target_properties(cynsb_bake PROPERTIES EXPORT_NAME bake DEBUG_POSTFIX d)
cynsb_configure_target(cynsb_bake)

if(CYNSB_BUILD_BAKE_CLI)
    add_executable(cynsb-bake src/bake/main_cli.cpp)
    target_link_libraries(cynsb-bake PRIVATE cynsb::bake)
    cynsb_configure_target(cynsb-bake)
endif()

# ---------------------------------------------------------------------------
# Tests
# ---------------------------------------------------------------------------
set(CYNSB_HAS_VK_HEADLESS FALSE)
if(TARGET cynnl::vk_headless)
    set(CYNSB_HAS_VK_HEADLESS TRUE)
endif()

if(CYNSB_BUILD_TESTS)
    enable_testing()

    add_executable(cynsb-tests-cpu
        tests/cpu/main.cpp
        tests/cpu/test_format.cpp
        tests/cpu/test_mesh.cpp
        tests/cpu/test_neo_hookean.cpp
        tests/cpu/test_fem.cpp
        tests/cpu/test_linalg.cpp
        tests/cpu/test_bake_and_dynamics.cpp
    )
    target_link_libraries(cynsb-tests-cpu PRIVATE cynsb::bake doctest::doctest)
    cynsb_configure_target(cynsb-tests-cpu)
    add_test(NAME cynsb-tests-cpu COMMAND cynsb-tests-cpu)

    if(CYNSB_ENABLE_VULKAN AND TARGET cynsb::vk AND CYNSB_HAS_VK_HEADLESS
       AND EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/tests/vulkan/CMakeLists.txt")
        add_subdirectory(tests/vulkan)
    endif()
endif()

# ---------------------------------------------------------------------------
# Benchmarks (CPU latency always; GPU reconstruction when cynsb::vk is built)
# ---------------------------------------------------------------------------
if(CYNSB_BUILD_BENCHMARKS AND EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/bench/CMakeLists.txt")
    add_subdirectory(bench)
endif()

# ---------------------------------------------------------------------------
# Install / Export
# ---------------------------------------------------------------------------
if(CYNSB_INSTALL)
    include(CMakePackageConfigHelpers)

    set(CYNSB_INSTALL_CMAKEDIR "${CMAKE_INSTALL_LIBDIR}/cmake/CyNSB" CACHE STRING
        "Install directory of the CyNSB CMake package")
    set(CYNSB_INSTALL_SLANGDIR "${CMAKE_INSTALL_DATADIR}/cynsb/slang" CACHE STRING
        "Install directory of the public Slang module")

    set(_cynsb_install_targets cynsb_core cynsb_bake)
    if(TARGET cynsb_vk)
        list(APPEND _cynsb_install_targets cynsb_vk)
    endif()

    install(TARGETS ${_cynsb_install_targets}
        EXPORT CyNSBTargets
        ARCHIVE DESTINATION "${CMAKE_INSTALL_LIBDIR}"
        LIBRARY DESTINATION "${CMAKE_INSTALL_LIBDIR}"
        RUNTIME DESTINATION "${CMAKE_INSTALL_BINDIR}"
    )
    install(DIRECTORY include/cynsb
        DESTINATION "${CMAKE_INSTALL_INCLUDEDIR}"
        FILES_MATCHING PATTERN "*.hpp"
    )
    install(FILES "${CYNSB_GENERATED_INCLUDE_DIR}/cynsb/version.hpp"
        DESTINATION "${CMAKE_INSTALL_INCLUDEDIR}/cynsb"
    )
    install(DIRECTORY "${CYNSB_PUBLIC_SLANG_DIR}/"
        DESTINATION "${CYNSB_INSTALL_SLANGDIR}"
        FILES_MATCHING PATTERN "*.slang"
    )
    install(EXPORT CyNSBTargets
        NAMESPACE cynsb::
        FILE CyNSBTargets.cmake
        DESTINATION "${CYNSB_INSTALL_CMAKEDIR}"
    )
    configure_package_config_file(cmake/CyNSBConfig.cmake.in
        "${PROJECT_BINARY_DIR}/CyNSBConfig.cmake"
        INSTALL_DESTINATION "${CYNSB_INSTALL_CMAKEDIR}"
        PATH_VARS CYNSB_INSTALL_SLANGDIR
    )
    write_basic_package_version_file("${PROJECT_BINARY_DIR}/CyNSBConfigVersion.cmake"
        VERSION ${PROJECT_VERSION}
        COMPATIBILITY SameMinorVersion
    )
    install(FILES
        "${PROJECT_BINARY_DIR}/CyNSBConfig.cmake"
        "${PROJECT_BINARY_DIR}/CyNSBConfigVersion.cmake"
        DESTINATION "${CYNSB_INSTALL_CMAKEDIR}"
    )
endif()
