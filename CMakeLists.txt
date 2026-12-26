cmake_minimum_required(VERSION 3.22)

project(undifine
    VERSION 0.3.0
    DESCRIPTION "Hardware-aware tiered heterogeneous & distributed LLM inference engine"
    LANGUAGES CXX
)

# All executables land in the build root so `./build/weft` works on every platform.
set(CMAKE_RUNTIME_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}")
# Multi-config generators append Debug/Release; keep those flat too.
foreach(_cfg IN ITEMS DEBUG RELEASE RELWITHDEBINFO MINSIZEREL)
    set(CMAKE_RUNTIME_OUTPUT_DIRECTORY_${_cfg} "${CMAKE_BINARY_DIR}")
endforeach()

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)
set(CMAKE_EXPORT_COMPILE_COMMANDS ON)

# Platform & Backend Build Options
set(UDF_ENABLE_CUDA "AUTO" CACHE STRING "Enable CUDA backend (AUTO, ON, OFF)")
set_property(CACHE UDF_ENABLE_CUDA PROPERTY STRINGS AUTO ON OFF)

set(UDF_ENABLE_METAL "AUTO" CACHE STRING "Enable Apple Metal backend (AUTO, ON, OFF)")
set_property(CACHE UDF_ENABLE_METAL PROPERTY STRINGS AUTO ON OFF)

option(UDF_ENABLE_VULKAN "Enable Vulkan device discovery in Vulkan backend stub" OFF)

set(UDF_ENABLE_IO_URING "AUTO" CACHE STRING "Enable Linux io_uring async block store (AUTO, ON, OFF)")
set_property(CACHE UDF_ENABLE_IO_URING PROPERTY STRINGS AUTO ON OFF)

option(UDF_BUILD_TESTS "Build unit tests" ON)

# Resolve backend switches cleanly without polluting core/
set(_udf_cuda_arch_auto OFF)
if(NOT DEFINED CMAKE_CUDA_ARCHITECTURES)
    set(_udf_cuda_arch_auto ON)
endif()

set(UDF_USE_CUDA OFF)
if(UDF_ENABLE_CUDA STREQUAL "ON")
    enable_language(CUDA)
    find_package(CUDAToolkit REQUIRED)
    set(UDF_USE_CUDA ON)
elseif(UDF_ENABLE_CUDA STREQUAL "AUTO" AND NOT APPLE)
    include(CheckLanguage)
    check_language(CUDA)
    if(CMAKE_CUDA_COMPILER)
        enable_language(CUDA)
        find_package(CUDAToolkit QUIET)
        if(CUDAToolkit_FOUND)
            set(UDF_USE_CUDA ON)
        endif()
    endif()
endif()

if(UDF_USE_CUDA AND _udf_cuda_arch_auto)
    if(CMAKE_CUDA_COMPILER_VERSION VERSION_GREATER_EQUAL "11.8")
        if(CMAKE_VERSION VERSION_GREATER_EQUAL "3.23")
            set(CMAKE_CUDA_ARCHITECTURES "75;80;86;89;90-real;90-virtual" CACHE STRING
                "Default CUDA architectures (Turing/Ampere/Ada/Hopper + PTX)" FORCE)
        else()
            set(CMAKE_CUDA_ARCHITECTURES "75;80;86;89;90" CACHE STRING
                "Default CUDA architectures (Turing/Ampere/Ada/Hopper)" FORCE)
        endif()
    else()
        if(CMAKE_VERSION VERSION_GREATER_EQUAL "3.23")
            set(CMAKE_CUDA_ARCHITECTURES "75;80;86-real;86-virtual" CACHE STRING
                "Default CUDA architectures (Turing/Ampere + PTX)" FORCE)
        else()
            set(CMAKE_CUDA_ARCHITECTURES "75;80;86" CACHE STRING
                "Default CUDA architectures (Turing/Ampere)" FORCE)
        endif()
    endif()
endif()

set(UDF_USE_METAL OFF)
if(UDF_ENABLE_METAL STREQUAL "ON" OR (UDF_ENABLE_METAL STREQUAL "AUTO" AND APPLE))
    enable_language(OBJCXX)
    set(UDF_USE_METAL ON)
endif()

function(udf_apply_strict_warnings target_name)
    if(MSVC)
        target_compile_options(${target_name} PRIVATE
            $<$<COMPILE_LANGUAGE:CXX>:/W4 /permissive->
        )
    else()
        target_compile_options(${target_name} PRIVATE
            $<$<OR:$<COMPILE_LANGUAGE:CXX>,$<COMPILE_LANGUAGE:OBJCXX>>:-Wall -Wextra -Wpedantic>
        )
    endif()
endfunction()

message(STATUS "undifine configuration:")
message(STATUS "  Host/Target OS : ${CMAKE_SYSTEM_NAME} (${CMAKE_SYSTEM_PROCESSOR})")
message(STATUS "  CUDA backend   : ${UDF_USE_CUDA}")
message(STATUS "  Metal backend  : ${UDF_USE_METAL}")
message(STATUS "  Vulkan stub    : ${UDF_ENABLE_VULKAN}")
message(STATUS "  Tests enabled  : ${UDF_BUILD_TESTS}")

add_subdirectory(core)
add_subdirectory(pal)
add_subdirectory(backends)
add_subdirectory(apps/weft)
add_subdirectory(apps/profiler)
add_subdirectory(apps/run)

if(UDF_BUILD_TESTS)
    enable_testing()
    add_subdirectory(tests)
endif()
