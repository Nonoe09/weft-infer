set(BACKEND_SOURCES
    src/common/backend_registry.cpp
    src/cpu/cpu_backend.cpp
    src/cpu/cpu_execution_session.cpp
    src/cpu/cpu_gguf_weights.cpp
    src/cpu/cpu_vision_runtime.cpp
    src/common/vision_runtime_stub.cpp
    src/vulkan/vulkan_backend.cpp
)

if(UDF_USE_CUDA)
    list(APPEND BACKEND_SOURCES
        src/cuda/cuda_backend.cpp
        src/cuda/cuda_device_pool.cpp
        src/cuda/cuda_cross_device_link.cpp
        src/cuda/cuda_gpu_stage.cpp
        src/cuda/cuda_probes.cu
        src/cuda/cuda_kernels.cu
        src/cuda/cuda_gdn_kernels.cu
        src/cuda/cuda_gguf_kernels.cu
        src/cuda/cuda_vision_kernels.cu
        src/cuda/cuda_vision.cu
        src/cuda/cuda_execution_session.cpp
        src/cuda/cuda_weight_loader.cpp
        src/cuda/cuda_attn_executor.cpp
        src/cuda/cuda_ffn_executor.cpp
        src/cuda/cuda_gguf_hybrid.cpp
    )
endif()

if(UDF_USE_METAL)
    list(APPEND BACKEND_SOURCES
        src/metal/metal_backend.mm
        src/metal/metal_execution_session.mm
        src/metal/metal_vision.mm
    )
endif()

add_library(udf_backends STATIC ${BACKEND_SOURCES})
add_library(udf::backends ALIAS udf_backends)

target_include_directories(udf_backends
    PUBLIC
        $<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/include>
)

find_package(Threads REQUIRED)
target_link_libraries(udf_backends
    PUBLIC
        udf::core
        udf::pal
    PRIVATE
        Threads::Threads
)

if(UDF_USE_CUDA)
    target_compile_definitions(udf_backends PRIVATE UDF_HAS_CUDA=1)
    target_link_libraries(udf_backends PRIVATE CUDA::cudart CUDA::cuda_driver CUDA::cublas)
    set_target_properties(udf_backends PROPERTIES CUDA_STANDARD 17 CUDA_STANDARD_REQUIRED ON)
    if(WIN32)
        target_link_libraries(udf_backends PRIVATE dxgi)
    endif()
endif()

if(UDF_USE_METAL)
    target_compile_definitions(udf_backends PRIVATE UDF_HAS_METAL=1)
    find_library(METAL_FRAMEWORK Metal REQUIRED)
    find_library(FOUNDATION_FRAMEWORK Foundation REQUIRED)
    target_link_libraries(udf_backends PRIVATE ${METAL_FRAMEWORK} ${FOUNDATION_FRAMEWORK})
    set_source_files_properties(
        src/metal/metal_backend.mm
        src/metal/metal_execution_session.mm
        src/metal/metal_vision.mm
        PROPERTIES COMPILE_FLAGS "-fobjc-arc"
    )
endif()

if(UDF_ENABLE_VULKAN)
    find_package(Vulkan QUIET)
    if(Vulkan_FOUND)
        target_compile_definitions(udf_backends PRIVATE UDF_HAS_VULKAN=1)
        target_link_libraries(udf_backends PRIVATE Vulkan::Vulkan)
    endif()
endif()

target_compile_features(udf_backends PUBLIC cxx_std_20)
udf_apply_strict_warnings(udf_backends)
