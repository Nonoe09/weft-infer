# The allocation-counting tests replace operator new/delete with malloc/free on
# purpose, which GCC >= 11 flags as -Wmismatched-new-delete.
function(udf_allow_malloc_new_delete_hooks target_name)
    if(CMAKE_CXX_COMPILER_ID STREQUAL "GNU")
        target_compile_options(${target_name} PRIVATE -Wno-mismatched-new-delete)
    endif()
endfunction()

function(udf_configure_test target_name)
    target_compile_features(${target_name} PRIVATE cxx_std_20)
    if(NOT MSVC)
        target_compile_options(${target_name} PRIVATE -UNDEBUG)
    endif()
    udf_apply_strict_warnings(${target_name})
endfunction()

# Every test that resolves a hardware profile must not share the user's profile
# cache: the CPU-only and CUDA builds probe different device sets, so they would
# alternately invalidate each other's file and pay a full hardware re-probe on
# each cold start (the flake behind `serve_cluster_pp` timeouts). Giving each
# build directory its own cache makes the probe run once and stay warm.
function(udf_isolation_env out_var)
    set(cache_dir "${CMAKE_BINARY_DIR}/test-profile-cache")
    set(${out_var}
        "XDG_CACHE_HOME=${cache_dir};WEFT_PROFILE_CACHE_DIR=${cache_dir}/weft"
        PARENT_SCOPE)
endfunction()

function(udf_add_test test_name target_name)
    add_test(NAME ${test_name} COMMAND ${target_name})
    udf_isolation_env(isolation_env)
    set_tests_properties(${test_name} PROPERTIES ENVIRONMENT "${isolation_env}")
endfunction()

add_executable(test_core_schema_roofline
    test_core_schema_roofline.cpp
)
target_link_libraries(test_core_schema_roofline PRIVATE udf::core)
target_compile_definitions(test_core_schema_roofline PRIVATE UDF_SOURCE_DIR="${CMAKE_SOURCE_DIR}")
udf_configure_test(test_core_schema_roofline)
udf_add_test(core_schema_roofline test_core_schema_roofline)

add_executable(test_pal_and_cpu_probe
    test_pal_and_cpu_probe.cpp
)
target_link_libraries(test_pal_and_cpu_probe PRIVATE udf::core udf::pal udf::backends)
udf_configure_test(test_pal_and_cpu_probe)
udf_add_test(pal_and_cpu_probe test_pal_and_cpu_probe)

add_executable(test_mvp_engine
    test_mvp_engine.cpp
)
target_link_libraries(test_mvp_engine PRIVATE udf::core udf::pal udf::backends)
udf_configure_test(test_mvp_engine)
udf_allow_malloc_new_delete_hooks(test_mvp_engine)
udf_add_test(mvp_engine test_mvp_engine)

add_executable(test_hf_loader_and_tokenizer
    test_hf_loader_and_tokenizer.cpp
)
target_link_libraries(test_hf_loader_and_tokenizer PRIVATE udf::core udf::pal udf::backends)
udf_configure_test(test_hf_loader_and_tokenizer)
udf_add_test(hf_loader_and_tokenizer test_hf_loader_and_tokenizer)

add_executable(test_metal_execution
    test_metal_execution.cpp
)
target_link_libraries(test_metal_execution PRIVATE udf::core udf::pal udf::backends ${CMAKE_DL_LIBS})
udf_configure_test(test_metal_execution)
udf_allow_malloc_new_delete_hooks(test_metal_execution)
udf_add_test(metal_execution test_metal_execution)

if(UDF_HAS_METAL)
    add_executable(test_metal_gdn test_metal_gdn.mm)
    target_compile_options(test_metal_gdn PRIVATE -fobjc-arc)
    target_link_libraries(test_metal_gdn PRIVATE
        udf::core
        "-framework Metal" "-framework Foundation")
    udf_configure_test(test_metal_gdn)
    udf_add_test(metal_gdn test_metal_gdn)
endif()

add_executable(test_cuda_execution
    test_cuda_execution.cpp
)
target_link_libraries(test_cuda_execution PRIVATE udf::core udf::pal udf::backends ${CMAKE_DL_LIBS})
udf_configure_test(test_cuda_execution)
udf_allow_malloc_new_delete_hooks(test_cuda_execution)
udf_add_test(cuda_execution test_cuda_execution)

if(UDF_USE_CUDA)
    add_executable(test_cuda_ops
        test_cuda_ops.cpp
    )
    target_link_libraries(test_cuda_ops PRIVATE udf::core udf::pal udf::backends CUDA::cudart)
    target_include_directories(test_cuda_ops PRIVATE ${CMAKE_SOURCE_DIR}/backends/src/cuda)
    udf_configure_test(test_cuda_ops)
    udf_add_test(cuda_ops test_cuda_ops)

    add_executable(test_cuda_hybrid
        test_cuda_hybrid.cpp
    )
    target_link_libraries(test_cuda_hybrid PRIVATE udf::core udf::pal udf::backends CUDA::cudart)
    udf_configure_test(test_cuda_hybrid)
    udf_add_test(cuda_hybrid test_cuda_hybrid)

    add_executable(test_cuda_device_pool
        test_cuda_device_pool.cpp
    )
    target_link_libraries(test_cuda_device_pool PRIVATE udf::core udf::pal udf::backends CUDA::cudart CUDA::cublas)
    target_include_directories(test_cuda_device_pool PRIVATE ${CMAKE_SOURCE_DIR}/backends/src/cuda)
    udf_configure_test(test_cuda_device_pool)
    udf_add_test(cuda_device_pool test_cuda_device_pool)

    add_executable(test_cuda_multi_stage
        test_cuda_multi_stage.cpp
    )
    target_link_libraries(test_cuda_multi_stage PRIVATE weft_cli udf::core udf::pal udf::backends CUDA::cudart CUDA::cublas)
    target_include_directories(test_cuda_multi_stage PRIVATE ${CMAKE_SOURCE_DIR}/backends/src/cuda)
    udf_configure_test(test_cuda_multi_stage)
    udf_add_test(cuda_multi_stage test_cuda_multi_stage)

    add_executable(test_cuda_gdn
        test_cuda_gdn.cpp
    )
    target_link_libraries(test_cuda_gdn PRIVATE udf::core udf::pal udf::backends CUDA::cudart)
    target_include_directories(test_cuda_gdn PRIVATE ${CMAKE_SOURCE_DIR}/backends/src/cuda)
    udf_configure_test(test_cuda_gdn)
    udf_add_test(cuda_gdn test_cuda_gdn)
endif()

add_executable(test_vram_arena
    test_vram_arena.cpp
)
target_link_libraries(test_vram_arena PRIVATE udf::core ${CMAKE_DL_LIBS})
udf_configure_test(test_vram_arena)
udf_add_test(vram_arena test_vram_arena)

add_executable(test_multi_gpu_planner
    test_multi_gpu_planner.cpp
)
target_link_libraries(test_multi_gpu_planner PRIVATE udf::core)
udf_configure_test(test_multi_gpu_planner)
udf_add_test(multi_gpu_planner test_multi_gpu_planner)

add_executable(test_hetero_dual_track
    test_hetero_dual_track.cpp
)
target_link_libraries(test_hetero_dual_track PRIVATE udf::core udf::pal udf::backends ${CMAKE_DL_LIBS})
udf_configure_test(test_hetero_dual_track)
udf_allow_malloc_new_delete_hooks(test_hetero_dual_track)
udf_add_test(hetero_dual_track test_hetero_dual_track)

add_executable(test_kv_tiering
    test_kv_tiering.cpp
)
target_link_libraries(test_kv_tiering PRIVATE udf::core udf::pal udf::backends ${CMAKE_DL_LIBS})
udf_configure_test(test_kv_tiering)
udf_allow_malloc_new_delete_hooks(test_kv_tiering)
udf_add_test(kv_tiering test_kv_tiering)

add_executable(test_serve_and_radix
    test_serve_and_radix.cpp
)
target_link_libraries(test_serve_and_radix PRIVATE udf::core udf::pal udf::backends ${CMAKE_DL_LIBS})
udf_configure_test(test_serve_and_radix)
udf_allow_malloc_new_delete_hooks(test_serve_and_radix)
udf_add_test(serve_and_radix test_serve_and_radix)

add_executable(test_speculative_decoding
    test_speculative_decoding.cpp
)
target_link_libraries(test_speculative_decoding PRIVATE udf::core udf::pal udf::backends ${CMAKE_DL_LIBS})
udf_configure_test(test_speculative_decoding)
udf_allow_malloc_new_delete_hooks(test_speculative_decoding)
udf_add_test(speculative_decoding test_speculative_decoding)

# v0.1 Phase A: Llama/Mistral/Mixtral parsing, chat templates and the advisor.
# RFC-007 platform contract: streaming parsers, fidelity and priority policy.
add_executable(test_platform_contract
    test_platform_contract.cpp
)
target_link_libraries(test_platform_contract PRIVATE udf::core)
udf_configure_test(test_platform_contract)
udf_add_test(platform_contract test_platform_contract)

# Phase B: the embedded dashboard and the system JSON APIs it consumes.
add_executable(test_serve_ui_and_system_api
    test_serve_ui_and_system_api.cpp
)
target_link_libraries(test_serve_ui_and_system_api PRIVATE weft_cli udf::core udf::pal ${CMAKE_DL_LIBS})
target_compile_definitions(test_serve_ui_and_system_api PRIVATE UDF_SOURCE_DIR="${CMAKE_SOURCE_DIR}")
udf_configure_test(test_serve_ui_and_system_api)
udf_add_test(serve_ui_and_system_api test_serve_ui_and_system_api)

add_executable(test_model_advisor_and_templates
    test_model_advisor_and_templates.cpp
)
target_link_libraries(test_model_advisor_and_templates PRIVATE udf::core udf::pal udf::backends)
udf_configure_test(test_model_advisor_and_templates)
udf_add_test(model_advisor_and_templates test_model_advisor_and_templates)

add_executable(test_pp_fault_recovery
    test_pp_fault_recovery.cpp
)
target_link_libraries(test_pp_fault_recovery PRIVATE udf::core udf::pal udf::backends)
udf_configure_test(test_pp_fault_recovery)
udf_allow_malloc_new_delete_hooks(test_pp_fault_recovery)
udf_add_test(pp_fault_recovery test_pp_fault_recovery)

add_executable(test_cluster_transport
    test_cluster_transport.cpp
)
target_link_libraries(test_cluster_transport PRIVATE udf::core udf::pal ${CMAKE_DL_LIBS})
udf_configure_test(test_cluster_transport)
udf_add_test(cluster_transport test_cluster_transport)

# 5B-1 step 4: layer slicing, 2-node planner oracle and a sealed-frame Head/Tail
# loopback that must match the single-node model with zero step allocations.
add_executable(test_pp_stage_execution
    test_pp_stage_execution.cpp
)
target_link_libraries(test_pp_stage_execution PRIVATE udf::core udf::pal udf::backends ${CMAKE_DL_LIBS})
udf_configure_test(test_pp_stage_execution)
udf_allow_malloc_new_delete_hooks(test_pp_stage_execution)
udf_add_test(pp_stage_execution test_pp_stage_execution)

# Loopback integration check for the authenticated calibration CLI: one process
# plays both endpoints and must complete the PSK handshake plus both directions.
add_test(NAME cluster_net_selftest
         COMMAND $<TARGET_FILE:weft> profile --net-selftest --psk ctest-psk)
udf_isolation_env(net_selftest_env)
set_tests_properties(cluster_net_selftest PROPERTIES ENVIRONMENT "${net_selftest_env}")

# A4/A5: serve control plane (empty start, traversal guard, hot swap) and the three
# wire protocols, exercised over a real loopback server with a synthetic checkpoint.
add_executable(test_serve_control_and_protocols
    test_serve_control_and_protocols.cpp
)
target_link_libraries(test_serve_control_and_protocols PRIVATE weft_cli udf::core udf::pal udf::backends)
udf_configure_test(test_serve_control_and_protocols)
udf_add_test(serve_control_and_protocols test_serve_control_and_protocols)

# Sprint 2A: elastic pipeline parallel through `weft serve` -- async connect, live
# topology, real socket generation, a tail that dies mid-stream and the degraded
# local path that must reproduce the exact same tokens.
add_executable(test_serve_cluster_pp
    test_serve_cluster_pp.cpp
)
target_link_libraries(test_serve_cluster_pp PRIVATE weft_cli udf::core udf::pal udf::backends ${CMAKE_DL_LIBS})
udf_configure_test(test_serve_cluster_pp)
udf_add_test(serve_cluster_pp test_serve_cluster_pp)

# Checkpoint 3A: GGUF v2/v3 reader, Q4_0/Q8_0/Q4_K/Q6_K reference kernels,
# embedded tokenizer and a CPU end-to-end single-file GGUF run.
add_executable(test_gguf_core_and_cpu
    test_gguf_core_and_cpu.cpp
)
target_link_libraries(test_gguf_core_and_cpu PRIVATE udf::core udf::pal udf::backends ${CMAKE_DL_LIBS})
udf_configure_test(test_gguf_core_and_cpu)
udf_allow_malloc_new_delete_hooks(test_gguf_core_and_cpu)
udf_add_test(gguf_core_and_cpu test_gguf_core_and_cpu)

# Checkpoint 3B: Metal/CUDA GGUF kernels vs the CPU reference, plus a real
# loopback weft serve .gguf scan/load/unload integration run.
add_executable(test_gguf_gpu_and_serve
    test_gguf_gpu_and_serve.cpp
)
target_link_libraries(test_gguf_gpu_and_serve PRIVATE weft_cli udf::core udf::pal udf::backends ${CMAKE_DL_LIBS})
udf_configure_test(test_gguf_gpu_and_serve)
udf_add_test(gguf_gpu_and_serve test_gguf_gpu_and_serve)

# Sprint 5B: Qwen2.5-VL preprocessing, vision layout/RoPE, 3-D M-RoPE and runtime parity.
add_executable(test_vision_vl
    test_vision_vl.cpp
)
target_link_libraries(test_vision_vl PRIVATE weft_cli udf::core udf::pal udf::backends)
udf_configure_test(test_vision_vl)

# v0.2.1 Phase 1: Split-GGUF multi-shard loading and non-LM auxiliary tensor skip.
add_executable(test_split_gguf
    test_split_gguf.cpp
)
target_link_libraries(test_split_gguf PRIVATE udf::core udf::pal udf::backends ${CMAKE_DL_LIBS})
target_include_directories(test_split_gguf PRIVATE "${CMAKE_SOURCE_DIR}/apps/weft")
udf_configure_test(test_split_gguf)
udf_add_test(split_gguf test_split_gguf)

# v0.2.1 Phase 1: Asymmetric K8V4 KV layout, codec, planner, backends and tiering.
add_executable(test_kv_k8v4
    test_kv_k8v4.cpp
)
target_link_libraries(test_kv_k8v4 PRIVATE udf::core udf::pal udf::backends ${CMAKE_DL_LIBS})
udf_configure_test(test_kv_k8v4)
udf_add_test(kv_k8v4 test_kv_k8v4)

# v0.2.1 Phase 2: Hadamard-rotated Q4_0 KV layout, orthogonality, outlier suppression and tiering.
add_executable(test_kv_q4_0
    test_kv_q4_0.cpp
)
target_link_libraries(test_kv_q4_0 PRIVATE udf::core udf::pal udf::backends ${CMAKE_DL_LIBS})
udf_configure_test(test_kv_q4_0)
udf_add_test(kv_q4_0 test_kv_q4_0)

add_executable(test_sub4_quant
    test_sub4_quant.cpp
)
target_link_libraries(test_sub4_quant PRIVATE udf::core udf::pal udf::backends ${CMAKE_DL_LIBS})
udf_configure_test(test_sub4_quant)
udf_add_test(sub4_quant test_sub4_quant)

# v0.2.1 Phase 2: Universal thinking budget API parsing and auto-close transition.
add_executable(test_thinking_budget
    test_thinking_budget.cpp
)
target_link_libraries(test_thinking_budget PRIVATE weft_cli udf::core udf::pal udf::backends ${CMAKE_DL_LIBS})
udf_configure_test(test_thinking_budget)
udf_add_test(thinking_budget test_thinking_budget)

# v0.2.2 Step 1: ModelExecutionSpec contract and topology-aware MultiGpuContextPlanner.
add_executable(test_execution_spec
    test_execution_spec.cpp
)
target_link_libraries(test_execution_spec PRIVATE udf::core)
udf_configure_test(test_execution_spec)
udf_add_test(execution_spec test_execution_spec)

# v0.2.2 Step 2: weft bench standardized suites and --compare regression gate.
add_executable(test_bench
    test_bench.cpp
)
target_link_libraries(test_bench PRIVATE weft_cli udf::core udf::pal udf::backends ${CMAKE_DL_LIBS})
udf_configure_test(test_bench)
udf_add_test(bench test_bench)

# v0.3.0 Phase 1A: State-Aware HiRadix, StateSnapshotStore and <think> rollback.
add_executable(test_state_hiradix
    test_state_hiradix.cpp
)
target_link_libraries(test_state_hiradix PRIVATE udf::core)
udf_configure_test(test_state_hiradix)
udf_add_test(state_hiradix test_state_hiradix)

# v0.3.0 Phase 1B-1: Gated DeltaNet spec, recurrence parity and Prefill Tail Split.
add_executable(test_gated_deltanet_cpu
    test_gated_deltanet_cpu.cpp
)
target_link_libraries(test_gated_deltanet_cpu PRIVATE udf::core)
udf_configure_test(test_gated_deltanet_cpu)
udf_add_test(gated_deltanet_cpu test_gated_deltanet_cpu)

# v0.3.0 Phase 1C: end-to-end State-Aware HiRadix, Tail Split, <think> rollback and branching.
add_executable(test_state_hiradix_e2e
    test_state_hiradix_e2e.cpp
)
target_link_libraries(test_state_hiradix_e2e PRIVATE udf::core)
udf_configure_test(test_state_hiradix_e2e)
udf_add_test(state_hiradix_e2e test_state_hiradix_e2e)

udf_add_test(vision_vl test_vision_vl)
