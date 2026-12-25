add_library(udf_core STATIC
    src/speculative.cpp
    src/cluster_protocol.cpp
    src/stage_executor.cpp
    src/stage_contract_io.cpp
    src/activation_codec.cpp
    src/pp_ledger.cpp
    src/pp_negotiation.cpp
    src/pp_recovery.cpp
    src/forward_graph.cpp
    src/execution_spec.cpp
    src/hetero_planner.cpp
    src/hf_model_loader.cpp
    src/json_writer.cpp
    src/json_canonical.cpp
    src/kv_tier_manager.cpp
    src/kv_q8.cpp
    src/paged_kv_layout.cpp
    src/profile_schema.cpp
    src/radix_cache.cpp
    src/recurrent_state.cpp
    src/rope.cpp
    src/reasoning_stream.cpp
    src/tool_call_stream.cpp
    src/tool_wait_policy.cpp
    src/fidelity.cpp
    src/chat_template.cpp
    src/model_advisor.cpp
    src/multi_gpu_planner.cpp
    src/multi_gpu_topology.cpp
    src/roofline.cpp
    src/safetensors.cpp
    src/sampler.cpp
    src/scheduler.cpp
    src/scratchpad.cpp
    src/tokenizer.cpp
    src/vram_arena.cpp
    src/gguf.cpp
    src/gguf_values.cpp
    src/gguf_names.cpp
    src/gguf_quant.cpp
    src/gguf_model.cpp
    src/vision_stb.cpp
    src/vision_preprocess.cpp
    src/vision_gguf.cpp
    src/vision_layout.cpp
    src/vision_encoder.cpp
)

add_library(udf::core ALIAS udf_core)

target_include_directories(udf_core
    PUBLIC
        $<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/include>
)
target_include_directories(udf_core SYSTEM PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/third_party)

target_compile_features(udf_core PUBLIC cxx_std_20)
udf_apply_strict_warnings(udf_core)
