add_executable(test_core_schema_roofline
    test_core_schema_roofline.cpp
)
target_link_libraries(test_core_schema_roofline PRIVATE udf::core)
target_compile_definitions(test_core_schema_roofline PRIVATE UDF_SOURCE_DIR="${CMAKE_SOURCE_DIR}")
target_compile_features(test_core_schema_roofline PRIVATE cxx_std_20)
udf_apply_strict_warnings(test_core_schema_roofline)
add_test(NAME core_schema_roofline COMMAND test_core_schema_roofline)

add_executable(test_pal_and_cpu_probe
    test_pal_and_cpu_probe.cpp
)
target_link_libraries(test_pal_and_cpu_probe PRIVATE udf::core udf::pal udf::backends)
target_compile_features(test_pal_and_cpu_probe PRIVATE cxx_std_20)
udf_apply_strict_warnings(test_pal_and_cpu_probe)
add_test(NAME pal_and_cpu_probe COMMAND test_pal_and_cpu_probe)

add_executable(test_mvp_engine
    test_mvp_engine.cpp
)
target_link_libraries(test_mvp_engine PRIVATE udf::core udf::pal udf::backends)
target_compile_features(test_mvp_engine PRIVATE cxx_std_20)
udf_apply_strict_warnings(test_mvp_engine)
add_test(NAME mvp_engine COMMAND test_mvp_engine)

add_executable(test_hf_loader_and_tokenizer
    test_hf_loader_and_tokenizer.cpp
)
target_link_libraries(test_hf_loader_and_tokenizer PRIVATE udf::core udf::pal udf::backends)
target_compile_features(test_hf_loader_and_tokenizer PRIVATE cxx_std_20)
udf_apply_strict_warnings(test_hf_loader_and_tokenizer)
add_test(NAME hf_loader_and_tokenizer COMMAND test_hf_loader_and_tokenizer)

add_executable(test_metal_execution
    test_metal_execution.cpp
)
target_link_libraries(test_metal_execution PRIVATE udf::core udf::pal udf::backends)
target_compile_features(test_metal_execution PRIVATE cxx_std_20)
udf_apply_strict_warnings(test_metal_execution)
add_test(NAME metal_execution COMMAND test_metal_execution)

add_executable(test_cuda_execution
    test_cuda_execution.cpp
)
target_link_libraries(test_cuda_execution PRIVATE udf::core udf::pal udf::backends ${CMAKE_DL_LIBS})
target_compile_features(test_cuda_execution PRIVATE cxx_std_20)
udf_apply_strict_warnings(test_cuda_execution)
add_test(NAME cuda_execution COMMAND test_cuda_execution)
