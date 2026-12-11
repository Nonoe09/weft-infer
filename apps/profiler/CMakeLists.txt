add_executable(udf-profiler
    main.cpp
)

target_link_libraries(udf-profiler
    PRIVATE
        weft_cli
)

target_compile_features(udf-profiler PRIVATE cxx_std_20)
udf_apply_strict_warnings(udf-profiler)
