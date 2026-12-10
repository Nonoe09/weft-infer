add_executable(udf-profiler
    main.cpp
)

target_link_libraries(udf-profiler
    PRIVATE
        udf::core
        udf::pal
        udf::backends
)

target_compile_features(udf-profiler PRIVATE cxx_std_20)
udf_apply_strict_warnings(udf-profiler)
