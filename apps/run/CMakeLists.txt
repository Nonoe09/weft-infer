add_executable(udf-run
    main.cpp
)

target_link_libraries(udf-run
    PRIVATE
        udf::core
        udf::pal
        udf::backends
)

target_compile_features(udf-run PRIVATE cxx_std_20)
udf_apply_strict_warnings(udf-run)
