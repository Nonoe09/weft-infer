add_library(weft_cli STATIC
    profile_cache.cpp
    cmd_profile.cpp
    cmd_run.cpp
    cmd_serve.cpp
    cmd_bench.cpp
    net_probe.cpp
    cmd_pp.cpp
    cmd_recommend.cpp
    serve_system_api.cpp
)

find_package(Threads REQUIRED)
target_link_libraries(weft_cli
    PUBLIC
        udf::core
        udf::pal
        udf::backends
        Threads::Threads
)
target_include_directories(weft_cli
    PUBLIC
        $<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}>
)
target_compile_features(weft_cli PUBLIC cxx_std_20)
udf_apply_strict_warnings(weft_cli)

add_executable(weft
    main.cpp
)
target_link_libraries(weft
    PRIVATE
        weft_cli
)
target_compile_features(weft PRIVATE cxx_std_20)
udf_apply_strict_warnings(weft)
