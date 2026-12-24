add_library(weft_cli STATIC
    profile_cache.cpp
    cmd_profile.cpp
    cmd_run.cpp
    cmd_serve.cpp
    cmd_bench.cpp
    bench/bench_options.cpp
    bench/bench_http.cpp
    bench/bench_suites.cpp
    net_probe.cpp
    cmd_pp.cpp
    pp/pp_stage.cpp
    pp/pp_stage_wire.cpp
    pp/pp_head_session.cpp
    pp/pp_head_generate.cpp
    pp/pp_head_recover.cpp
    pp/pp_tail_server.cpp
    cmd_recommend.cpp
    serve/json_util.cpp
    serve/http_wire.cpp
    serve/sse_codec.cpp
    serve/protocol_openai.cpp
    serve/text_tool_salvage.cpp
    serve/serve_options.cpp
    serve/server_app.cpp
    serve/model_runtime.cpp
    serve/session_factory.cpp
    serve/context_window.cpp
    serve/load_plan.cpp
    serve/tool_choice.cpp
    serve/model_supervisor.cpp
    serve/calibration.cpp
    serve/cluster_runtime.cpp
    serve/api_tokenize.cpp
    serve/api_cluster.cpp
    serve/http_handler_cluster.cpp
    serve/http_handler.cpp
    serve/telemetry_snapshot.cpp
    serve/stream_pump.cpp
    serve/stream_finalize.cpp
    serve/api_control.cpp
    serve/api_download.cpp
    serve/model_downloader.cpp
    serve/api_openai.cpp
    serve/api_anthropic.cpp
    serve/api_responses.cpp
    serve_system_api.cpp
)

find_package(Threads REQUIRED)
find_package(ZLIB REQUIRED)
target_link_libraries(weft_cli
    PUBLIC
        udf::core
        udf::pal
        udf::backends
        Threads::Threads
        ZLIB::ZLIB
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
