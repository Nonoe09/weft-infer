#!/usr/bin/env python3
"""Build undifine on macOS without CMake.

This host has no `cmake`, so this script mirrors the repository's CMakeLists.txt exactly:
the same sources, include roots, defines and strict warning set, with every object and
binary flattened into `build/m4b` (the same directory layout the CMake build uses, where
runtime outputs land in the build root).

    python3 scripts/build_m4b.py            # build everything
    python3 scripts/build_m4b.py --tests    # tests only (implies the libraries)
    python3 scripts/build_m4b.py -j 8
"""

from __future__ import annotations

import argparse
import concurrent.futures
import os
import pathlib
import subprocess
import sys

ROOT = pathlib.Path(__file__).resolve().parent.parent
OUT = ROOT / "build" / "m4b"
CXX = os.environ.get("CXX", "clang++")

CORE_SOURCES = [
    "src/speculative.cpp",
    "src/cluster_protocol.cpp",
    "src/stage_executor.cpp",
    "src/stage_contract_io.cpp",
    "src/activation_codec.cpp",
    "src/pp_ledger.cpp",
    "src/pp_negotiation.cpp",
    "src/pp_recovery.cpp",
    "src/forward_graph.cpp",
    "src/execution_spec.cpp",
    "src/hetero_planner.cpp",
    "src/hf_model_loader.cpp",
    "src/json_writer.cpp",
    "src/json_canonical.cpp",
    "src/kv_tier_manager.cpp",
    "src/kv_q8.cpp",
    "src/paged_kv_layout.cpp",
    "src/profile_schema.cpp",
    "src/radix_cache.cpp",
    "src/recurrent_state.cpp",
    "src/rope.cpp",
    "src/reasoning_stream.cpp",
    "src/tool_call_stream.cpp",
    "src/tool_wait_policy.cpp",
    "src/fidelity.cpp",
    "src/chat_template.cpp",
    "src/model_advisor.cpp",
    "src/multi_gpu_planner.cpp",
    "src/multi_gpu_topology.cpp",
    "src/roofline.cpp",
    "src/safetensors.cpp",
    "src/sampler.cpp",
    "src/scheduler.cpp",
    "src/scratchpad.cpp",
    "src/tokenizer.cpp",
    "src/vram_arena.cpp",
    "src/gguf.cpp",
    "src/gguf_values.cpp",
    "src/gguf_names.cpp",
    "src/gguf_quant.cpp",
    "src/gguf_model.cpp",
    "src/vision_stb.cpp",
    "src/vision_preprocess.cpp",
    "src/vision_gguf.cpp",
    "src/vision_layout.cpp",
    "src/vision_encoder.cpp",
]

PAL_SOURCES = [
    "src/common/http_server.cpp",
    "src/common/pal_factory.cpp",
    "src/common/tcp_transport.cpp",
    "src/common/async_tcp_transport.cpp",
    "src/macos/macos_sys_probe.cpp",
    "src/macos/macos_block_store.cpp",
    "src/posix/posix_mapped_file.cpp",
]

BACKEND_SOURCES = [
    "src/common/backend_registry.cpp",
    "src/cpu/cpu_backend.cpp",
    "src/cpu/cpu_execution_session.cpp",
    "src/cpu/cpu_gguf_weights.cpp",
    "src/cpu/cpu_vision_runtime.cpp",
    "src/common/vision_runtime_stub.cpp",
    "src/vulkan/vulkan_backend.cpp",
    "src/metal/metal_backend.mm",
    "src/metal/metal_execution_session.mm",
    "src/metal/metal_vision.mm",
]

WEFT_CLI_SOURCES = [
    "profile_cache.cpp",
    "cmd_profile.cpp",
    "cmd_run.cpp",
    "cmd_serve.cpp",
    "cmd_bench.cpp",
    "bench/bench_options.cpp",
    "bench/bench_http.cpp",
    "bench/bench_suites.cpp",
    "net_probe.cpp",
    "cmd_pp.cpp",
    "pp/pp_stage.cpp",
    "pp/pp_stage_wire.cpp",
    "pp/pp_head_session.cpp",
    "pp/pp_head_generate.cpp",
    "pp/pp_head_recover.cpp",
    "pp/pp_tail_server.cpp",
    "cmd_recommend.cpp",
    "serve/json_util.cpp",
    "serve/http_wire.cpp",
    "serve/sse_codec.cpp",
    "serve/protocol_openai.cpp",
    "serve/text_tool_salvage.cpp",
    "serve/serve_options.cpp",
    "serve/server_app.cpp",
    "serve/model_runtime.cpp",
    "serve/session_factory.cpp",
    "serve/context_window.cpp",
    "serve/load_plan.cpp",
    "serve/tool_choice.cpp",
    "serve/model_supervisor.cpp",
    "serve/calibration.cpp",
    "serve/cluster_runtime.cpp",
    "serve/api_tokenize.cpp",
    "serve/api_cluster.cpp",
    "serve/http_handler_cluster.cpp",
    "serve/http_handler.cpp",
    "serve/telemetry_snapshot.cpp",
    "serve/stream_pump.cpp",
    "serve/stream_finalize.cpp",
    "serve/api_control.cpp",
    "serve/api_download.cpp",
    "serve/model_downloader.cpp",
    "serve/api_openai.cpp",
    "serve/api_anthropic.cpp",
    "serve/api_responses.cpp",
    "serve_system_api.cpp",
]

TESTS = [
    "test_core_schema_roofline",
    "test_pal_and_cpu_probe",
    "test_mvp_engine",
    "test_hf_loader_and_tokenizer",
    "test_metal_execution",
    "test_metal_gdn",
    "test_cuda_execution",
    "test_vram_arena",
    "test_multi_gpu_planner",
    "test_hetero_dual_track",
    "test_kv_tiering",
    "test_serve_and_radix",
    "test_speculative_decoding",
    "test_platform_contract",
    "test_serve_ui_and_system_api",
    "test_model_advisor_and_templates",
    "test_pp_fault_recovery",
    "test_cluster_transport",
    "test_pp_stage_execution",
    "test_serve_control_and_protocols",
    "test_serve_cluster_pp",
    "test_gguf_core_and_cpu",
    "test_gguf_gpu_and_serve",
    "test_vision_vl",
    "test_split_gguf",
    "test_kv_k8v4",
    "test_kv_q4_0",
    "test_sub4_quant",
    "test_thinking_budget",
    "test_execution_spec",
    "test_bench",
    "test_state_hiradix",
    "test_gated_deltanet_cpu",
    "test_state_hiradix_e2e",
]

# Tests that link the CLI library (the serve control plane lives there).
CLI_TESTS = {
    "test_serve_ui_and_system_api",
    "test_serve_control_and_protocols",
    "test_serve_cluster_pp",
    "test_gguf_gpu_and_serve",
    "test_vision_vl",
    "test_thinking_budget",
    "test_bench",
}

INCLUDES = [
    "-I" + str(ROOT / "core" / "include"),
    "-isystem", str(ROOT / "core" / "third_party"),
    "-I" + str(ROOT / "pal" / "include"),
    "-I" + str(ROOT / "backends" / "include"),
    "-I" + str(ROOT / "apps" / "weft"),
]

STRICT = ["-Wall", "-Wextra", "-Wpedantic", "-Werror"]
CXXFLAGS = ["-std=c++20", "-O2", "-DNDEBUG", *STRICT, *INCLUDES]
FRAMEWORKS = ["-framework", "Metal", "-framework", "Foundation", "-framework", "IOKit",
              "-framework", "CoreFoundation"]


def obj_name(source: pathlib.Path) -> str:
    rel = source.relative_to(ROOT).as_posix()
    return rel.replace("/", "_").replace(".", "_") + ".o"


def dep_file(target: pathlib.Path) -> pathlib.Path:
    return target.with_suffix(target.suffix + ".d")


def newest_dependency(target: pathlib.Path) -> float:
    """Newest mtime among every header/source the object actually included.

    `-MMD` emits one makefile rule per object listing the transitive include set, so
    editing any public header invalidates exactly the objects that consumed it. Without
    this, a layout change in a shared `.hpp` left stale objects behind and the linked
    binary disagreed about struct sizes (SIGBUS or `mutex lock failed` at runtime).
    """
    path = dep_file(target)
    try:
        text = path.read_text()
    except FileNotFoundError:
        return 0.0
    newest = 0.0
    # `-MMD` writes the object rule plus one empty phony rule per header, so walk
    # every rule and ignore the left-hand targets (they end with ':') instead of
    # treating the whole file as a single dependency list.
    for line in text.replace("\\\n", " ").splitlines():
        if ":" not in line:
            continue
        _left, right = line.split(":", 1)
        for token in right.split():
            if not token or token.endswith(":"):
                continue
            try:
                newest = max(newest, pathlib.Path(token).stat().st_mtime)
            except FileNotFoundError:
                # A removed header must force a rebuild, not a silent skip.
                return float("inf")
    return newest


def is_current(source: pathlib.Path, target: pathlib.Path) -> bool:
    if not target.exists():
        return False
    built = target.stat().st_mtime
    if built < source.stat().st_mtime:
        return False
    deps = newest_dependency(target)
    if deps == float("inf"):
        return False
    return built >= deps


def compile_one(source: pathlib.Path, extra: list[str]) -> pathlib.Path:
    target = OUT / obj_name(source)
    if is_current(source, target):
        return target
    cmd = [CXX, *CXXFLAGS, *extra, "-MMD", "-MF", str(dep_file(target)),
           "-c", str(source), "-o", str(target)]
    result = subprocess.run(cmd, capture_output=True, text=True)
    if result.returncode != 0:
        raise SystemExit(f"compile failed: {source}\n{result.stderr}")
    if result.stderr.strip():
        raise SystemExit(f"warning treated as error in {source}:\n{result.stderr}")
    return target


def link(name: str, objects: list[pathlib.Path]) -> None:
    target = OUT / name
    cmd = [CXX, "-std=c++20", "-O2", *STRICT, "-o", str(target), *map(str, objects),
           *FRAMEWORKS, "-lz"]
    result = subprocess.run(cmd, capture_output=True, text=True)
    if result.returncode != 0:
        raise SystemExit(f"link failed: {name}\n{result.stderr}")
    if result.stderr.strip():
        raise SystemExit(f"linker warning in {name}:\n{result.stderr}")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("-j", "--jobs", type=int, default=os.cpu_count() or 4)
    parser.add_argument("--tests", action="store_true", help="build test binaries only")
    args = parser.parse_args()

    OUT.mkdir(parents=True, exist_ok=True)

    core = [ROOT / "core" / s for s in CORE_SOURCES]
    pal = [ROOT / "pal" / s for s in PAL_SOURCES]
    backends = [ROOT / "backends" / s for s in BACKEND_SOURCES]
    cli = [ROOT / "apps" / "weft" / s for s in WEFT_CLI_SOURCES]
    mains = [ROOT / "apps" / "weft" / "main.cpp", ROOT / "apps" / "profiler" / "main.cpp",
             ROOT / "apps" / "run" / "main.cpp"]
    tests = [
        (ROOT / "tests" / (name + ".mm")) if (ROOT / "tests" / (name + ".mm")).exists()
        else (ROOT / "tests" / (name + ".cpp"))
        for name in TESTS
    ]

    jobs: list[tuple[pathlib.Path, list[str]]] = []
    for source in [*core, *pal, *mains]:
        jobs.append((source, []))
    for source in backends:
        # CMake sets UDF_HAS_METAL on the whole udf_backends target, not just the .mm
        # files: backend_registry.cpp picks the real Metal factory only under the define.
        extra = ["-DUDF_HAS_METAL=1"]
        if source.suffix == ".mm":
            extra.append("-fobjc-arc")
        jobs.append((source, extra))
    for source in cli:
        jobs.append((source, []))
    if not args.tests:
        for source in tests:
            # CMake's udf_configure_test adds -UNDEBUG so assertions stay active; without
            # it -DNDEBUG strips every assert and -Werror flags their operands as unused.
            extra = ["-UNDEBUG"]
            if source.suffix == ".mm":
                extra.append("-fobjc-arc")
            if source.stem in {"test_core_schema_roofline", "test_serve_ui_and_system_api"}:
                extra.append("-DUDF_SOURCE_DIR=\"%s\"" % ROOT)
            jobs.append((source, extra))

    # Headers are not tracked, so an object older than any header triggers a full rebuild
    # only when the embed step rewrites weft_ui_embedded.hpp (checked below).
    embedded = ROOT / "apps" / "weft" / "ui" / "weft_ui_embedded.hpp"
    epath = OUT / obj_name(ROOT / "apps" / "weft" / "serve_system_api.cpp")
    if embedded.exists() and epath.exists() and epath.stat().st_mtime < embedded.stat().st_mtime:
        epath.unlink()

    objects: dict[pathlib.Path, pathlib.Path] = {}
    with concurrent.futures.ThreadPoolExecutor(max_workers=args.jobs) as pool:
        futures = {pool.submit(compile_one, src, extra): src for src, extra in jobs}
        for future in concurrent.futures.as_completed(futures):
            source = futures[future]
            objects[source] = future.result()
            print(f"  cc {source.relative_to(ROOT)}", flush=True)

    libs = [objects[s] for s in [*core, *pal, *backends]]
    cli_objects = [objects[s] for s in cli]

    if not args.tests:
        print("link weft / udf-profiler / udf-run", flush=True)
        link("weft", [*libs, *cli_objects, objects[ROOT / "apps" / "weft" / "main.cpp"]])
        link("udf-profiler",
             [*libs, *cli_objects, objects[ROOT / "apps" / "profiler" / "main.cpp"]])
        link("udf-run", [*libs, *cli_objects, objects[ROOT / "apps" / "run" / "main.cpp"]])

    for name in TESTS:
        source = ROOT / "tests" / (name + ".mm")
        if source not in objects:
            source = ROOT / "tests" / (name + ".cpp")
        if source not in objects:
            continue
        extra = cli_objects if name in CLI_TESTS else []
        print(f"link {name}", flush=True)
        link(name, [*libs, *extra, objects[source]])

    print("build/m4b ready", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
