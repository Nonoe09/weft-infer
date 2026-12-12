set(PAL_SOURCES
    src/common/http_server.cpp
    src/common/pal_factory.cpp
    src/common/tcp_transport.cpp
    src/common/async_tcp_transport.cpp
)

if(APPLE)
    list(APPEND PAL_SOURCES
        src/macos/macos_sys_probe.cpp
        src/macos/macos_block_store.cpp
        src/posix/posix_mapped_file.cpp
    )
elseif(WIN32)
    list(APPEND PAL_SOURCES
        src/windows/windows_sys_probe.cpp
        src/windows/windows_iocp_store.cpp
        src/windows/windows_mapped_file.cpp
    )
elseif(UNIX)
    list(APPEND PAL_SOURCES
        src/linux/linux_sys_probe.cpp
        src/linux/linux_io_uring_store.cpp
        src/posix/posix_mapped_file.cpp
    )
endif()

add_library(udf_pal STATIC ${PAL_SOURCES})
add_library(udf::pal ALIAS udf_pal)

target_include_directories(udf_pal
    PUBLIC
        $<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/include>
)

find_package(Threads REQUIRED)
target_link_libraries(udf_pal
    PUBLIC
        udf::core
    PRIVATE
        Threads::Threads
)

if(APPLE)
    find_library(IOKIT_FRAMEWORK IOKit REQUIRED)
    find_library(COREFOUNDATION_FRAMEWORK CoreFoundation REQUIRED)
    target_link_libraries(udf_pal PRIVATE ${IOKIT_FRAMEWORK} ${COREFOUNDATION_FRAMEWORK})
elseif(WIN32)
    target_link_libraries(udf_pal PRIVATE ws2_32)
elseif(UNIX)
    if(NOT UDF_ENABLE_IO_URING STREQUAL "OFF")
        find_path(LIBURING_INCLUDE_DIR NAMES liburing.h)
        find_library(LIBURING_LIBRARY NAMES uring)
        if(LIBURING_INCLUDE_DIR AND LIBURING_LIBRARY)
            target_compile_definitions(udf_pal PRIVATE UDF_HAS_LIBURING=1)
            target_include_directories(udf_pal PRIVATE ${LIBURING_INCLUDE_DIR})
            target_link_libraries(udf_pal PRIVATE ${LIBURING_LIBRARY})
            message(STATUS "  Linux io_uring : enabled (liburing found)")
        elseif(UDF_ENABLE_IO_URING STREQUAL "ON")
            message(FATAL_ERROR "UDF_ENABLE_IO_URING=ON but liburing was not found")
        else()
            message(STATUS "  Linux io_uring : fallback (O_DIRECT async pool; liburing not found)")
        endif()
    endif()
endif()

target_compile_features(udf_pal PUBLIC cxx_std_20)
udf_apply_strict_warnings(udf_pal)
