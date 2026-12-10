#include "udf/pal/async_block_store.hpp"
#include "udf/pal/sys_probe.hpp"

namespace udf::pal {

std::unique_ptr<ISysProbe> create_macos_sys_probe();
std::unique_ptr<ISysProbe> create_linux_sys_probe();
std::unique_ptr<ISysProbe> create_windows_sys_probe();

std::unique_ptr<IAsyncBlockStore> create_macos_block_store();
std::unique_ptr<IAsyncBlockStore> create_linux_block_store();
std::unique_ptr<IAsyncBlockStore> create_windows_block_store();

std::unique_ptr<ISysProbe> create_sys_probe() {
#if defined(__APPLE__)
    return create_macos_sys_probe();
#elif defined(_WIN32)
    return create_windows_sys_probe();
#elif defined(__linux__)
    return create_linux_sys_probe();
#else
    return nullptr;
#endif
}

std::unique_ptr<IAsyncBlockStore> create_async_block_store() {
#if defined(__APPLE__)
    return create_macos_block_store();
#elif defined(_WIN32)
    return create_windows_block_store();
#elif defined(__linux__)
    return create_linux_block_store();
#else
    return nullptr;
#endif
}

} // namespace udf::pal
