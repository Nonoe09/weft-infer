#pragma once

namespace weft {

/// Single source of truth for the engine / server version reported by
/// `weft --version`, `/health` and `/v1/system/telemetry`.
inline constexpr char kWefVersion[] = "0.1.1";

}  // namespace weft
