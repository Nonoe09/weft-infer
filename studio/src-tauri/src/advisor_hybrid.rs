// Dense Hybrid GPU+CPU offload advice: prefix layers stay in VRAM, suffix layers
// stay in host RAM and run on the CPU; only activations cross the bridge.

use crate::advisor::{base_advice, default_efficiency, quant_family, Advice, Hardware};
use crate::catalog::CatalogEntry;

const RUNTIME_OVERHEAD_GB: f64 = 0.25;
const CPU_BW_EFFICIENCY: f64 = 0.35;
const CTX_LADDER: [u32; 7] = [131_072, 65_536, 32_768, 16_384, 8_192, 4_096, 2_048];

pub(crate) fn kv_gb_q8(entry: &CatalogEntry, ctx: u32) -> f64 {
    entry.kv_per_token_q8() as f64 * ctx as f64 / 1e9
}

pub(crate) fn ladder_ctx_q8(room_gb: f64, entry: &CatalogEntry) -> Option<u32> {
    let per = entry.kv_per_token_q8();
    if per == 0 || room_gb <= 0.0 {
        return None;
    }
    let max_tokens = (room_gb * 1e9 / per as f64).floor() as u32;
    let cap = max_tokens.min(entry.recommended_ctx);
    CTX_LADDER
        .iter()
        .copied()
        .find(|step| *step <= cap && *step >= entry.min_ctx)
}

pub(crate) fn ladder_ctx_fp16(room_gb: f64, entry: &CatalogEntry) -> Option<u32> {
    if entry.kv_bytes_per_token == 0 || room_gb <= 0.0 {
        return None;
    }
    let max_tokens = (room_gb * 1e9 / entry.kv_bytes_per_token as f64).floor() as u32;
    let cap = max_tokens.min(entry.recommended_ctx);
    CTX_LADDER
        .iter()
        .copied()
        .find(|step| *step <= cap && *step >= entry.min_ctx)
}

pub(super) fn advise_hybrid(
    hw: &Hardware,
    entry: &CatalogEntry,
    downloaded: bool,
    per_node: f64,
    weights: f64,
) -> Option<Advice> {
    if hw.nodes > 1 || hw.unified || hw.ram_gb <= 0.0 || per_node <= 0.0 {
        return None;
    }
    if weights + RUNTIME_OVERHEAD_GB <= per_node {
        return None;
    }
    let usable_ram = hw.ram_gb as f64 * 0.8;
    if weights + RUNTIME_OVERHEAD_GB > usable_ram {
        return None;
    }
    let quant_fam = quant_family(&entry.quant);
    let calibrated = hw.calibrated && hw.efficiency > 0.02;
    let eff = if calibrated {
        hw.efficiency as f64
    } else {
        default_efficiency(&hw.backend, &quant_fam)
    };
    let bw = if hw.bw_gbps > 0.0 { hw.bw_gbps as f64 } else { 60.0 };
    let cpu_bw = if hw.cpu_bw_gbps > 0.0 { hw.cpu_bw_gbps as f64 } else { 20.0 };
    let floor = entry.context_floor();
    let floor_kv = kv_gb_q8(entry, floor).min(per_node);
    let gpu_cap = (per_node - RUNTIME_OVERHEAD_GB - floor_kv).max(0.0);
    let gpu_w = weights.min(gpu_cap);
    let cpu_w = (weights - gpu_w).max(0.0);
    let gpu_ms = gpu_w / (eff * bw).max(0.1) * 1000.0;
    let cpu_ms = cpu_w / (cpu_bw * CPU_BW_EFFICIENCY).max(0.5) * 1000.0;
    let ctx_room = (per_node - RUNTIME_OVERHEAD_GB - gpu_w).max(0.0);
    let ctx = ladder_ctx_q8(ctx_room, entry).unwrap_or(floor).max(floor).min(entry.recommended_ctx);
    let mut out = base_advice(entry, hw, downloaded, "hybrid");
    out.kv_mode = "hybrid".into();
    out.max_seq_len = ctx;
    out.recommended_ctx = ctx;
    out.memory_gb = weights as f32;
    out.headroom_gb = (usable_ram - weights - RUNTIME_OVERHEAD_GB).max(0.0) as f32;
    out.tok_per_s = (1000.0 / (gpu_ms + cpu_ms).max(0.05)) as f32;
    out.pooled_kv_tokens = ctx as u64;
    out.context_floor = floor;
    out.ram_kv_mb = 0;
    out.disk_kv_mb = 0;
    out.note = format!(
        "hybrid GPU+CPU offload: {:.1} GB layers in VRAM + {:.1} GB layers in host RAM",
        gpu_w, cpu_w
    );
    Some(out)
}

/// GGUF MoE hot/cold expert advice: shared layers, attention and hot expert slots
/// stay in VRAM; cold experts run on host CPU through the AVX2 Q8 kernels.
pub(super) fn advise_moe(
    hw: &Hardware,
    entry: &CatalogEntry,
    downloaded: bool,
    per_node: f64,
    weights: f64,
) -> Option<Advice> {
    if hw.nodes > 1 || hw.unified || hw.ram_gb <= 0.0 || per_node <= 0.0 {
        return None;
    }
    let active = entry.active_size_gb.max(0.1) as f64;
    if weights + RUNTIME_OVERHEAD_GB <= per_node {
        return None;
    }
    let usable_ram = hw.ram_gb as f64 * 0.8;
    if weights + RUNTIME_OVERHEAD_GB > usable_ram {
        return None;
    }
    if active + RUNTIME_OVERHEAD_GB > per_node {
        return None;
    }
    let quant_fam = quant_family(&entry.quant);
    let calibrated = hw.calibrated && hw.efficiency > 0.02;
    let eff = if calibrated {
        hw.efficiency as f64
    } else {
        default_efficiency(&hw.backend, &quant_fam)
    };
    let bw = if hw.bw_gbps > 0.0 { hw.bw_gbps as f64 } else { 60.0 };
    let cpu_bw = if hw.cpu_bw_gbps > 0.0 { hw.cpu_bw_gbps as f64 } else { 20.0 };
    let floor = entry.context_floor();
    // Match the C++ loader's context-first MoE pool for fine-grained MoE (active
    // weights below 25% of the model, e.g. Qwen3-30B-A3B): five concurrent sequence
    // slots (max_concurrency=4 + engine spare) of Q8_0 KV plus an 8% shared-layer /
    // scratch reserve, using the same 256 MiB live-VRAM guard and raw device budget.
    // The recommendation stays within the GGUF planner's actual hot-slot capacity and
    // is honored exactly by /v1/models/load. Coarse MoE keeps the one-slot estimate.
    const GIB_BYTES: f64 = 1024.0 * 1024.0 * 1024.0;
    const VRAM_GUARD_BYTES: f64 = 256.0 * 1024.0 * 1024.0;
    const MOE_CONTEXT_SEQS: f64 = 5.0;
    const MOE_SHARED_RESERVE_PCT: f64 = 8.0;
    let fine_grained_moe = active * 4.0 < weights.max(0.1);
    let r_hot = if fine_grained_moe {
        let budget_bytes = hw.vram_gb as f64 * GIB_BYTES;
        let weights_bytes = weights * 1e9;
        let kv_pool_bytes = entry.kv_per_token_q8() as f64 * floor as f64 * MOE_CONTEXT_SEQS;
        let shared_reserve = weights_bytes * MOE_SHARED_RESERVE_PCT / 100.0;
        let gpu_cap = (budget_bytes - VRAM_GUARD_BYTES - kv_pool_bytes - shared_reserve).max(0.0);
        (gpu_cap / weights_bytes.max(1.0)).clamp(0.0, 1.0)
    } else {
        let floor_kv = kv_gb_q8(entry, floor).min(per_node);
        let gpu_cap = (per_node - RUNTIME_OVERHEAD_GB - floor_kv).max(0.0);
        (gpu_cap / weights.max(0.1)).clamp(0.0, 1.0)
    };
    let hot_gb = active * r_hot;
    let cold_gb = active * (1.0 - r_hot);
    let hot_ms = hot_gb / (eff * bw).max(0.1) * 1000.0;
    let cold_ms = cold_gb / (cpu_bw * 0.65).max(0.5) * 1000.0;
    let mut out = base_advice(entry, hw, downloaded, "hybrid");
    out.kv_mode = "hybrid".into();
    out.max_seq_len = floor;
    out.recommended_ctx = floor;
    out.memory_gb = weights as f32;
    out.headroom_gb = (usable_ram - weights - RUNTIME_OVERHEAD_GB).max(0.0) as f32;
    out.tok_per_s = (1000.0 / (hot_ms + cold_ms).max(0.05)) as f32;
    out.context_floor = floor;
    out.hot_experts = (r_hot * entry.moe_experts_total as f64) as u32;
    out.pooled_kv_tokens = floor as u64;
    out.ram_kv_mb = 0;
    out.disk_kv_mb = 0;
    out.note = format!(
        "MoE hybrid: {:.0}% of active experts hot in VRAM, cold experts on CPU ({} hot slots)",
        r_hot * 100.0,
        out.hot_experts
    );
    Some(out)
}

/// Hardware of the machine running the studio.
pub fn local_hardware() -> Hardware {
    let ram_gb = detect_ram_gb();
    let unified = cfg!(target_os = "macos");
    let vram = if unified { ram_gb * 0.7 } else { 0.0 };
    Hardware {
        scope: "local_machine".into(),
        label: format!("{} · {:.0} GB RAM", platform_label(), ram_gb),
        vram_gb: vram as f32, total_vram_gb: vram as f32,
        ram_gb: ram_gb as f32, nodes: 1, unified,
        bw_gbps: if unified { 60.0 } else { 0.0 },
        backend: if unified { "metal".into() } else { "cpu".into() },
        cpu_bw_gbps: 0.0, calibrated: false, efficiency: 0.0,
        disk_free_bytes: 0, disk_cache_budget_bytes: 0,
    }
}

fn platform_label() -> &'static str {
    if cfg!(target_os = "macos") { "This Mac" }
    else if cfg!(target_os = "windows") { "This PC" }
    else { "This machine" }
}

fn detect_ram_gb() -> f64 {
    #[cfg(target_os = "macos")]
    {
        if let Ok(out) = std::process::Command::new("sysctl").args(["-n", "hw.memsize"]).output() {
            if let Ok(text) = String::from_utf8(out.stdout) {
                if let Ok(bytes) = text.trim().parse::<u64>() {
                    return bytes as f64 / 1e9;
                }
            }
        }
    }
    #[cfg(target_os = "linux")]
    {
        if let Ok(text) = std::fs::read_to_string("/proc/meminfo") {
            for line in text.lines() {
                if let Some(rest) = line.strip_prefix("MemTotal:") {
                    if let Some(kb) = rest.split_whitespace().next().and_then(|v| v.parse::<f64>().ok()) {
                        return kb / 1e6;
                    }
                }
            }
        }
    }
    let _ = cfg!(target_os = "windows");
    0.0
}
