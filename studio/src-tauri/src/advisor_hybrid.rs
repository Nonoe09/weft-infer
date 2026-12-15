// Dense Hybrid GPU+CPU offload advice: prefix layers stay in VRAM, suffix layers
// stay in host RAM and run on the CPU; only activations cross the bridge.

use crate::advisor::{base_advice, default_efficiency, kv_gb, ladder_ctx, quant_family, Advice, Hardware};
use crate::catalog::CatalogEntry;

const RUNTIME_OVERHEAD_GB: f64 = 0.25;
const CPU_BW_EFFICIENCY: f64 = 0.35;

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
    let min_kv = kv_gb(entry, entry.min_ctx).min(per_node);
    let gpu_cap = (per_node - RUNTIME_OVERHEAD_GB - min_kv).max(0.0);
    let gpu_w = weights.min(gpu_cap);
    let cpu_w = (weights - gpu_w).max(0.0);
    let gpu_ms = gpu_w / (eff * bw).max(0.1) * 1000.0;
    let cpu_ms = cpu_w / (cpu_bw * CPU_BW_EFFICIENCY).max(0.5) * 1000.0;
    let ctx_room = (per_node - RUNTIME_OVERHEAD_GB - gpu_w).max(0.0);
    let ctx = ladder_ctx(ctx_room, entry).unwrap_or(entry.min_ctx);
    let mut out = base_advice(entry, hw, downloaded, "hybrid");
    out.kv_mode = "hybrid".into();
    out.max_seq_len = ctx;
    out.recommended_ctx = ctx;
    out.memory_gb = weights as f32;
    out.headroom_gb = (usable_ram - weights - RUNTIME_OVERHEAD_GB).max(0.0) as f32;
    out.tok_per_s = (1000.0 / (gpu_ms + cpu_ms).max(0.05)) as f32;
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
    let min_kv = kv_gb(entry, entry.min_ctx).min(per_node);
    let gpu_cap = (per_node - RUNTIME_OVERHEAD_GB - min_kv).max(0.0);
    let r_hot = (gpu_cap / weights.max(0.1)).clamp(0.0, 1.0);
    let hot_gb = active * r_hot;
    let cold_gb = active * (1.0 - r_hot);
    let hot_ms = hot_gb / (eff * bw).max(0.1) * 1000.0;
    let cold_ms = cold_gb / (cpu_bw * 0.65).max(0.5) * 1000.0;
    let ctx_room = (per_node - RUNTIME_OVERHEAD_GB - active).max(0.0);
    let ctx = ladder_ctx(ctx_room, entry).unwrap_or(entry.min_ctx);
    let mut out = base_advice(entry, hw, downloaded, "hybrid");
    out.kv_mode = "hybrid".into();
    out.max_seq_len = ctx;
    out.recommended_ctx = ctx;
    out.memory_gb = weights as f32;
    out.headroom_gb = (usable_ram - weights - RUNTIME_OVERHEAD_GB).max(0.0) as f32;
    out.tok_per_s = (1000.0 / (hot_ms + cold_ms).max(0.05)) as f32;
    out.note = format!(
        "MoE hybrid: {:.0}% of active experts hot in VRAM, cold experts on CPU ({} hot slots)",
        r_hot * 100.0,
        entry.id
    );
    Some(out)
}
