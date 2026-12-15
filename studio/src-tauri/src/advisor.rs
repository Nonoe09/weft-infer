// Hardware advice: for each catalog entry, decide whether the current target can run it,
// the safest recommended context window, calibrated decode speed, and the five task-scene
// picks that replace the old fastest/strongest heuristics.

use serde::{Deserialize, Serialize};
use serde_json::Value;

use crate::catalog::CatalogEntry;
/// Fraction of the budget we are willing to spend on weights + KV.
const HEADROOM: f64 = 0.92;
/// Runtime/activation headroom reserved before KV is sized.
const RUNTIME_OVERHEAD_GB: f64 = 0.25;
const MIN_TIER0_BLOCKS: u32 = 32;
const KV_BLOCK_TOKENS: f64 = 16.0;
const CTX_LADDER: [u32; 7] = [131_072, 65_536, 32_768, 16_384, 8_192, 4_096, 2_048];
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct Hardware {
    pub scope: String,
    pub label: String,
    pub vram_gb: f32,
    pub total_vram_gb: f32,
    pub ram_gb: f32,
    pub nodes: u32,
    pub unified: bool,
    #[serde(default)]
    pub bw_gbps: f32,
    #[serde(default)]
    pub backend: String,
    #[serde(default)]
    pub cpu_bw_gbps: f32,
    #[serde(default)]
    pub calibrated: bool,
    #[serde(default)]
    pub efficiency: f32,
}
impl Hardware {
    pub fn budget_per_node(&self) -> f64 {
        self.vram_gb as f64 * HEADROOM
    }

    pub fn budget_total(&self) -> f64 {
        self.total_vram_gb.max(self.vram_gb) as f64 * HEADROOM
    }
}

#[derive(Clone, Debug, Serialize)]
pub struct Advice {
    pub id: String,
    pub name: String,
    pub family: String,
    pub params_b: f32,
    pub quant: String,
    pub size_gb: f32,
    pub tags: Vec<String>,
    pub hf_repo: String,
    pub filename: String,
    pub sha256: String,
    pub downloaded: bool,
    /// recommended | tiered_kv | multi_node_pp | insufficient
    pub fit: String,
    pub max_seq_len: u32,
    pub recommended_ctx: u32,
    pub kv_mode: String,
    pub tiered_kv: bool,
    pub tier0_blocks: u32,
    pub pp_splits: Vec<u32>,
    pub temperature: f32,
    pub top_p: f32,
    pub headroom_gb: f32,
    pub memory_gb: f32,
    pub note: String,
    pub capabilities: Vec<String>,
    pub tok_per_s: f32,
    pub calibrated: bool,
    pub needs_mmproj: bool,
    pub mmproj_filename: String,
}

pub use crate::advisor_scenes::{select_scenes, SceneAdvice};

pub(crate) fn kv_gb(entry: &CatalogEntry, ctx: u32) -> f64 {
    entry.kv_bytes_per_token as f64 * ctx as f64 / 1e9
}

pub(crate) fn weights_gb(entry: &CatalogEntry) -> f64 {
    entry.size_gb as f64
        + if entry.vision { entry.mmproj_size_gb.max(0.0) as f64 } else { 0.0 }
}

pub fn quant_family(quant: &str) -> String {
    let low = quant.to_lowercase();
    if low.contains("q4_k") || low.contains("q4k") {
        "q4_k".into()
    } else if low.contains("q8_0") || low.contains("q80") {
        "q8_0".into()
    } else if low.contains("q6_k") {
        "q6_k".into()
    } else if low.contains("q5_k") {
        "q5_k".into()
    } else {
        "other".into()
    }
}

/// Conservative default bandwidth efficiency; never the 100% theoretical ceiling.
pub fn default_efficiency(backend: &str, quant_family: &str) -> f64 {
    let q4 = quant_family == "q4_k";
    match backend {
        "cuda" => if q4 { 0.60 } else { 0.62 },
        "metal" => if q4 { 0.55 } else { 0.58 },
        "cpu" => 0.50,
        _ => 0.55,
    }
}

pub(crate) fn ladder_ctx(room_gb: f64, entry: &CatalogEntry) -> Option<u32> {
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

fn sampling(entry: &CatalogEntry) -> (f32, f32) {
    let base = &entry.default_sampling;
    if entry.is_coding() {
        (base.temperature.min(0.3), base.top_p.max(0.9))
    } else {
        (base.temperature, base.top_p)
    }
}

pub(crate) fn base_advice(entry: &CatalogEntry, hw: &Hardware, downloaded: bool, fit: &str) -> Advice {
    let (temperature, top_p) = sampling(entry);
    let quant_family = quant_family(&entry.quant);
    let calibrated = hw.calibrated && hw.efficiency > 0.02;
    let efficiency = if calibrated {
        hw.efficiency as f64
    } else {
        default_efficiency(&hw.backend, &quant_family)
    };
    let bw = if hw.bw_gbps > 0.0 { hw.bw_gbps as f64 } else { 60.0 };
    let tok_per_s = (efficiency * bw / entry.size_gb.max(0.1) as f64) as f32;
    Advice {
        id: entry.id.clone(),
        name: entry.name.clone(),
        family: entry.family.clone(),
        params_b: entry.params_b,
        quant: entry.quant.clone(),
        size_gb: entry.size_gb,
        tags: entry.tags.clone(),
        hf_repo: entry.hf_repo.clone(),
        filename: entry.filename.clone(),
        sha256: entry.sha256.clone(),
        downloaded,
        fit: fit.to_string(),
        max_seq_len: entry.recommended_ctx,
        recommended_ctx: entry.recommended_ctx,
        kv_mode: "resident".into(),
        tiered_kv: false,
        tier0_blocks: 0,
        pp_splits: Vec::new(),
        temperature,
        top_p,
        headroom_gb: 0.0,
        memory_gb: 0.0,
        note: String::new(),
        capabilities: entry.capabilities.clone(),
        tok_per_s,
        calibrated,
        needs_mmproj: entry.vision && !entry.mmproj_filename.trim().is_empty(),
        mmproj_filename: entry.mmproj_filename.clone(),
    }
}

/// Decide one model against one hardware target. Pure function.
pub fn advise(hw: &Hardware, entry: &CatalogEntry, downloaded: bool) -> Advice {
    let per_node = hw.budget_per_node();
    let weights = weights_gb(entry);
    if per_node <= 0.0 {
        let mut out = base_advice(entry, hw, downloaded, "insufficient");
        out.kv_mode = "cluster".into();
        out.max_seq_len = 0;
        out.recommended_ctx = 0;
        out.note = "hardware unknown: pick a profile or configure a models directory".into();
        return out;
    }

    let room = per_node - weights - RUNTIME_OVERHEAD_GB;
    if room >= 0.0 {
        if let Some(ctx) = ladder_ctx(room, entry) {
            let mut out = base_advice(entry, hw, downloaded, "recommended");
            out.max_seq_len = ctx; out.recommended_ctx = ctx;
            out.headroom_gb = (room - kv_gb(entry, ctx)).max(0.0) as f32;
            out.memory_gb = (weights + kv_gb(entry, ctx)) as f32;
            return out;
        }
    }

    // Tiered KV keeps roughly half the KV window pinned in VRAM and spills the rest.
    // Multi-node targets skip reduced-context tiering so a cluster split can still win.
    if room >= 0.0 && (hw.nodes <= 1 || room * 2.0 >= kv_gb(entry, entry.recommended_ctx)) {
        let half_room = room;
        let ctx = if half_room * 2.0 >= kv_gb(entry, entry.recommended_ctx) {
            Some(entry.recommended_ctx)
        } else if half_room * 2.0 >= kv_gb(entry, entry.min_ctx) {
            Some(entry.min_ctx)
        } else {
            None
        };
        if let Some(ctx) = ctx {
            let spare = half_room;
            let pinned_tokens =
                (spare / entry.kv_bytes_per_token as f64 * 1e9).max(0.0);
            let blocks = ((pinned_tokens / KV_BLOCK_TOKENS) as u32).max(MIN_TIER0_BLOCKS);
            let mut out = base_advice(entry, hw, downloaded, "tiered_kv");
            out.tiered_kv = true;
            out.kv_mode = "tiered".into();
            out.max_seq_len = ctx; out.recommended_ctx = ctx;
            out.tier0_blocks = blocks.min(4_096);
            out.headroom_gb = (half_room - kv_gb(entry, ctx) / 2.0).max(0.0) as f32;
            out.memory_gb = (weights + kv_gb(entry, ctx) / 2.0) as f32;
            out.note = format!(
                "full {} ctx needs tiered KV: {} of {} blocks pinned in VRAM",
                ctx,
                out.tier0_blocks,
                ctx / KV_BLOCK_TOKENS as u32
            );
            return out;
        }
    }

    if entry.moe && entry.active_size_gb > 0.0 {
        let moe = crate::advisor_hybrid::advise_moe(hw, entry, downloaded, per_node, weights);
        if let Some(out) = moe { return out; }
    }
    if let Some(out) = crate::advisor_hybrid::advise_hybrid(hw, entry, downloaded, per_node, weights) {
        return out;
    }
    if hw.nodes > 1 {
        let total = hw.budget_total();
        let need = weights + RUNTIME_OVERHEAD_GB + kv_gb(entry, entry.min_ctx);
        if need <= total {
            let per_node_layers = (100 / hw.nodes.max(1)).max(1);
            let mut out = base_advice(entry, hw, downloaded, "multi_node_pp");
            out.kv_mode = "cluster".into();
            let full = weights + RUNTIME_OVERHEAD_GB + kv_gb(entry, entry.recommended_ctx);
            out.max_seq_len = if full <= total { entry.recommended_ctx } else { entry.min_ctx };
            out.recommended_ctx = out.max_seq_len;
            out.pp_splits = vec![per_node_layers; hw.nodes as usize];
            out.headroom_gb = (total - need).max(0.0) as f32;
            out.memory_gb = (weights + kv_gb(entry, out.max_seq_len)) as f32;
            out.note = format!(
                "needs {} nodes: pipeline parallel with {} layers per stage",
                hw.nodes, per_node_layers
            );
            return out;
        }
    }

    let mut out = base_advice(entry, hw, downloaded, "insufficient");
    out.kv_mode = "cluster".into();
    out.max_seq_len = 0;
    out.recommended_ctx = 0;
    out.note = format!(
        "needs {:.1} GB but this target offers {:.1} GB usable",
        weights + kv_gb(entry, entry.min_ctx),
        per_node
    );
    out
}

fn fit_rank(fit: &str) -> u8 {
    match fit {
        "recommended" => 0,
        "tiered_kv" => 1,
        "hybrid" => 2,
        "multi_node_pp" => 3,
        _ => 4,
    }
}

/// Every entry, best fit first and bigger models before smaller ones inside a tier.
pub fn rank(hw: &Hardware, entries: &[CatalogEntry], downloaded: impl Fn(&str) -> bool) -> Vec<Advice> {
    let mut list: Vec<Advice> =
        entries.iter().map(|entry| advise(hw, entry, downloaded(&entry.id))).collect();
    list.sort_by(|a, b| {
        fit_rank(&a.fit)
            .cmp(&fit_rank(&b.fit))
            .then(b.params_b.partial_cmp(&a.params_b).unwrap_or(std::cmp::Ordering::Equal))
    });
    list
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
                    if let Some(kb) =
                        rest.split_whitespace().next().and_then(|v| v.parse::<f64>().ok())
                    {
                        return kb / 1e6;
                    }
                }
            }
        }
    }
    let _ = cfg!(target_os = "windows");
    0.0
}

/// Hardware for the active Weft profile, read from telemetry and cluster payloads.
pub fn profile_hardware(label: &str, telemetry: &Value, peers: usize) -> Hardware {
    let budget_mb = telemetry
        .pointer("/memory/vram_budget_mb")
        .and_then(Value::as_f64)
        .unwrap_or(0.0)
        .max(telemetry.pointer("/memory/vram_used_mb").and_then(Value::as_f64).unwrap_or(0.0));
    let ram_gb = telemetry.pointer("/memory/ram_bytes").and_then(Value::as_f64)
        .filter(|v| *v > 0.0)
        .or_else(|| telemetry.pointer("/memory/usable_ram_bytes").and_then(Value::as_f64))
        .unwrap_or(0.0) / 1e9;
    let bw_gbps = telemetry
        .pointer("/device/bw_gbps")
        .and_then(Value::as_f64)
        .unwrap_or(0.0);
    let backend = telemetry
        .pointer("/device/kind")
        .and_then(Value::as_str)
        .unwrap_or("")
        .to_string();
    let nodes = (peers as u32 + 1).max(1);
    let per_node = budget_mb / 1024.0;
    Hardware {
        scope: "active_profile".into(), label: label.to_string(),
        vram_gb: per_node as f32, total_vram_gb: (per_node * nodes as f64) as f32,
        ram_gb: ram_gb as f32, nodes, unified: false,
        bw_gbps: bw_gbps as f32, backend, cpu_bw_gbps: 0.0, calibrated: false, efficiency: 0.0,
    }
}

/// Apply calibration fields fetched from the engine's `/v1/models/advisor`.
pub fn apply_calibration(hw: &mut Hardware, advisor: &Value) {
    if let Some(bw) = advisor.pointer("/hardware/device_bw_gbps").and_then(Value::as_f64) {
        if bw > 0.0 { hw.bw_gbps = bw as f32; }
    }
    if let Some(backend) = advisor.pointer("/hardware/backend").and_then(Value::as_str) {
        if !backend.is_empty() { hw.backend = backend.to_string(); }
    }
    if let Some(cpu_bw) = advisor.pointer("/hardware/cpu_bw_gbps").and_then(Value::as_f64) {
        if cpu_bw > 0.0 { hw.cpu_bw_gbps = cpu_bw as f32; }
    }
    if let Some(cal) = advisor.get("calibration") {
        hw.calibrated = cal.get("calibrated").and_then(Value::as_bool).unwrap_or(false);
        hw.efficiency = cal.get("efficiency").and_then(Value::as_f64).unwrap_or(0.0) as f32;
    }
}

#[cfg(test)]
#[path = "advisor_tests.rs"]
mod tests;
