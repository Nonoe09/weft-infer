// Hardware advice: for each catalog entry, decide whether the current target can run it and
// which parameters make that work — full context, tiered KV, or cross-node pipeline parallel.

use serde::{Deserialize, Serialize};
use serde_json::Value;

use crate::catalog::CatalogEntry;

/// Fraction of the budget we are willing to spend on weights + KV; the rest is left for the
/// compute graph, activations and the driver.
const HEADROOM: f64 = 0.92;
/// Tier-0 pinning must stay useful: below one block there is nothing to pin.
const MIN_TIER0_BLOCKS: u32 = 32;
const KV_BLOCK_TOKENS: f64 = 16.0;

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct Hardware {
    pub scope: String,
    pub label: String,
    pub vram_gb: f32,
    pub total_vram_gb: f32,
    pub ram_gb: f32,
    pub nodes: u32,
    pub unified: bool,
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
    pub tiered_kv: bool,
    pub tier0_blocks: u32,
    pub pp_splits: Vec<u32>,
    pub temperature: f32,
    pub top_p: f32,
    pub headroom_gb: f32,
    pub note: String,
}

fn kv_gb(entry: &CatalogEntry, ctx: u32) -> f64 {
    entry.kv_bytes_per_token as f64 * ctx as f64 / 1e9
}

fn fit_rank(fit: &str) -> u8 {
    match fit {
        "recommended" => 0,
        "tiered_kv" => 1,
        "multi_node_pp" => 2,
        _ => 3,
    }
}

fn sampling(entry: &CatalogEntry) -> (f32, f32) {
    let base = &entry.default_sampling;
    if entry.is_coding() {
        (base.temperature.min(0.3), base.top_p.max(0.9))
    } else {
        (base.temperature, base.top_p)
    }
}

fn advice(entry: &CatalogEntry, downloaded: bool, fit: &str) -> Advice {
    let (temperature, top_p) = sampling(entry);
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
        tiered_kv: false,
        tier0_blocks: 0,
        pp_splits: Vec::new(),
        temperature,
        top_p,
        headroom_gb: 0.0,
        note: String::new(),
    }
}

/// Decide one model against one hardware target. Pure function: every input is explicit, so
/// the four hardware profiles in the tests exercise the real logic.
pub fn advise(hw: &Hardware, entry: &CatalogEntry, downloaded: bool) -> Advice {
    let per_node = hw.budget_per_node();
    let weights = entry.size_gb as f64;
    if per_node <= 0.0 {
        let mut out = advice(entry, downloaded, "insufficient");
        out.note = "hardware unknown: pick a profile or configure a models directory".into();
        return out;
    }

    let full = weights + kv_gb(entry, entry.recommended_ctx);
    if full <= per_node {
        let mut out = advice(entry, downloaded, "recommended");
        out.headroom_gb = (per_node - full) as f32;
        return out;
    }

    // Tiered KV pins a prefix in VRAM and spills the rest: roughly half the KV stays local.
    let tiered = weights + kv_gb(entry, entry.recommended_ctx) / 2.0;
    if tiered <= per_node {
        let spare = per_node - weights;
        let pinned_tokens = (spare / entry.kv_bytes_per_token as f64 * 1e9).max(0.0);
        let blocks = ((pinned_tokens / KV_BLOCK_TOKENS) as u32).max(MIN_TIER0_BLOCKS);
        let mut out = advice(entry, downloaded, "tiered_kv");
        out.tiered_kv = true;
        out.tier0_blocks = blocks.min(4_096);
        out.headroom_gb = (per_node - tiered) as f32;
        out.note = format!(
            "full {} ctx needs tiered KV: {} of {} blocks pinned in VRAM",
            entry.recommended_ctx,
            out.tier0_blocks,
            entry.recommended_ctx / KV_BLOCK_TOKENS as u32
        );
        return out;
    }

    let short = weights + kv_gb(entry, entry.min_ctx);
    if short <= per_node {
        let mut out = advice(entry, downloaded, "recommended");
        out.max_seq_len = entry.min_ctx;
        out.headroom_gb = (per_node - short) as f32;
        out.note = format!("context reduced to the {} token minimum to fit VRAM", entry.min_ctx);
        return out;
    }

    // Cross-node pipeline parallel: each node holds a slice of the layers.
    if hw.nodes > 1 {
        let total = hw.budget_total();
        let need = short.min(full);
        if need <= total {
            let per_node_layers = (100 / hw.nodes.max(1)).max(1);
            let mut out = advice(entry, downloaded, "multi_node_pp");
            out.max_seq_len = if full <= total { entry.recommended_ctx } else { entry.min_ctx };
            out.pp_splits = vec![per_node_layers; hw.nodes as usize];
            out.headroom_gb = (total - need) as f32;
            out.note = format!(
                "needs {} nodes: pipeline parallel with {} layers per stage",
                hw.nodes, per_node_layers
            );
            return out;
        }
    }

    let mut out = advice(entry, downloaded, "insufficient");
    out.note = format!(
        "needs {:.1} GB but this target offers {:.1} GB usable",
        weights + kv_gb(entry, entry.min_ctx),
        per_node
    );
    out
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

/// Hardware of the machine running the studio. macOS reports unified memory, so a slice of
/// RAM is the GPU budget; Windows has no portable query here, and says so instead of lying.
pub fn local_hardware() -> Hardware {
    let ram_gb = detect_ram_gb();
    let unified = cfg!(target_os = "macos");
    // Metal's recommended working set is ~70% of RAM on Apple silicon.
    let vram = if unified { ram_gb * 0.7 } else { 0.0 };
    Hardware {
        scope: "local_machine".into(),
        label: format!("{} · {:.0} GB RAM", platform_label(), ram_gb),
        vram_gb: vram as f32,
        total_vram_gb: vram as f32,
        ram_gb: ram_gb as f32,
        nodes: 1,
        unified,
    }
}

fn platform_label() -> &'static str {
    if cfg!(target_os = "macos") {
        "This Mac"
    } else if cfg!(target_os = "windows") {
        "This PC"
    } else {
        "This machine"
    }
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

/// Hardware for the active Weft profile, read from the telemetry/cluster payloads the studio
/// already polls. A cluster contributes its live peers to the node count.
pub fn profile_hardware(label: &str, telemetry: &Value, peers: usize) -> Hardware {
    let budget_mb = telemetry
        .pointer("/memory/vram_budget_mb")
        .and_then(Value::as_f64)
        .unwrap_or(0.0)
        .max(telemetry.pointer("/memory/vram_used_mb").and_then(Value::as_f64).unwrap_or(0.0));
    let ram_gb = telemetry
        .pointer("/memory/usable_ram_bytes")
        .and_then(Value::as_f64)
        .unwrap_or(0.0)
        / 1e9;
    let nodes = (peers as u32 + 1).max(1);
    let per_node = budget_mb / 1024.0;
    Hardware {
        scope: "active_profile".into(),
        label: label.to_string(),
        vram_gb: per_node as f32,
        total_vram_gb: (per_node * nodes as f64) as f32,
        ram_gb: ram_gb as f32,
        nodes,
        unified: false,
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::catalog::builtin;

    fn hw(vram: f64, nodes: u32, unified: bool, ram: f64) -> Hardware {
        Hardware {
            scope: "test".into(),
            label: "test".into(),
            vram_gb: vram as f32,
            total_vram_gb: (vram * nodes as f64) as f32,
            ram_gb: ram as f32,
            nodes,
            unified,
        }
    }

    fn entry(id: &str) -> CatalogEntry {
        builtin().into_iter().find(|m| m.id == id).expect(id)
    }

    #[test]
    fn eight_gigabytes_recommends_the_7b_and_refuses_the_14b() {
        let h = hw(8.0, 1, false, 16.0);
        let small = advise(&h, &entry("qwen2.5-7b-instruct-q4_k_m"), true);
        assert_eq!(small.fit, "recommended");
        assert_eq!(small.max_seq_len, 32768);
        assert!(!small.tiered_kv);

        let big = advise(&h, &entry("qwen2.5-14b-instruct-q4_k_m"), false);
        assert_eq!(big.fit, "insufficient", "{}", big.note);
    }

    #[test]
    fn twenty_four_gigabytes_runs_14b_and_reduces_the_32b() {
        let h = hw(24.0, 1, false, 64.0);
        assert_eq!(advise(&h, &entry("qwen2.5-14b-instruct-q4_k_m"), true).fit, "recommended");
        let big = advise(&h, &entry("qwen2.5-32b-instruct-q4_k_m"), false);
        assert_ne!(big.fit, "recommended", "32B cannot fit fully in 24 GB");
        assert!(big.tiered_kv || big.fit == "insufficient", "{}", big.fit);
    }

    #[test]
    fn two_nodes_pipeline_the_32b() {
        let h = hw(24.0, 2, false, 128.0);
        let adv = advise(&h, &entry("qwen2.5-32b-instruct-q4_k_m"), false);
        assert_eq!(adv.fit, "multi_node_pp");
        assert_eq!(adv.pp_splits.len(), 2);
        assert_eq!(adv.max_seq_len, 32768);
    }

    #[test]
    fn a_sixty_four_gigabyte_mac_uses_unified_memory_but_still_refuses_70b() {
        let h = hw(44.8, 1, true, 64.0);
        assert_eq!(advise(&h, &entry("qwen2.5-32b-instruct-q4_k_m"), false).fit, "recommended");
        assert_eq!(advise(&h, &entry("llama-3.3-70b-instruct-q4_k_m"), false).fit, "insufficient");
    }

    #[test]
    fn tiering_kicks_in_when_full_context_does_not_fit_but_half_does() {
        // 28 GB: full 32K KV (28.6 GB) does not fit, half of it (24.3 GB) does.
        let h = hw(28.0, 1, false, 32.0);
        let adv = advise(&h, &entry("qwen2.5-32b-instruct-q4_k_m"), false);
        assert_eq!(adv.fit, "tiered_kv", "{}", adv.note);
        assert!(adv.tiered_kv && adv.tier0_blocks >= 32);
        assert!(adv.tier0_blocks <= 4_096);
    }

    #[test]
    fn coding_models_get_a_cooler_sampling() {
        let chat = entry("qwen2.5-7b-instruct-q4_k_m");
        let code = entry("qwen2.5-coder-7b-instruct-q4_k_m");
        let h = hw(24.0, 1, false, 64.0);
        assert!(advise(&h, &code, false).temperature <= 0.3);
        assert!(advise(&h, &code, false).temperature <= advise(&h, &chat, false).temperature);
    }

    #[test]
    fn ranking_puts_runnable_models_first() {
        let h = hw(8.0, 1, false, 16.0);
        let list = rank(&h, &builtin(), |_| false);
        assert_eq!(list[0].fit, "recommended");
        let first_bad = list.iter().position(|a| a.fit == "insufficient").unwrap_or(list.len());
        assert!(list[..first_bad].iter().all(|a| a.fit != "insufficient"));
        assert_eq!(list.last().map(|a| a.fit.as_str()), Some("insufficient"));
    }

    #[test]
    fn profile_hardware_reads_the_telemetry_payload() {
        let telemetry = serde_json::json!({
            "memory": { "vram_budget_mb": 24576, "vram_used_mb": 8000, "usable_ram_bytes": 68_000_000_000u64 }
        });
        let h = profile_hardware("RTX 3090", &telemetry, 1);
        assert!((h.vram_gb - 24.0).abs() < 0.01, "{}", h.vram_gb);
        assert_eq!(h.nodes, 2);
        assert!((h.total_vram_gb - 48.0).abs() < 0.01);
    }
}
