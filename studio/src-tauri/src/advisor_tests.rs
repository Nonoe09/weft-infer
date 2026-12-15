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
        bw_gbps: 900.0,
        backend: "cuda".into(),
        cpu_bw_gbps: 40.0,
        calibrated: false,
        efficiency: 0.0,
        disk_free_bytes: 0,
        disk_cache_budget_bytes: 0,
    }
}

fn entry(id: &str) -> CatalogEntry {
    builtin().into_iter().find(|m| m.id == id).expect(id)
}

#[test]
fn eight_gigabytes_recommends_the_7b_and_hybrids_the_14b() {
    let h = hw(8.0, 1, false, 16.0);
    let small = advise(&h, &entry("qwen2.5-7b-instruct-q4_k_m"), true);
    assert_eq!(small.fit, "recommended");
    assert_eq!(small.max_seq_len, 32768);
    assert!(!small.tiered_kv);
    let big = advise(&h, &entry("qwen2.5-14b-instruct-q4_k_m"), false);
    assert_eq!(big.fit, "hybrid", "{}", big.note);
    assert_eq!(big.kv_mode, "hybrid");
    assert!(big.tok_per_s > 0.0);
}

#[test]
fn twenty_four_gigabytes_runs_14b_and_does_not_fully_fit_32b() {
    let h = hw(24.0, 1, false, 64.0);
    assert_eq!(advise(&h, &entry("qwen2.5-14b-instruct-q4_k_m"), true).fit, "recommended");
    let big = advise(&h, &entry("qwen2.5-32b-instruct-q4_k_m"), false);
    assert_ne!(big.fit, "recommended", "32B cannot fit fully at 32K in 24 GB");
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
fn tiering_or_reduced_context_handles_tight_vram() {
    let h = hw(28.0, 1, false, 32.0);
    let adv = advise(&h, &entry("qwen2.5-32b-instruct-q4_k_m"), false);
    assert!(
        adv.fit == "tiered_kv" || (adv.fit == "recommended" && adv.max_seq_len == 16_384),
        "fit={} ctx={}",
        adv.fit,
        adv.max_seq_len
    );
    assert!(adv.max_seq_len <= 32_768);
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
fn scenes_scale_across_vram_tiers_and_never_use_0_5b_on_24gb() {
    for (vram, expect_not_tiny) in [(8.0, true), (16.0, true), (24.0, true), (48.0, true)] {
        let h = hw(vram, 1, false, vram * 2.0);
        let list = rank(&h, &builtin(), |_| false);
        let scenes = select_scenes(&list);
        assert_eq!(scenes.len(), 5);
        for scene in &scenes {
            assert!(scene.available, "scene {} missing on {} GB", scene.scene, vram);
            let model = scene.model.as_ref().unwrap();
            assert!(model.max_seq_len > 0);
            let e = entry(&model.id);
            let total_cap = if model.fit == "hybrid" {
                h.budget_per_node() + h.ram_gb as f64 * 0.8
            } else {
                h.budget_per_node()
            };
            assert!(
                weights_gb(&e) + kv_gb(&e, model.max_seq_len) <= total_cap + 1.0,
                "{} exceeds budget on {} GB",
                model.id,
                vram
            );
            if vram >= 24.0 && expect_not_tiny && scene.scene != "vision" {
                assert!(model.params_b >= 7.0, "{} picked {} on {} GB", scene.scene, model.id, vram);
            }
        }
        if vram >= 24.0 {
            let general = scenes.iter().find(|s| s.scene == "general").unwrap();
            assert!(general.model.as_ref().unwrap().params_b >= 14.0);
        }
    }
}

#[test]
fn tiered_kv_recommendation_exposes_blocks_for_32b_on_24gb() {
    let h = hw(24.0, 1, false, 128.0);
    let adv = advise(&h, &entry("qwen3-32b-q4_k_m"), false);
    assert!(adv.tiered_kv, "fit={} note={}", adv.fit, adv.note);
    assert_eq!(adv.fit, "tiered_kv");
    assert_eq!(adv.kv_mode, "tiered");
    assert!(adv.tier0_blocks >= 32, "tier0={}", adv.tier0_blocks);
    assert!(adv.max_seq_len > 0 && adv.max_seq_len <= 32_768);
}

#[test]
fn tiered_kv_is_never_claimed_for_weights_over_budget() {
    let h = hw(8.0, 1, false, 128.0);
    let adv = advise(&h, &entry("qwen3-32b-q4_k_m"), false);
    assert_eq!(adv.fit, "hybrid", "note={}", adv.note);
    assert!(!adv.tiered_kv);
    assert_eq!(adv.kv_mode, "hybrid");
}

#[test]
fn calibration_scales_predictions_and_marks_them() {
    let mut h = hw(24.0, 1, false, 64.0);
    let e = entry("qwen3-8b-q4_k_m");
    let uncalibrated = advise(&h, &e, true);
    assert!(!uncalibrated.calibrated);
    let base = uncalibrated.tok_per_s;
    h.calibrated = true;
    h.efficiency = 0.30;
    let calibrated = advise(&h, &e, true);
    assert!(calibrated.calibrated);
    let ratio = (calibrated.tok_per_s / base) as f64;
    assert!((ratio - 0.5).abs() < 0.05, "ratio {ratio}");
}

#[test]
fn profile_hardware_reads_the_telemetry_payload() {
    let telemetry = serde_json::json!({
        "memory": { "vram_budget_mb": 24576, "vram_used_mb": 8000, "usable_ram_bytes": 68_000_000_000u64 },
        "device": { "bw_gbps": 720.0, "kind": "cuda" }
    });
    let h = profile_hardware("RTX 3090", &telemetry, 1);
    assert!((h.vram_gb - 24.0).abs() < 0.01, "{}", h.vram_gb);
    assert_eq!(h.nodes, 2);
    assert!((h.total_vram_gb - 48.0).abs() < 0.01);
    assert!((h.bw_gbps - 720.0).abs() < 0.01);
    assert_eq!(h.backend, "cuda");
}

#[test]
fn q8_kv_catalog_and_context_floors() {
    let e8 = entry("qwen3-8b-q4_k_m");
    assert!(e8.kv_per_token_q8() * 100 < e8.kv_bytes_per_token * 55);
    assert_eq!(e8.context_floor(), 16_384);
    assert_eq!(entry("llama-3.1-8b-instruct-q4_k_m").context_floor(), 8_192);
    assert_eq!(entry("qwen2.5-coder-7b-instruct-q4_k_m").context_floor(), 16_384);
}

#[test]
fn moe_hybrid_keeps_context_floor_and_hot_experts_on_12gb() {
    let h = hw(12.0, 1, false, 64.0);
    let adv = advise(&h, &entry("qwen3-30b-a3b-q4_k_m"), false);
    assert_eq!(adv.fit, "hybrid", "note={}", adv.note);
    assert_eq!(adv.kv_mode, "hybrid");
    assert_eq!(adv.kv_type, "q8_0");
    assert_eq!(adv.context_floor, 16_384);
    assert!(adv.max_seq_len >= 16_384, "ctx={}", adv.max_seq_len);
    assert!(adv.hot_experts > 0, "hot={}", adv.hot_experts);
    assert_eq!(adv.hot_experts, 2_304, "aligned with C++ GGUF planner capacity");
}

#[test]
fn thirty_b_moe_full_gpu_estimate_tracks_measured_3090_speed() {
    for (calibrated, efficiency) in [(false, 0.0), (true, 0.56)] {
        let mut h = hw(24.0, 1, false, 64.0);
        h.bw_gbps = 792.8;
        h.calibrated = calibrated;
        h.efficiency = efficiency;
        let adv = advise(&h, &entry("qwen3-30b-a3b-q4_k_m"), false);
        assert_eq!(adv.fit, "recommended", "{}", adv.note);
        assert!(
            adv.tok_per_s >= 40.0 && adv.tok_per_s <= 48.0,
            "30B estimate {} outside measured 40-48 tok/s band (cal={calibrated})",
            adv.tok_per_s
        );
    }
}

#[test]
fn scenes_do_not_collapse_general_and_reasoning_on_24gb() {
    let h = hw(24.0, 1, false, 64.0);
    let list = rank(&h, &builtin(), |_| false);
    let scenes = select_scenes(&list);
    let general = scenes.iter().find(|s| s.scene == "general").unwrap();
    let reasoning = scenes.iter().find(|s| s.scene == "reasoning").unwrap();
    let coding = scenes.iter().find(|s| s.scene == "coding").unwrap();
    let gid = general.model.as_ref().unwrap().id.as_str();
    let rid = reasoning.model.as_ref().unwrap().id.as_str();
    let cid = coding.model.as_ref().unwrap().id.as_str();
    assert_ne!(gid, rid, "general and reasoning picked the same model: {gid}");
    assert!(cid.contains("coder"), "coding scene should prefer a coder model, got {cid}");
}
