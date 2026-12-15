// Five task-scene recommendations derived from the ranked catalog.

use serde::Serialize;

use crate::advisor::Advice;

#[derive(Clone, Debug, Serialize)]
pub struct SceneAdvice {
    pub scene: String,
    pub available: bool,
    pub model: Option<Advice>,
}

/// Select the best locally-runnable model for each of the five task scenes.
pub fn select_scenes(models: &[Advice]) -> Vec<SceneAdvice> {
    let defs: [(&str, &str, u32); 5] = [
        ("general", "general", 16_384),
        ("reasoning", "thinking", 16_384),
        ("vision", "vision", 2_048),
        ("coding", "coder", 16_384),
        ("long_context", "long_context", 16_384),
    ];
    let mut out = Vec::with_capacity(defs.len());
    let mut used: Vec<String> = Vec::new();
    for (scene, capability, min_ctx) in defs {
        let mut best: Option<&Advice> = None;
        for allow_used in [false, true] {
            let mut best_key = (0i32, 0u32, 0i64);
            best = None;
            for model in models {
                if model.fit != "recommended" && model.fit != "tiered_kv" && model.fit != "hybrid" {
                    continue;
                }
                if !model.capabilities.iter().any(|cap| cap == capability) {
                    continue;
                }
                if model.max_seq_len < min_ctx {
                    continue;
                }
                if !allow_used && used.iter().any(|id| id == &model.id) {
                    continue;
                }
                let tier = if model.fit == "recommended" {
                    2
                } else if model.fit == "tiered_kv" {
                    1
                } else {
                    0
                };
                let ctx_score = if scene == "long_context" { model.max_seq_len } else { 0 };
                let coder_bonus = if scene == "coding"
                    && model.capabilities.iter().any(|cap| cap == "coder")
                {
                    100.0
                } else {
                    0.0
                };
                let key = (
                    tier,
                    ctx_score,
                    ((model.params_b as f64 + coder_bonus) * 1000.0) as i64,
                );
                if best.is_none() || key > best_key {
                    best = Some(model);
                    best_key = key;
                }
            }
            if best.is_some() {
                break;
            }
        }
        if let Some(model) = best {
            used.push(model.id.clone());
        }
        out.push(SceneAdvice {
            scene: scene.to_string(),
            available: best.is_some(),
            model: best.cloned(),
        });
    }
    out
}
