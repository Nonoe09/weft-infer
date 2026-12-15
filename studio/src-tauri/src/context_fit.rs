// Hard-budget wire fitting: estimated fit first, then a real `/v1/tokenize` check on
// the loaded GGUF tokenizer. Documents are trimmed proportionally until the exact prompt
// stays at or below `context_limit - min_output_reserve`, so max_tokens never collapses.

use crate::cancel::CancelSignal;
use crate::context;
use crate::context_wire::{self, FittedWire};
use crate::models::{Message, Profile, ProfileKind};
use crate::turn_prep::{TurnPrep, WireLoaders};

pub(crate) struct ExactFit {
    pub fitted: FittedWire,
    pub exact_prompt_tokens: Option<usize>,
}

struct Totals {
    fixed: usize,
    total: usize,
    full_tokens: usize,
}

fn totals(counts: &[usize], docs: &[crate::doc_budget::DocInclusion]) -> Totals {
    let last = counts.len().saturating_sub(1);
    let fixed = counts.first().copied().unwrap_or(0)
        + counts.get(1).copied().unwrap_or(0)
        + counts.get(last).copied().unwrap_or(0);
    let mut injected = 0usize;
    let mut full_tokens = 0usize;
    for (index, doc) in docs.iter().enumerate() {
        let count = counts.get(2 + index * 2).copied().unwrap_or(0);
        let full = counts.get(3 + index * 2).copied().unwrap_or(count);
        if doc.kind == "document" {
            injected += count;
            full_tokens += full.max(1);
        } else if doc.kind == "image" {
            injected += 1_100;
        }
    }
    Totals { fixed, total: fixed + injected, full_tokens }
}

async fn exact_counts(
    profile: &Profile,
    prep: &TurnPrep,
    fitted: &FittedWire,
    live: &[Message],
    loaders: &WireLoaders,
    cancel: &CancelSignal,
) -> Result<Vec<usize>, String> {
    let (texts, _, _) =
        crate::context_inspect::exact_bucket_texts(prep, fitted, live, &*loaders.load_doc);
    let counts = crate::llm_tokenize::tokenize_texts_cancellable(
        &profile.base_url,
        &profile.api_key,
        &texts,
        cancel,
    )
    .await?;
    if counts.len() != texts.len() {
        return Err("tokenize returned a mismatched count array".into());
    }
    for (text, count) in texts.iter().zip(counts.iter()) {
        crate::token_cache::store(text, *count);
    }
    Ok(counts)
}

fn build(
    live: &[Message],
    prep: &TurnPrep,
    loaders: &WireLoaders,
    budget_chars: usize,
    context_len: usize,
) -> FittedWire {
    context_wire::build_wire_with_budget(
        live,
        &prep.system,
        &prep.explicit_skills,
        &prep.tail_context,
        &prep.tool_schemas,
        &*loaders.load_image,
        &*loaders.load_doc,
        budget_chars,
        context_len,
    )
}

fn shorten_chars(text: &mut String, max_chars: usize) {
    if text.chars().count() <= max_chars {
        return;
    }
    let mut out: String = text.chars().take(max_chars).collect();
    out.push('…');
    *text = out;
}

/// Emergency shrink for a history whose fixed text (many orphan user rows, huge summaries,
/// old tool arguments) alone exceeds the safe prompt budget. Only the ephemeral request
/// copy is touched; persisted rows stay intact.
fn squeezed_history(live: &[Message], round: usize) -> Vec<Message> {
    let mut out = live.to_vec();
    let latest = out.iter().rposition(|m| m.role == "user");
    let other = if round == 0 { 600 } else { 160 };
    for (i, m) in out.iter_mut().enumerate() {
        if m.role == "summary" {
            continue;
        }
        let cap = if Some(i) == latest {
            if round == 0 { 4_000 } else { 1_200 }
        } else {
            other
        };
        shorten_chars(&mut m.content, cap);
        shorten_chars(&mut m.reasoning_content, 200);
        for call in &mut m.tool_calls {
            shorten_chars(&mut call.arguments, if round == 0 { 400 } else { 160 });
        }
    }
    out
}

async fn fit_with_live(
    profile: &Profile,
    live: &[Message],
    prep: &TurnPrep,
    loaders: &WireLoaders,
    context_len: usize,
    input_budget: usize,
    cancel: &CancelSignal,
) -> Result<ExactFit, String> {
    let fitted = build(live, prep, loaders, 0, context_len);
    if profile.kind != ProfileKind::Weft {
        return Ok(ExactFit { fitted, exact_prompt_tokens: None });
    }
    let Ok(counts) = exact_counts(profile, prep, &fitted, live, loaders, cancel).await else {
        if cancel.is_cancelled() {
            return Err("aborted".into());
        }
        return Ok(ExactFit { fitted, exact_prompt_tokens: None });
    };
    let first = totals(&counts, &fitted.docs);
    if first.total <= input_budget && fitted.buckets.total_tokens <= input_budget {
        return Ok(ExactFit { fitted, exact_prompt_tokens: Some(first.total) });
    }
    let docs_chars: usize = fitted.docs.iter().map(|doc| doc.total_chars).sum();
    if docs_chars == 0 || first.full_tokens == 0 {
        let mut over = fitted;
        over.over_budget = first.total > input_budget || over.buckets.total_tokens > input_budget;
        return Ok(ExactFit { fitted: over, exact_prompt_tokens: Some(first.total) });
    }
    let image_tokens = fitted.docs.iter().filter(|doc| doc.kind == "image").count() * 1_100;
    let available = input_budget.saturating_sub(first.fixed + image_tokens);
    let raw_target = ((docs_chars as u128 * available as u128) / first.full_tokens as u128)
        .max(240)
        .min(docs_chars as u128) as usize;
    let mut target_chars = raw_target;
    let mut chosen: Option<(FittedWire, usize)> = None;
    for _ in 0..6 {
        if cancel.is_cancelled() {
            return Err("aborted".into());
        }
        let candidate = build(live, prep, loaders, target_chars, context_len);
        let Ok(candidate_counts) =
            exact_counts(profile, prep, &candidate, live, loaders, cancel).await
        else {
            if cancel.is_cancelled() {
                return Err("aborted".into());
            }
            break;
        };
        let candidate_totals = totals(&candidate_counts, &candidate.docs);
        let fits = candidate_totals.total <= input_budget
            && candidate.buckets.total_tokens <= input_budget;
        if fits {
            return Ok(ExactFit {
                fitted: candidate,
                exact_prompt_tokens: Some(candidate_totals.total),
            });
        }
        let exact_ratio =
            (input_budget as f64 / candidate_totals.total.max(1) as f64).clamp(0.1, 0.98);
        let estimate_ratio =
            (input_budget as f64 / candidate.buckets.total_tokens.max(1) as f64).clamp(0.1, 0.98);
        let ratio = exact_ratio.min(estimate_ratio) * 0.92;
        chosen = Some((candidate, candidate_totals.total));
        let next = ((target_chars as f64 * ratio).floor() as usize)
            .min(target_chars.saturating_sub(16));
        if next <= 240 {
            if target_chars <= 240 {
                break;
            }
            target_chars = 240;
        } else {
            target_chars = next;
        }
    }
    let (mut fitted, exact_total) = match chosen {
        Some(pair) => pair,
        None => (fitted, first.total),
    };
    fitted.over_budget = exact_total > input_budget;
    Ok(ExactFit { fitted, exact_prompt_tokens: Some(exact_total) })
}

/// Build the wire for one model request. On a Weft profile the final prompt is measured
/// with the real tokenizer and documents are cut by exact token ratio to stay within the
/// safe 85% input budget; if fixed history text alone is still too large, an ephemeral
/// trimmed copy is retried so the prompt never reaches the window edge.
pub(crate) async fn fit_for_turn(
    profile: &Profile,
    live: &[Message],
    prep: &TurnPrep,
    loaders: &WireLoaders,
    context_len: usize,
    cancel: &CancelSignal,
) -> Result<ExactFit, String> {
    let input_budget = context::safe_input_budget(context_len);
    let first = fit_with_live(
        profile, live, prep, loaders, context_len, input_budget, cancel,
    )
    .await?;
    let needs_squeeze = first.exact_prompt_tokens.is_some_and(|tokens| {
        tokens > input_budget || tokens >= context_len || first.fitted.over_budget
    });
    if !needs_squeeze {
        return Ok(first);
    }
    let mut best = first;
    for round in 0..2 {
        if cancel.is_cancelled() {
            return Err("aborted".into());
        }
        let squeezed = squeezed_history(live, round);
        let candidate = fit_with_live(
            profile, &squeezed, prep, loaders, context_len, input_budget, cancel,
        )
        .await?;
        let cand = candidate.exact_prompt_tokens.unwrap_or(usize::MAX);
        let old = best.exact_prompt_tokens.unwrap_or(usize::MAX);
        if cand < old || (cand == old && best.fitted.over_budget && !candidate.fitted.over_budget) {
            best = candidate;
        }
        if best.exact_prompt_tokens.is_some_and(|t| t <= input_budget) && !best.fitted.over_budget {
            break;
        }
    }
    if let Some(exact) = best.exact_prompt_tokens {
        best.fitted.over_budget = exact > input_budget;
    }
    Ok(best)
}
