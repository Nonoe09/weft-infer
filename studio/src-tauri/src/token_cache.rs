// Lightweight tokenizer-count cache shared by the context inspector and wire builder.
// A text seen before (from /v1/tokenize) is counted exactly; unseen text falls back to
// the character heuristic. Bounded LRU keeps memory flat across long sessions.

use std::collections::{HashMap, VecDeque};
use std::sync::{Mutex, OnceLock};

const CAPACITY: usize = 1024;

struct Cache {
    map: HashMap<u64, usize>,
    order: VecDeque<u64>,
}

impl Cache {
    fn new() -> Self {
        Self { map: HashMap::new(), order: VecDeque::new() }
    }
}

fn cache() -> &'static Mutex<Cache> {
    static CACHE: OnceLock<Mutex<Cache>> = OnceLock::new();
    CACHE.get_or_init(|| Mutex::new(Cache::new()))
}

fn hash_text(text: &str) -> u64 {
    let mut hash: u64 = 0xcbf29ce484222325;
    for byte in text.as_bytes() {
        hash ^= u64::from(*byte);
        hash = hash.wrapping_mul(0x100000001b3);
    }
    hash ^ (text.len() as u64).rotate_left(32)
}

/// Pure character heuristic when no exact tokenizer sample is cached.
pub fn heuristic_tokens(text: &str) -> usize {
    let mut ascii = 0usize;
    let mut wide = 0usize;
    for ch in text.chars() {
        if ch.is_ascii() {
            ascii += 1;
        } else {
            wide += 1;
        }
    }
    (ascii / 4 + wide).max(1)
}

pub fn lookup(text: &str) -> Option<usize> {
    if text.is_empty() {
        return None;
    }
    let key = hash_text(text);
    let guard = cache().lock().unwrap_or_else(|e| e.into_inner());
    guard.map.get(&key).copied()
}

pub fn store(text: &str, count: usize) {
    if text.is_empty() {
        return;
    }
    let key = hash_text(text);
    let mut guard = cache().lock().unwrap_or_else(|e| e.into_inner());
    if guard.map.contains_key(&key) {
        return;
    }
    if guard.map.len() >= CAPACITY {
        if let Some(old) = guard.order.pop_front() {
            guard.map.remove(&old);
        }
    }
    guard.map.insert(key, count);
    guard.order.push_back(key);
}

/// Returns the exact cached count when available, otherwise the heuristic estimate.
pub fn cached_or_estimate(text: &str) -> usize {
    lookup(text).unwrap_or_else(|| heuristic_tokens(text))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn cached_counts_win_for_known_text() {
        let text = "hello world exact cache probe 12345";
        let before = cached_or_estimate(text);
        store(text, 17);
        assert_eq!(cached_or_estimate(text), 17);
        assert_ne!(before, 17);
    }

    #[test]
    fn empty_text_keeps_the_one_token_floor() {
        assert_eq!(cached_or_estimate(""), 1);
        assert_eq!(lookup(""), None);
    }
}
