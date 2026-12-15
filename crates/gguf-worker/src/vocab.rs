//! Hot-reloaded deterministic replacements + conservative phonetic/fuzzy custom
//! vocabulary post-processing for GGUF transcription workers.
//!
//! Reads a JSON file synced from `speech-gateway` (`GET /v1/vocabulary`):
//! ```json
//! {
//!   "version": 1,
//!   "enabled": true,
//!   "rules": [{"source": "grant thorton", "target": "Grant Thornton", "case_sensitive": false, "enabled": true}],
//!   "terms": ["Omarchy", "Voxtype", "MeNAD", "Tailscale", "SolidCraft"]
//! }
//! ```
//!
//! Path resolution:
//! - `VOXTYPE_VOCAB_FILE=""` (explicitly empty) disables local post-processing.
//! - `VOXTYPE_VOCAB_FILE=<path>` uses that path.
//! - Otherwise defaults to `$XDG_STATE_HOME/voxtype/vocabulary.json` (or
//!   `$HOME/.local/state/voxtype/vocabulary.json`).

use serde::Deserialize;
use std::collections::HashSet;
use std::path::PathBuf;
use std::time::SystemTime;

#[derive(Debug, Clone, Deserialize)]
pub(crate) struct ReplacementRule {
    #[serde(default)]
    pub source: String,
    #[serde(default)]
    pub target: String,
    #[serde(default)]
    pub case_sensitive: bool,
    #[serde(default = "default_true")]
    pub enabled: bool,
}

fn default_true() -> bool {
    true
}

#[derive(Debug, Clone, Default, Deserialize)]
pub(crate) struct VocabPayload {
    #[serde(default)]
    pub version: u64,
    #[serde(default = "default_true")]
    pub enabled: bool,
    #[serde(default)]
    pub rules: Vec<ReplacementRule>,
    #[serde(default)]
    pub terms: Vec<String>,
}

/// Cached vocabulary state reloaded whenever the file's mtime changes.
pub(crate) struct VocabStore {
    path: Option<PathBuf>,
    last_mtime: Option<SystemTime>,
    payload: VocabPayload,
}

impl VocabStore {
    pub fn from_env() -> Self {
        let path = match std::env::var("VOXTYPE_VOCAB_FILE") {
            Ok(v) if v.trim().is_empty() => None,
            Ok(v) => Some(PathBuf::from(v)),
            Err(_) => default_vocab_path(),
        };
        let mut store = Self {
            path,
            last_mtime: None,
            payload: VocabPayload::default(),
        };
        store.reload_if_changed();
        store
    }

    fn reload_if_changed(&mut self) {
        let Some(path) = self.path.as_ref() else {
            return;
        };
        let Ok(meta) = std::fs::metadata(path) else {
            if self.last_mtime.is_some() {
                self.last_mtime = None;
                self.payload = VocabPayload::default();
            }
            return;
        };
        let mtime = meta.modified().ok();
        if mtime.is_some() && mtime == self.last_mtime {
            return;
        }
        match std::fs::read_to_string(path) {
            Ok(raw) => match serde_json::from_str::<VocabPayload>(&raw) {
                Ok(parsed) => {
                    tracing::info!(
                        "Loaded vocab v{} ({} rules, {} terms) from {}",
                        parsed.version,
                        parsed.rules.len(),
                        parsed.terms.len(),
                        path.display()
                    );
                    self.payload = parsed;
                    self.last_mtime = mtime;
                }
                Err(e) => {
                    tracing::warn!("Failed to parse vocab {}: {}", path.display(), e);
                    self.last_mtime = mtime;
                }
            },
            Err(e) => {
                tracing::debug!("Could not read vocab {}: {}", path.display(), e);
            }
        }
    }

    pub fn apply(&mut self, text: &str) -> String {
        self.reload_if_changed();
        apply_vocab(text, &self.payload)
    }
}

fn default_vocab_path() -> Option<PathBuf> {
    if let Ok(state_home) = std::env::var("XDG_STATE_HOME") {
        let trimmed = state_home.trim();
        if !trimmed.is_empty() {
            return Some(PathBuf::from(trimmed).join("voxtype/vocabulary.json"));
        }
    }
    std::env::var("HOME")
        .ok()
        .filter(|h| !h.trim().is_empty())
        .map(|h| PathBuf::from(h).join(".local/state/voxtype/vocabulary.json"))
}

/// Apply deterministic replacements (if enabled) and conservative phonetic/fuzzy
/// term matching against `payload.terms`.
pub(crate) fn apply_vocab(text: &str, payload: &VocabPayload) -> String {
    if text.is_empty() {
        return String::new();
    }
    let mut out = text.to_string();
    if payload.enabled && !payload.rules.is_empty() {
        out = apply_replacements(&out, &payload.rules);
    }
    if !payload.terms.is_empty() {
        out = apply_fuzzy_terms(&out, &payload.terms);
    }
    out
}

/// Deterministic whole-word replacement rules, applied longest source first.
pub(crate) fn apply_replacements(text: &str, rules: &[ReplacementRule]) -> String {
    let mut active: Vec<&ReplacementRule> = rules
        .iter()
        .filter(|r| r.enabled && !r.source.trim().is_empty())
        .collect();
    active.sort_by(|a, b| b.source.len().cmp(&a.source.len()));

    let mut out = text.to_string();
    for rule in active {
        out = replace_whole_word(&out, rule.source.trim(), &rule.target, rule.case_sensitive);
    }
    out
}

fn is_word_char(c: char) -> bool {
    c.is_alphanumeric() || c == '_'
}

fn replace_whole_word(haystack: &str, needle: &str, replacement: &str, case_sensitive: bool) -> String {
    if needle.is_empty() || haystack.is_empty() {
        return haystack.to_string();
    }
    let needle_chars: Vec<char> = needle.chars().collect();
    let needle_lower: Vec<char> = needle.to_lowercase().chars().collect();
    let h_chars: Vec<char> = haystack.chars().collect();
    let h_lower: Vec<char> = haystack.to_lowercase().chars().collect();
    // Only use char-index alignment when lowercasing preserves char count (always true for ASCII/Latin).
    let use_lower = !case_sensitive && h_lower.len() == h_chars.len() && needle_lower.len() == needle_chars.len();

    let starts_word = needle_chars.first().copied().is_some_and(is_word_char);
    let ends_word = needle_chars.last().copied().is_some_and(is_word_char);

    let mut result = String::with_capacity(haystack.len());
    let mut i = 0usize;
    let n = needle_chars.len();
    while i < h_chars.len() {
        let matched = if i + n <= h_chars.len() {
            let left_ok = !starts_word || i == 0 || !is_word_char(h_chars[i - 1]);
            let right_ok = !ends_word || i + n == h_chars.len() || !is_word_char(h_chars[i + n]);
            if left_ok && right_ok {
                if use_lower {
                    h_lower[i..i + n] == needle_lower[..]
                } else if case_sensitive {
                    h_chars[i..i + n] == needle_chars[..]
                } else {
                    let slice: String = h_chars[i..i + n].iter().collect();
                    slice.eq_ignore_ascii_case(needle)
                }
            } else {
                false
            }
        } else {
            false
        };

        if matched {
            result.push_str(replacement);
            i += n;
        } else {
            result.push(h_chars[i]);
            i += 1;
        }
    }
    result
}

#[derive(Debug, Clone)]
struct WordSpan {
    /// Leading non-word punctuation (e.g. quotes, parens).
    lead: String,
    /// Core alphanumeric/hyphen/apostrophe token.
    core: String,
    /// Trailing punctuation (e.g. `,`, `.`, `?`).
    trail: String,
    /// Whitespace following this token.
    after_ws: String,
}

fn split_tokens(text: &str) -> (String, Vec<WordSpan>) {
    let mut leading_ws = String::new();
    let mut chars = text.char_indices().peekable();
    while let Some(&(_, c)) = chars.peek() {
        if c.is_whitespace() {
            leading_ws.push(c);
            chars.next();
        } else {
            break;
        }
    }

    let mut spans = Vec::new();
    while chars.peek().is_some() {
        let mut raw = String::new();
        while let Some(&(_, c)) = chars.peek() {
            if c.is_whitespace() {
                break;
            }
            raw.push(c);
            chars.next();
        }
        let mut after_ws = String::new();
        while let Some(&(_, c)) = chars.peek() {
            if !c.is_whitespace() {
                break;
            }
            after_ws.push(c);
            chars.next();
        }
        let (lead, core, trail) = peel_punct(&raw);
        spans.push(WordSpan {
            lead,
            core,
            trail,
            after_ws,
        });
    }
    (leading_ws, spans)
}

fn peel_punct(raw: &str) -> (String, String, String) {
    let chars: Vec<char> = raw.chars().collect();
    let start = chars.iter().position(|c| c.is_alphanumeric()).unwrap_or(chars.len());
    if start == chars.len() {
        return (raw.to_string(), String::new(), String::new());
    }
    let end = chars
        .iter()
        .rposition(|c| c.is_alphanumeric())
        .map(|i| i + 1)
        .unwrap_or(start);
    (
        chars[..start].iter().collect(),
        chars[start..end].iter().collect(),
        chars[end..].iter().collect(),
    )
}

fn alnum_lower(s: &str) -> String {
    s.chars()
        .filter(|c| c.is_alphanumeric())
        .flat_map(char::to_lowercase)
        .collect()
}

/// Compact Metaphone-style phonetic key for English/technical proper nouns.
/// Normalizes common ASR confusions (y/ie/ee, c/k/q, ph/f, x/ks, double
/// consonants, silent h/e, voiced/unvoiced tail stops d/t & p/b).
pub(crate) fn phonetic_key(word: &str) -> String {
    let s: Vec<char> = word
        .chars()
        .filter(|c| c.is_ascii_alphanumeric())
        .map(|c| c.to_ascii_lowercase())
        .collect();
    if s.is_empty() {
        return String::new();
    }

    let mut out = String::with_capacity(s.len());
    let mut i = 0usize;
    let n = s.len();

    while i < n {
        let c = s[i];
        let next = if i + 1 < n { Some(s[i + 1]) } else { None };
        let prev = if i > 0 { Some(s[i - 1]) } else { None };

        // Collapse immediate duplicate letters (except 'c' in 'cc')
        if prev == Some(c) && c != 'c' {
            i += 1;
            continue;
        }

        // Preserve leading vowel sound as 'a' so "Omarchy" and "March" never collide
        if i == 0 && matches!(c, 'a' | 'e' | 'i' | 'o' | 'u' | 'y') {
            out.push('a');
            i += 1;
            continue;
        }

        match c {
            'a' | 'e' | 'i' | 'o' | 'u' | 'y' => {
                // Keep final vowel indicator only for -y/-ie/-ee endings? Actually
                // dropping interior vowels makes "Voxtype" and "Voxtap" match cleanly!
                i += 1;
            }
            'p' => {
                if next == Some('h') {
                    out.push('f');
                    i += 2;
                } else {
                    out.push('p');
                    i += 1;
                }
            }
            'c' => {
                if next == Some('h') {
                    out.push('k');
                    i += 2;
                } else if matches!(next, Some('e' | 'i' | 'y')) {
                    out.push('s');
                    i += 1;
                } else {
                    out.push('k');
                    i += 1;
                }
            }
            'q' => {
                out.push('k');
                i += 1;
            }
            'k' => {
                if prev != Some('c') {
                    out.push('k');
                }
                i += 1;
            }
            'x' => {
                out.push_str("ks");
                i += 1;
            }
            'z' => {
                out.push('s');
                i += 1;
            }
            'w' | 'h' => {
                // Silent unless leading
                if i == 0 {
                    out.push(c);
                }
                i += 1;
            }
            'g' => {
                if next == Some('h') {
                    i += 2;
                } else if matches!(next, Some('e' | 'i' | 'y')) {
                    out.push('j');
                    i += 1;
                } else {
                    out.push('k');
                    i += 1;
                }
            }
            'd' => {
                out.push('t');
                i += 1;
            }
            'v' => {
                out.push('f');
                i += 1;
            }
            'b' => {
                out.push('p');
                i += 1;
            }
            other => {
                out.push(other);
                i += 1;
            }
        }
    }

    // Deduplicate adjacent identical codes produced by substitutions (e.g. ck -> kk -> k)
    let mut dedup = String::with_capacity(out.len());
    for ch in out.chars() {
        if dedup.chars().last() != Some(ch) {
            dedup.push(ch);
        }
    }
    dedup
}

/// Optimal String Alignment (Damerau-Levenshtein) distance on Unicode scalars.
pub(crate) fn damerau_levenshtein(a: &str, b: &str) -> usize {
    let a: Vec<char> = a.chars().collect();
    let b: Vec<char> = b.chars().collect();
    let la = a.len();
    let lb = b.len();
    if la == 0 {
        return lb;
    }
    if lb == 0 {
        return la;
    }
    let mut d = vec![vec![0usize; lb + 1]; la + 1];
    for i in 0..=la {
        d[i][0] = i;
    }
    for j in 0..=lb {
        d[0][j] = j;
    }
    for i in 1..=la {
        for j in 1..=lb {
            let cost = usize::from(a[i - 1] != b[j - 1]);
            let mut val = (d[i - 1][j] + 1)
                .min(d[i][j - 1] + 1)
                .min(d[i - 1][j - 1] + cost);
            if i > 1 && j > 1 && a[i - 1] == b[j - 2] && a[i - 2] == b[j - 1] {
                val = val.min(d[i - 2][j - 2] + 1);
            }
            d[i][j] = val;
        }
    }
    d[la][lb]
}

fn is_common_word(lower: &str) -> bool {
    // High-frequency English words that must never be fuzzy-rewritten into a
    // vocabulary term (exact case-insensitive match is still allowed if the
    // user explicitly put the word in `terms`).
    matches!(
        lower,
        "about" | "above" | "after" | "again" | "against" | "almost" | "alone" | "along"
            | "already" | "also" | "always" | "among" | "another" | "answer" | "around"
            | "because" | "become" | "before" | "begin" | "behind" | "being" | "below"
            | "between" | "better" | "black" | "bring" | "build" | "built" | "called"
            | "cannot" | "cause" | "change" | "check" | "child" | "clear" | "close" | "cloud"
            | "comes" | "could" | "count" | "country" | "course" | "craft" | "create"
            | "doing" | "done" | "down" | "during" | "early" | "earth" | "either" | "email"
            | "empty" | "enough" | "enter" | "error" | "every" | "exact" | "exist" | "extra"
            | "false" | "family" | "field" | "files" | "final" | "first" | "flare" | "focus"
            | "force" | "found" | "frame" | "front" | "fully" | "funny" | "given" | "gives"
            | "going" | "goods" | "grand" | "grant" | "great" | "green" | "group" | "guard"
            | "guess" | "hands" | "happy" | "having" | "heard" | "heart" | "heavy" | "hello"
            | "helps" | "hence" | "heres" | "hours" | "house" | "human" | "ideas" | "image"
            | "index" | "inner" | "input" | "issue" | "items" | "keeps" | "known" | "knows"
            | "label" | "large" | "later" | "laugh" | "layer" | "learn" | "least" | "leave"
            | "legal" | "level" | "light" | "limit" | "lines" | "links" | "lists" | "lived"
            | "lives" | "local" | "logic" | "looks" | "loose" | "lower" | "lucky" | "lunch"
            | "major" | "maker" | "makes" | "march" | "match" | "matter" | "maybe" | "means"
            | "meant" | "media" | "meets" | "metal" | "meter" | "might" | "minor" | "minus"
            | "mixed" | "model" | "modes" | "money" | "month" | "moral" | "motor" | "mount"
            | "mouse" | "mouth" | "moved" | "moves" | "movie" | "music" | "named" | "names"
            | "needs" | "never" | "newly" | "night" | "noise" | "normal" | "north" | "noted"
            | "notes" | "novel" | "nurse" | "occur" | "ocean" | "offer" | "often" | "older"
            | "opens" | "order" | "other" | "ought" | "outer" | "owned" | "owner" | "pages"
            | "paint" | "panel" | "paper" | "parts" | "party" | "patch" | "paths" | "pause"
            | "peace" | "phase" | "phone" | "photo" | "piece" | "pilot" | "pitch" | "place"
            | "plain" | "plane" | "plans" | "plant" | "plate" | "plays" | "point" | "ports"
            | "power" | "press" | "price" | "prime" | "print" | "prior" | "prize" | "probe"
            | "proof" | "proud" | "prove" | "proxy" | "pulse" | "query" | "queue" | "quick"
            | "quiet" | "quite" | "quote" | "radio" | "raise" | "range" | "rapid" | "ratio"
            | "reach" | "react" | "reads" | "ready" | "refer" | "relay" | "reply" | "reset"
            | "retry" | "right" | "river" | "robot" | "rough" | "round" | "route" | "royal"
            | "rules" | "rural" | "scale" | "scene" | "scope" | "score" | "sense" | "serve"
            | "setup" | "seven" | "shall" | "shape" | "share" | "sharp" | "sheet" | "shelf"
            | "shell" | "shift" | "shine" | "shirt" | "shock" | "shoot" | "short" | "shown"
            | "shows" | "sides" | "sight" | "signs" | "since" | "sixth" | "sixty" | "sized"
            | "sizes" | "skill" | "sleep" | "slice" | "slide" | "small" | "smart" | "smile"
            | "smoke" | "solid" | "solve" | "sorry" | "sound" | "south" | "space" | "spare"
            | "speak" | "speed" | "spend" | "spent" | "split" | "spoke" | "sport" | "spots"
            | "stack" | "staff" | "stage" | "stake" | "stand" | "start" | "state" | "stays"
            | "steam" | "steel" | "stick" | "still" | "stock" | "stone" | "stood" | "stops"
            | "store" | "storm" | "story" | "strip" | "stuck" | "study" | "stuff" | "style"
            | "sugar" | "suite" | "super" | "sweet" | "table" | "taken" | "takes" | "talks"
            | "tasks" | "taste" | "taxes" | "teach" | "teams" | "tears" | "teeth" | "tells"
            | "terms" | "tests" | "thank" | "their" | "theme" | "there" | "these" | "thick"
            | "thing" | "think" | "third" | "those" | "three" | "threw" | "throw" | "tight"
            | "timed" | "timer" | "times" | "tired" | "title" | "today" | "token" | "tools"
            | "topic" | "total" | "touch" | "tough" | "tower" | "track" | "trade" | "trail"
            | "train" | "trait" | "trash" | "treat" | "trees" | "trend" | "trial" | "tribe"
            | "trick" | "tried" | "tries" | "truck" | "truly" | "trunk" | "trust" | "truth"
            | "tuned" | "turns" | "twice" | "typed" | "types" | "ultra" | "under" | "union"
            | "units" | "unity" | "until" | "upper" | "upset" | "urban" | "usage" | "users"
            | "using" | "usual" | "valid" | "value" | "video" | "views" | "viral" | "visit"
            | "vital" | "voice" | "voted" | "votes" | "waits" | "walks" | "walls" | "wants"
            | "warms" | "warns" | "waste" | "watch" | "water" | "waves" | "weeks" | "weigh"
            | "weird" | "wells" | "wheel" | "where" | "which" | "while" | "white" | "whole"
            | "whose" | "wider" | "width" | "wired" | "wires" | "woman" | "women" | "woods"
            | "words" | "works" | "world" | "worry" | "worse" | "worst" | "worth" | "would"
            | "wound" | "write" | "wrong" | "wrote" | "yards" | "years" | "yield" | "young"
            | "yours" | "youth" | "zones"
    )
}

fn single_word_fuzzy_match(cand_core: &str, term_core: &str) -> bool {
    let cand_l = alnum_lower(cand_core);
    let term_l = alnum_lower(term_core);
    if cand_l.is_empty() || term_l.is_empty() {
        return false;
    }
    // Exact case-insensitive match (fixes casing like "menad" -> "MeNAD", "omarchy" -> "Omarchy")
    if cand_l == term_l {
        return true;
    }
    // Never fuzzy-rewrite very short tokens or common English words
    let max_len = cand_l.chars().count().max(term_l.chars().count());
    if term_l.chars().count() < 5 || cand_l.chars().count() < 4 || is_common_word(&cand_l) {
        return false;
    }
    let dist = damerau_levenshtein(&cand_l, &term_l);
    let sim = 1.0 - (dist as f32 / max_len as f32);

    // 1. High-confidence 1-character typo on longer terms (>= 6 chars)
    if max_len >= 6 && dist == 1 {
        return true;
    }

    // 2. Phonetic match + tight edit distance (e.g. "omarchie" -> "Omarchy", "voxtap" -> "Voxtype", "menat" -> "MeNAD")
    if dist <= 2 && sim >= 0.65 {
        let pk_c = phonetic_key(&cand_l);
        let pk_t = phonetic_key(&term_l);
        if pk_c.len() >= 3 && pk_c == pk_t {
            return true;
        }
    }
    false
}

/// Apply conservative phonetic + edit-distance matching for `terms`.
/// Handles:
/// 1. Multi-word terms (e.g. "Grant Thorton" -> "Grant Thornton").
/// 2. Split 2-token compounds of single-word terms (e.g. "me nad" -> "MeNAD", "vox type" -> "Voxtype").
/// 3. Single-word exact casing + phonetic/edit fuzzy matches (e.g. "omarchie" -> "Omarchy").
pub(crate) fn apply_fuzzy_terms(text: &str, terms: &[String]) -> String {
    if text.is_empty() || terms.is_empty() {
        return text.to_string();
    }

    // Deduplicate & sort longest terms first (multi-word before single-word).
    let mut seen = HashSet::new();
    let mut clean_terms: Vec<String> = Vec::new();
    for raw in terms {
        let t = raw.split_whitespace().collect::<Vec<_>>().join(" ");
        if t.is_empty() {
            continue;
        }
        let key = t.to_lowercase();
        if seen.insert(key) {
            clean_terms.push(t);
        }
    }
    clean_terms.sort_by(|a, b| {
        let wa = a.split_whitespace().count();
        let wb = b.split_whitespace().count();
        wb.cmp(&wa).then_with(|| b.len().cmp(&a.len()))
    });

    let (leading_ws, mut spans) = split_tokens(text);
    if spans.is_empty() {
        return text.to_string();
    }
    let mut locked = vec![false; spans.len()];

    // Pass 1: Multi-word terms
    for term in clean_terms.iter().filter(|t| t.contains(' ')) {
        let t_words: Vec<&str> = term.split_whitespace().collect();
        let k = t_words.len();
        if k > spans.len() {
            continue;
        }
        let term_joined = alnum_lower(term);
        let mut i = 0usize;
        while i + k <= spans.len() {
            if locked[i..i + k].iter().any(|&l| l) {
                i += 1;
                continue;
            }
            // Do not cross sentence-ending punctuation inside a multi-word span
            let crosses_sentence = spans[i..i + k - 1]
                .iter()
                .any(|s| s.trail.chars().any(|c| matches!(c, '.' | '!' | '?' | ';' | ':')));
            if crosses_sentence {
                i += 1;
                continue;
            }
            let cand_joined: String = spans[i..i + k].iter().map(|s| alnum_lower(&s.core)).collect();
            let exact = cand_joined == term_joined;
            let fuzzy_ok = if exact {
                true
            } else {
                let dist = damerau_levenshtein(&cand_joined, &term_joined);
                let max_len = cand_joined.len().max(term_joined.len());
                let sim = if max_len > 0 {
                    1.0 - (dist as f32 / max_len as f32)
                } else {
                    0.0
                };
                if dist <= 2 && sim >= 0.78 {
                    // Require every word to either match closely or match phonetically
                    spans[i..i + k].iter().zip(t_words.iter()).all(|(sp, tw)| {
                        let cl = alnum_lower(&sp.core);
                        let tl = alnum_lower(tw);
                        cl == tl
                            || damerau_levenshtein(&cl, &tl) <= 1
                            || (phonetic_key(&cl).len() >= 2 && phonetic_key(&cl) == phonetic_key(&tl))
                    })
                } else {
                    false
                }
            };

            if fuzzy_ok {
                let first_lead = spans[i].lead.clone();
                let last_trail = spans[i + k - 1].trail.clone();
                let last_ws = spans[i + k - 1].after_ws.clone();
                spans[i] = WordSpan {
                    lead: first_lead,
                    core: term.clone(),
                    trail: last_trail,
                    after_ws: last_ws,
                };
                for j in i + 1..i + k {
                    spans[j] = WordSpan {
                        lead: String::new(),
                        core: String::new(),
                        trail: String::new(),
                        after_ws: String::new(),
                    };
                }
                for l in &mut locked[i..i + k] {
                    *l = true;
                }
                i += k;
            } else {
                i += 1;
            }
        }
    }

    // Pass 2: Split 2-token compounds of single-word terms (e.g. "vox type" -> "Voxtype", "me nad" -> "MeNAD")
    for term in clean_terms.iter().filter(|t| !t.contains(' ')) {
        let term_l = alnum_lower(term);
        if term_l.chars().count() < 5 {
            continue;
        }
        let term_pk = phonetic_key(&term_l);
        let mut i = 0usize;
        while i + 1 < spans.len() {
            if locked[i] || locked[i + 1] || spans[i].core.is_empty() || spans[i + 1].core.is_empty() {
                i += 1;
                continue;
            }
            if !spans[i].trail.is_empty() || !spans[i + 1].lead.is_empty() {
                i += 1;
                continue;
            }
            let joined = format!("{}{}", alnum_lower(&spans[i].core), alnum_lower(&spans[i + 1].core));
            let matched = if joined == term_l {
                true
            } else {
                let dist = damerau_levenshtein(&joined, &term_l);
                let max_len = joined.chars().count().max(term_l.chars().count());
                let sim = 1.0 - (dist as f32 / max_len as f32);
                // Allow 1-char/phonetic split match (e.g. "vox tap" -> "Voxtype") only when both
                // tokens are short fragments and phonetic key matches tightly.
                dist <= 2 && sim >= 0.72 && term_pk.len() >= 3 && phonetic_key(&joined) == term_pk
            };
            if matched {
                let first_lead = spans[i].lead.clone();
                let last_trail = spans[i + 1].trail.clone();
                let last_ws = spans[i + 1].after_ws.clone();
                spans[i] = WordSpan {
                    lead: first_lead,
                    core: term.clone(),
                    trail: last_trail,
                    after_ws: last_ws,
                };
                spans[i + 1] = WordSpan {
                    lead: String::new(),
                    core: String::new(),
                    trail: String::new(),
                    after_ws: String::new(),
                };
                locked[i] = true;
                locked[i + 1] = true;
                i += 2;
            } else {
                i += 1;
            }
        }
    }

    // Pass 3: Single-word exact casing + phonetic/edit fuzzy matches
    for i in 0..spans.len() {
        if locked[i] || spans[i].core.is_empty() {
            continue;
        }
        for term in clean_terms.iter().filter(|t| !t.contains(' ')) {
            if single_word_fuzzy_match(&spans[i].core, term) {
                spans[i].core = term.clone();
                locked[i] = true;
                break;
            }
        }
    }

    let mut out = String::with_capacity(text.len() + 16);
    out.push_str(&leading_ws);
    for sp in spans {
        out.push_str(&sp.lead);
        out.push_str(&sp.core);
        out.push_str(&sp.trail);
        out.push_str(&sp.after_ws);
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn deterministic_replacements_respect_word_boundaries() {
        let rules = vec![
            ReplacementRule {
                source: "grant thorton".into(),
                target: "Grant Thornton".into(),
                case_sensitive: false,
                enabled: true,
            },
            ReplacementRule {
                source: "omarchie".into(),
                target: "Omarchy".into(),
                case_sensitive: false,
                enabled: true,
            },
        ];
        assert_eq!(
            apply_replacements("Met with grant thorton on omarchie.", &rules),
            "Met with Grant Thornton on Omarchy."
        );
    }

    #[test]
    fn fuzzy_matches_phonetic_splits_and_multiword_without_corrupting_common_words() {
        let terms: Vec<String> = vec![
            "Omarchy",
            "Voxtype",
            "MeNAD",
            "Tailscale",
            "SolidCraft",
            "Grant Thornton",
            "Cloudflare",
        ]
        .into_iter()
        .map(String::from)
        .collect();

        assert_eq!(
            apply_fuzzy_terms("Running vox tap on omarchie with me nad and tail scale.", &terms),
            "Running Voxtype on Omarchy with MeNAD and Tailscale."
        );
        assert_eq!(
            apply_fuzzy_terms("Called Grant Thorton about Cloudfare and SolidCroft.", &terms),
            "Called Grant Thornton about Cloudflare and SolidCraft."
        );
        // Guard against false positives on ordinary English words
        assert_eq!(
            apply_fuzzy_terms("In march the normal cloud scale craft table was solid.", &terms),
            "In march the normal cloud scale craft table was solid."
        );
    }
}
