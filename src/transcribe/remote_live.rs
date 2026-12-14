//! Real-time WebSocket streaming transcription for [`super::remote::RemoteTranscriber`].
//!
//! Speaks the `speech-gateway` `/v1/audio/live` JSON + raw PCM16 protocol
//! (backed by `gemini-transcribe-live-1` over Gemini Live API):
//!
//! - Handshake: `Authorization: Bearer <api_key>` HTTP header.
//! - Client -> Server:
//!   1. `{"type":"config","mode":"SMART"|"VERBATIM","language_codes":[...],"custom_vocabulary":[...]}`
//!   2. Binary WebSocket frames containing raw 16 kHz mono signed 16-bit LE PCM.
//!   3. `{"type":"commit"}` on end-of-audio to flush any in-flight speech.
//!   4. `{"type":"close"}` on clean shutdown.
//! - Server -> Client:
//!   - `{"type":"ready","model":"...","mode":"..."}`
//!   - `{"type":"interim","text":"..."}` (cumulative, revisable in-progress transcript)
//!   - `{"type":"final","text":"..."}` (finalized transcript)
//!   - `{"type":"turn_complete"}`
//!   - `{"type":"error","message":"..."}`
//!
//! One WebSocket connection serves an entire dictation utterance (1 RPM) while
//! [`super::remote::RemoteTranscriber::transcribe`] stays intact for batch
//! `streaming_recovery` and `voxtype transcribe <file>`.

use super::streaming::{SegmentId, StreamHandle, StreamingEvent};
use crate::config::LanguageConfig;
use crate::error::TranscribeError;
use futures_util::{SinkExt, StreamExt};
use serde::Deserialize;
use std::time::Duration;
use tokio::sync::{mpsc, oneshot};
use tokio_tungstenite::tungstenite::Message;

const SEGMENT_ID: SegmentId = 0;
/// Drain window after `samples_rx` closes when the last turn was already
/// finalized (nothing in-flight). Keeps stop-to-idle snappy (~150 ms) while
/// still catching an immediately trailing interim frame.
const DRAIN_TIMEOUT_CLEAN: Duration = Duration::from_millis(150);
/// Drain window after `samples_rx` closes when unfinalized interim text is in
/// flight waiting for a `final` frame from Gemini Live.
const DRAIN_TIMEOUT_PENDING: Duration = Duration::from_millis(700);
/// Drain window after `samples_rx` closes when no transcript has arrived yet
/// (e.g., very short utterance or silence).
const DRAIN_TIMEOUT_EMPTY: Duration = Duration::from_millis(800);
/// Gemini Live `inputAudioTranscription` often emits `final` without a trailing
/// `turn_complete`. After receiving a `final` post-commit, settle briefly for
/// any follow-up frame instead of blocking the full drain timeout.
const POST_FINAL_SETTLE: Duration = Duration::from_millis(80);
/// Upper bound on sending shutdown frames so a stalled socket never delays
/// `StreamingEvent::Ended`.
const CLOSE_FLUSH_TIMEOUT: Duration = Duration::from_millis(150);
/// Maximum backward revision (in Unicode scalar values) repaired via backspace
/// on `final`. Beyond this threshold (e.g., SMART mode polishing punctuation
/// near the start of a long sentence), we append only the newly added trailing
/// words rather than backspacing across the whole sentence.
const MAX_BACKSPACE_CHARS: usize = 24;
/// Coalesce PipeWire/ALSA micro-chunks (often 2-3 ms) into ~100 ms PCM16 frames
/// (1,600 samples * 2 bytes = 3,200 bytes @ 16 kHz mono) so we send ~10 clean
/// binary frames/sec instead of flooding the WebSocket with 400+ frames/sec.
const PCM_FRAME_BYTES: usize = 3_200;
/// Cap on pre-`ready` buffered PCM16 audio (5 seconds @ 16 kHz mono s16le).
const MAX_PRE_READY_BYTES: usize = 160_000;

/// Immutable parameters captured when starting one live WebSocket session.
#[derive(Debug, Clone)]
pub(crate) struct RemoteLiveParams {
    pub endpoint: String,
    pub model: Option<String>,
    pub mode: String,
    pub language: LanguageConfig,
    pub api_key: Option<String>,
    pub vocabulary: Vec<String>,
    pub type_partials: bool,
    pub connect_timeout: Duration,
}

#[derive(Debug, Deserialize)]
#[serde(tag = "type", rename_all = "snake_case")]
enum ServerEvent {
    Ready {
        #[serde(default)]
        model: Option<String>,
        #[serde(default)]
        mode: Option<String>,
    },
    Interim {
        #[serde(default)]
        text: String,
    },
    Final {
        #[serde(default)]
        text: String,
    },
    TurnComplete {},
    Error {
        #[serde(default)]
        message: String,
    },
    #[serde(other)]
    Unknown,
}

/// Normalize an endpoint URL for WebSocket connection (`http(s)://` -> `ws(s)://`)
/// and append `model`, `mode`, and `language` query parameters when absent.
pub(crate) fn build_live_ws_url(
    endpoint: &str,
    model: Option<&str>,
    mode: &str,
    language: &LanguageConfig,
) -> Result<String, TranscribeError> {
    let trimmed = endpoint.trim();
    let ws_raw = if let Some(rest) = trimmed.strip_prefix("https://") {
        format!("wss://{rest}")
    } else if let Some(rest) = trimmed.strip_prefix("http://") {
        format!("ws://{rest}")
    } else if trimmed.starts_with("wss://") || trimmed.starts_with("ws://") {
        trimmed.to_string()
    } else {
        return Err(TranscribeError::ConfigError(format!(
            "remote_live_endpoint must start with ws://, wss://, http://, or https://, got: {trimmed}"
        )));
    };

    let mut url = reqwest::Url::parse(&ws_raw).map_err(|e| {
        TranscribeError::ConfigError(format!("Invalid remote_live_endpoint '{trimmed}': {e}"))
    })?;

    let existing_keys: std::collections::HashSet<String> =
        url.query_pairs().map(|(k, _)| k.into_owned()).collect();

    {
        let mut pairs = url.query_pairs_mut();
        if let Some(m) = model.map(str::trim).filter(|m| !m.is_empty()) {
            if !existing_keys.contains("model") {
                pairs.append_pair("model", m);
            }
        }
        if !existing_keys.contains("mode") {
            pairs.append_pair("mode", mode);
        }
        if !language.is_auto() && !existing_keys.contains("language") {
            pairs.append_pair("language", language.primary());
        }
    }

    Ok(url.to_string())
}

/// Map short ISO-639-1 codes to the BCP-47 tags Gemini Live expects.
fn language_codes_for_config(language: &LanguageConfig) -> Vec<String> {
    if language.is_auto() {
        return Vec::new();
    }
    language
        .as_vec()
        .into_iter()
        .filter_map(|code| {
            let trimmed = code.trim();
            if trimmed.is_empty() || trimmed.eq_ignore_ascii_case("auto") {
                return None;
            }
            let mapped = match trimmed.to_ascii_lowercase().as_str() {
                "en" => "en-US",
                "en-us" => "en-US",
                "en-gb" => "en-GB",
                "en-au" => "en-AU",
                "es" => "es-ES",
                "fr" => "fr-FR",
                "de" => "de-DE",
                "it" => "it-IT",
                "pt" => "pt-BR",
                "nl" => "nl-NL",
                "ja" => "ja-JP",
                "ko" => "ko-KR",
                "zh" => "zh-CN",
                _ => trimmed,
            };
            Some(mapped.to_string())
        })
        .collect()
}

fn build_config_frame(params: &RemoteLiveParams) -> String {
    let mut obj = serde_json::json!({
        "type": "config",
        "mode": params.mode,
    });
    let lang_codes = language_codes_for_config(&params.language);
    if !lang_codes.is_empty() {
        obj["language_codes"] = serde_json::json!(lang_codes);
    }
    let vocab: Vec<&str> = params
        .vocabulary
        .iter()
        .map(|s| s.trim())
        .filter(|s| !s.is_empty())
        .take(1000)
        .collect();
    if !vocab.is_empty() {
        obj["custom_vocabulary"] = serde_json::json!(vocab);
    }
    obj.to_string()
}

fn ws_request(
    endpoint: &str,
    api_key: Option<&str>,
) -> Result<tokio_tungstenite::tungstenite::handshake::client::Request, TranscribeError> {
    use tokio_tungstenite::tungstenite::client::IntoClientRequest;
    use tokio_tungstenite::tungstenite::http::HeaderValue;

    let mut request = endpoint.into_client_request().map_err(|e| {
        TranscribeError::InferenceFailed(format!("Remote live: bad WebSocket URL {endpoint}: {e}"))
    })?;
    if let Some(key) = api_key.map(str::trim).filter(|k| !k.is_empty()) {
        let mut auth = HeaderValue::from_str(&format!("Bearer {key}")).map_err(|_| {
            TranscribeError::ConfigError(
                "Remote API key contains characters that can't be sent in an HTTP header. \
                 Check [whisper] remote_api_key or VOXTYPE_WHISPER_API_KEY."
                    .into(),
            )
        })?;
        auth.set_sensitive(true);
        request.headers_mut().insert("Authorization", auth);
    }
    Ok(request)
}

fn f32_to_i16(s: f32) -> i16 {
    (s.clamp(-1.0, 1.0) * i16::MAX as f32).round() as i16
}

fn f32_to_s16le_bytes(samples: &[f32]) -> Vec<u8> {
    let mut out = Vec::with_capacity(samples.len() * 2);
    for &s in samples {
        out.extend_from_slice(&f32_to_i16(s).to_le_bytes());
    }
    out
}

fn common_prefix_char_count(a: &str, b: &str) -> usize {
    a.chars().zip(b.chars()).take_while(|(x, y)| x == y).count()
}

/// Stable prefix shared by two consecutive `interim` frames.
///
/// - When both frames are identical, the entire string is considered stable
///   (two consecutive updates agreed on the final word).
/// - When they differ, trim the common prefix back to the last word boundary
///   so an unstable in-flight word (e.g. "Voxite" -> "VoxDite") is never typed
///   half-way.
fn stable_word_prefix<'a>(prev: &str, curr: &'a str) -> &'a str {
    if prev == curr {
        return curr;
    }
    let lcp_bytes = prev
        .char_indices()
        .zip(curr.char_indices())
        .take_while(|((_, a), (_, b))| a == b)
        .last()
        .map(|((_, _), (idx, ch))| idx + ch.len_utf8())
        .unwrap_or(0);

    if lcp_bytes == 0 {
        return "";
    }

    // If the entire `prev` matches and `curr` continues at a word boundary
    // (whitespace or punctuation), all of `prev` is stable.
    if lcp_bytes == prev.len() {
        if let Some(next_ch) = curr[lcp_bytes..].chars().next() {
            if next_ch.is_whitespace() || matches!(next_ch, '.' | ',' | '!' | '?' | ';' | ':') {
                return &curr[..lcp_bytes];
            }
        }
    }

    // Otherwise back up to the last whitespace inside the common prefix so we
    // never emit a partial word fragment.
    let prefix = &curr[..lcp_bytes];
    match prefix.rfind(char::is_whitespace) {
        Some(ws_idx) => prefix[..ws_idx].trim_end(),
        None => "",
    }
}

fn normalize_word(tok: &str) -> String {
    tok.chars()
        .filter(|c| c.is_alphanumeric())
        .flat_map(char::to_lowercase)
        .collect()
}

/// Extract only the newly added trailing words from `final_text` relative to
/// `typed` when SMART mode polished punctuation/casing earlier in a long
/// utterance (avoiding a disruptive multi-dozen-char backspace rewind).
fn extract_word_suffix(typed: &str, final_text: &str) -> String {
    let typed_words: Vec<String> = typed
        .split_whitespace()
        .map(normalize_word)
        .filter(|w| !w.is_empty())
        .collect();
    if typed_words.is_empty() {
        return final_text.to_string();
    }

    let mut final_spans: Vec<(usize, String)> = Vec::new();
    let mut byte_pos = 0usize;
    for raw in final_text.split_whitespace() {
        if let Some(rel) = final_text[byte_pos..].find(raw) {
            let start = byte_pos + rel;
            byte_pos = start + raw.len();
            let norm = normalize_word(raw);
            if !norm.is_empty() {
                final_spans.push((start, norm));
            }
        }
    }

    if final_spans.len() <= typed_words.len() {
        return String::new();
    }

    // Align from the end of `typed_words` (matching the last 1-3 words when
    // possible, otherwise falling back to word count).
    let tail_len = typed_words.len().min(3);
    let needle = &typed_words[typed_words.len() - tail_len..];
    let mut cut_word_idx = typed_words.len();
    for i in (0..=final_spans.len().saturating_sub(tail_len)).rev() {
        let matches = (0..tail_len).all(|k| final_spans[i + k].1 == needle[k]);
        if matches && i + tail_len >= typed_words.len().saturating_sub(3) {
            cut_word_idx = i + tail_len;
            break;
        }
    }

    if cut_word_idx >= final_spans.len() {
        return String::new();
    }

    let suffix_start = final_spans[cut_word_idx].0;
    let raw_suffix = &final_text[suffix_start..];
    if raw_suffix.is_empty() {
        return String::new();
    }
    let needs_space = !typed.ends_with(char::is_whitespace)
        && !raw_suffix.starts_with(|c: char| matches!(c, '.' | ',' | '!' | '?' | ';' | ':'));
    if needs_space {
        format!(" {raw_suffix}")
    } else {
        raw_suffix.to_string()
    }
}

fn starts_with_closing_punct(s: &str) -> bool {
    s.starts_with(|c: char| matches!(c, '.' | ',' | '!' | '?' | ';' | ':'))
}

/// Reconciles `speech-gateway` `interim` and `final` events into incremental
/// Voxtype [`StreamingEvent`]s with smooth typing and bounded backspaces.
#[derive(Debug, Default)]
pub(crate) struct LiveReconciler {
    /// Text already finalized in earlier turns of this session.
    committed_prefix: String,
    /// Provisional text already typed for the current in-flight turn.
    typed_partial: String,
    /// Previous raw `interim` text for the current turn (stability gate).
    prev_interim: Option<String>,
    /// Whether any text has been emitted in this session.
    has_output: bool,
}

impl LiveReconciler {
    pub(crate) fn has_output(&self) -> bool {
        self.has_output
    }

    pub(crate) fn has_pending(&self) -> bool {
        self.prev_interim.is_some() || !self.typed_partial.is_empty()
    }

    /// Strip `committed_prefix` if the server sends cumulative multi-turn text.
    fn strip_committed<'a>(&self, raw: &'a str) -> &'a str {
        let trimmed = raw.trim();
        if !self.committed_prefix.is_empty() {
            if let Some(rest) = trimmed.strip_prefix(self.committed_prefix.as_str()) {
                return rest.trim_start();
            }
        }
        trimmed
    }

    fn with_turn_separator(&self, turn_text: &str) -> String {
        if turn_text.is_empty() {
            return String::new();
        }
        if self.has_output
            && self.typed_partial.is_empty()
            && !self.committed_prefix.ends_with(char::is_whitespace)
            && !starts_with_closing_punct(turn_text)
        {
            format!(" {turn_text}")
        } else {
            turn_text.to_string()
        }
    }

    pub(crate) fn on_interim(&mut self, raw: &str, type_partials: bool) -> Vec<StreamingEvent> {
        let turn_text = self.strip_committed(raw);
        if turn_text.is_empty() {
            return Vec::new();
        }

        let mut events = Vec::new();
        if type_partials {
            if let Some(prev) = self.prev_interim.as_deref() {
                let stable = stable_word_prefix(prev, turn_text);
                if !stable.is_empty() {
                    let candidate = if self.typed_partial.is_empty() {
                        self.with_turn_separator(stable)
                    } else if self.typed_partial.starts_with(' ') && !stable.starts_with(' ') {
                        format!(" {stable}")
                    } else {
                        stable.to_string()
                    };

                    if candidate.starts_with(&self.typed_partial)
                        && candidate.len() > self.typed_partial.len()
                    {
                        let delta = candidate[self.typed_partial.len()..].to_string();
                        self.typed_partial = candidate;
                        self.has_output = true;
                        events.push(StreamingEvent::Partial {
                            text: delta,
                            segment_id: SEGMENT_ID,
                        });
                    }
                }
            }
        }

        self.prev_interim = Some(turn_text.to_string());
        events
    }

    pub(crate) fn on_final(&mut self, raw: &str) -> Vec<StreamingEvent> {
        let turn_clean = self.strip_committed(raw);
        if turn_clean.is_empty() {
            return Vec::new();
        }

        let turn_final = if self.typed_partial.is_empty() {
            self.with_turn_separator(turn_clean)
        } else if self.typed_partial.starts_with(' ') && !turn_clean.starts_with(' ') {
            format!(" {turn_clean}")
        } else {
            turn_clean.to_string()
        };

        let mut events = Vec::new();
        if turn_final.starts_with(&self.typed_partial) {
            let delta = turn_final[self.typed_partial.len()..].to_string();
            if !delta.is_empty() || !self.typed_partial.is_empty() {
                events.push(StreamingEvent::Final {
                    text: delta,
                    segment_id: SEGMENT_ID,
                });
            }
        } else if self.typed_partial.starts_with(&turn_final) {
            let backspace = self.typed_partial.chars().count() - turn_final.chars().count();
            if backspace <= MAX_BACKSPACE_CHARS {
                events.push(StreamingEvent::Replace {
                    backspace,
                    text: String::new(),
                    segment_id: SEGMENT_ID,
                });
            } else {
                events.push(StreamingEvent::Final {
                    text: String::new(),
                    segment_id: SEGMENT_ID,
                });
            }
        } else {
            let lcp_chars = common_prefix_char_count(&self.typed_partial, &turn_final);
            let backspace = self.typed_partial.chars().count() - lcp_chars;
            if backspace <= MAX_BACKSPACE_CHARS {
                let final_tail: String = turn_final.chars().skip(lcp_chars).collect();
                events.push(StreamingEvent::Replace {
                    backspace,
                    text: final_tail,
                    segment_id: SEGMENT_ID,
                });
            } else {
                let suffix = extract_word_suffix(&self.typed_partial, &turn_final);
                events.push(StreamingEvent::Final {
                    text: suffix,
                    segment_id: SEGMENT_ID,
                });
            }
        }

        if !self.committed_prefix.is_empty()
            && !self.committed_prefix.ends_with(char::is_whitespace)
            && !starts_with_closing_punct(turn_clean)
        {
            self.committed_prefix.push(' ');
        }
        self.committed_prefix.push_str(turn_clean);
        self.typed_partial.clear();
        self.prev_interim = None;
        self.has_output = true;
        events
    }

    /// Flush any remaining unfinalized interim text if the stream ended before
    /// a `final` frame arrived.
    pub(crate) fn flush_pending(&mut self) -> Vec<StreamingEvent> {
        if let Some(pending) = self.prev_interim.take() {
            if !pending.is_empty() {
                return self.on_final(&pending);
            }
        }
        if !self.typed_partial.is_empty() {
            self.typed_partial.clear();
            return vec![StreamingEvent::Final {
                text: String::new(),
                segment_id: SEGMENT_ID,
            }];
        }
        Vec::new()
    }
}

pub(crate) fn start_remote_live_stream(
    params: RemoteLiveParams,
    samples_rx: mpsc::Receiver<Vec<f32>>,
) -> Result<StreamHandle, TranscribeError> {
    let url = build_live_ws_url(
        &params.endpoint,
        params.model.as_deref(),
        &params.mode,
        &params.language,
    )?;
    let request = ws_request(&url, params.api_key.as_deref())?;
    let config_frame = build_config_frame(&params);

    let (events_tx, events_rx) = mpsc::channel::<StreamingEvent>(64);
    let (cancel_tx, cancel_rx) = oneshot::channel::<()>();

    let task = tokio::spawn(async move {
        run_live_session(
            request,
            config_frame,
            params.type_partials,
            params.connect_timeout,
            samples_rx,
            events_tx,
            cancel_rx,
        )
        .await
    });

    Ok(StreamHandle {
        events: events_rx,
        cancel: cancel_tx,
        task,
    })
}

fn drain_timeout_for(reconciler: &LiveReconciler) -> Duration {
    if reconciler.has_pending() {
        DRAIN_TIMEOUT_PENDING
    } else if reconciler.has_output() {
        DRAIN_TIMEOUT_CLEAN
    } else {
        DRAIN_TIMEOUT_EMPTY
    }
}

async fn send_fatal(events_tx: &mpsc::Sender<StreamingEvent>, msg: String) {
    let _ = events_tx
        .send(StreamingEvent::Error(TranscribeError::RemoteError(msg)))
        .await;
    let _ = events_tx.send(StreamingEvent::Ended).await;
}

async fn run_live_session(
    request: tokio_tungstenite::tungstenite::handshake::client::Request,
    config_frame: String,
    type_partials: bool,
    connect_timeout: Duration,
    mut samples_rx: mpsc::Receiver<Vec<f32>>,
    events_tx: mpsc::Sender<StreamingEvent>,
    mut cancel_rx: oneshot::Receiver<()>,
) -> Result<(), TranscribeError> {
    let ws_result =
        tokio::time::timeout(connect_timeout, tokio_tungstenite::connect_async(request)).await;
    let ws_stream = match ws_result {
        Ok(Ok((s, _))) => s,
        Ok(Err(e)) => {
            send_fatal(&events_tx, format!("Remote live: WS connect failed: {e}")).await;
            return Ok(());
        }
        Err(_) => {
            send_fatal(&events_tx, "Remote live: WS connect timeout".into()).await;
            return Ok(());
        }
    };

    let (mut write, mut read) = ws_stream.split();

    tracing::debug!(target: "voxtype::remote_live::wire", "-> config {}", config_frame);
    if let Err(e) = write.send(Message::Text(config_frame)).await {
        send_fatal(
            &events_tx,
            format!("Remote live: send config failed: {e}"),
        )
        .await;
        return Ok(());
    }

    let mut reconciler = LiveReconciler::default();
    let mut pcm_buf: Vec<u8> = Vec::with_capacity(PCM_FRAME_BYTES * 2);
    let mut is_ready = false;
    let mut samples_closed = false;
    let mut sent_commit = false;
    let mut drain_deadline: Option<tokio::time::Instant> = None;

    loop {
        let drain_timer = async {
            match drain_deadline {
                Some(d) => tokio::time::sleep_until(d).await,
                None => std::future::pending::<()>().await,
            }
        };

        tokio::select! {
            biased;

            _ = &mut cancel_rx => {
                tracing::debug!("Remote live streaming session cancelled");
                let _ = write.send(Message::Text(r#"{"type":"close"}"#.into())).await;
                let _ = write.send(Message::Close(None)).await;
                return Ok(());
            }

            _ = drain_timer, if drain_deadline.is_some() => {
                for ev in reconciler.flush_pending() {
                    if events_tx.send(ev).await.is_err() {
                        break;
                    }
                }
                tracing::debug!("Remote live: drain settled (has_output={})", reconciler.has_output());
                break;
            }

            chunk = samples_rx.recv(), if !samples_closed => {
                match chunk {
                    Some(c) if !c.is_empty() => {
                        let bytes = f32_to_s16le_bytes(&c);
                        pcm_buf.extend_from_slice(&bytes);
                        if is_ready {
                            while pcm_buf.len() >= PCM_FRAME_BYTES {
                                let frame: Vec<u8> = pcm_buf.drain(..PCM_FRAME_BYTES).collect();
                                if let Err(e) = write.send(Message::Binary(frame)).await {
                                    send_fatal(&events_tx, format!("Remote live: send audio failed: {e}")).await;
                                    return Ok(());
                                }
                            }
                        } else if pcm_buf.len() > MAX_PRE_READY_BYTES {
                            let excess = pcm_buf.len() - MAX_PRE_READY_BYTES;
                            // Keep 2-byte PCM16 sample alignment
                            let drop_bytes = excess + (excess % 2);
                            pcm_buf.drain(..drop_bytes.min(pcm_buf.len()));
                        }
                    }
                    Some(_) => {}
                    None => {
                        samples_closed = true;
                        if is_ready && !sent_commit {
                            // Flush any remaining buffered PCM16 bytes before commit.
                            while !pcm_buf.is_empty() {
                                let take = pcm_buf.len().min(PCM_FRAME_BYTES);
                                let frame: Vec<u8> = pcm_buf.drain(..take).collect();
                                if let Err(e) = write.send(Message::Binary(frame)).await {
                                    tracing::warn!("Remote live: tail audio send failed: {}", e);
                                    break;
                                }
                            }
                            sent_commit = true;
                            if let Err(e) = write.send(Message::Text(r#"{"type":"commit"}"#.into())).await {
                                tracing::warn!("Remote live: commit send failed: {}", e);
                            }
                            let timeout = drain_timeout_for(&reconciler);
                            drain_deadline = Some(tokio::time::Instant::now() + timeout);
                            tracing::debug!(
                                "Remote live: sent commit; draining (timeout {}ms, pending={}, has_output={})",
                                timeout.as_millis(),
                                reconciler.has_pending(),
                                reconciler.has_output(),
                            );
                        } else if !is_ready {
                            // Arm drain deadline even if `ready` hasn't arrived yet so we never hang.
                            let timeout = drain_timeout_for(&reconciler);
                            drain_deadline = Some(tokio::time::Instant::now() + timeout);
                        }
                    }
                }
            }

            msg = read.next() => {
                let msg = match msg {
                    Some(Ok(m)) => m,
                    Some(Err(e)) => {
                        if samples_closed && reconciler.has_output() {
                            for ev in reconciler.flush_pending() {
                                let _ = events_tx.send(ev).await;
                            }
                            break;
                        }
                        send_fatal(&events_tx, format!("Remote live: WS error: {e}")).await;
                        return Ok(());
                    }
                    None => {
                        for ev in reconciler.flush_pending() {
                            let _ = events_tx.send(ev).await;
                        }
                        break;
                    }
                };

                match msg {
                    Message::Text(raw) => {
                        tracing::debug!(target: "voxtype::remote_live::wire", "<- {}", raw);
                        let parsed: ServerEvent = match serde_json::from_str(&raw) {
                            Ok(ev) => ev,
                            Err(e) => {
                                tracing::debug!("Remote live: unparseable frame ({}): {}", e, raw);
                                continue;
                            }
                        };
                        match parsed {
                            ServerEvent::Ready { model, mode } => {
                                is_ready = true;
                                tracing::info!(
                                    "Remote live ready: model={:?} mode={:?} (buffered_bytes={})",
                                    model,
                                    mode,
                                    pcm_buf.len()
                                );
                                // Flush buffered pre-ready audio in PCM_FRAME_BYTES frames.
                                while pcm_buf.len() >= PCM_FRAME_BYTES {
                                    let frame: Vec<u8> = pcm_buf.drain(..PCM_FRAME_BYTES).collect();
                                    if let Err(e) = write.send(Message::Binary(frame)).await {
                                        send_fatal(&events_tx, format!("Remote live: send audio failed: {e}")).await;
                                        return Ok(());
                                    }
                                }
                                // If capture already closed before `ready`, flush tail + commit now.
                                if samples_closed && !sent_commit {
                                    if !pcm_buf.is_empty() {
                                        let frame = std::mem::take(&mut pcm_buf);
                                        if let Err(e) = write.send(Message::Binary(frame)).await {
                                            tracing::warn!("Remote live: tail audio send failed: {}", e);
                                        }
                                    }
                                    sent_commit = true;
                                    if let Err(e) = write.send(Message::Text(r#"{"type":"commit"}"#.into())).await {
                                        tracing::warn!("Remote live: commit send failed: {}", e);
                                    }
                                    drain_deadline = Some(
                                        tokio::time::Instant::now()
                                            + drain_timeout_for(&reconciler),
                                    );
                                }
                            }
                            ServerEvent::Interim { text } => {
                                for ev in reconciler.on_interim(&text, type_partials) {
                                    if events_tx.send(ev).await.is_err() {
                                        let _ = write.send(Message::Close(None)).await;
                                        return Ok(());
                                    }
                                }
                                if samples_closed && reconciler.has_pending() {
                                    drain_deadline = Some(
                                        tokio::time::Instant::now() + DRAIN_TIMEOUT_PENDING,
                                    );
                                }
                            }
                            ServerEvent::Final { text } => {
                                for ev in reconciler.on_final(&text) {
                                    if events_tx.send(ev).await.is_err() {
                                        let _ = write.send(Message::Close(None)).await;
                                        return Ok(());
                                    }
                                }
                                if samples_closed {
                                    drain_deadline =
                                        Some(tokio::time::Instant::now() + POST_FINAL_SETTLE);
                                }
                            }
                            ServerEvent::TurnComplete {} => {
                                if samples_closed {
                                    for ev in reconciler.flush_pending() {
                                        let _ = events_tx.send(ev).await;
                                    }
                                    break;
                                }
                            }
                            ServerEvent::Error { message } => {
                                send_fatal(
                                    &events_tx,
                                    format!("Remote live server error: {message}"),
                                )
                                .await;
                                let _ = write.send(Message::Close(None)).await;
                                return Ok(());
                            }
                            ServerEvent::Unknown => {}
                        }
                    }
                    Message::Close(_) => {
                        for ev in reconciler.flush_pending() {
                            let _ = events_tx.send(ev).await;
                        }
                        break;
                    }
                    Message::Ping(payload) => {
                        let _ = write.send(Message::Pong(payload)).await;
                    }
                    _ => {}
                }
            }
        }
    }

    let _ = tokio::time::timeout(
        CLOSE_FLUSH_TIMEOUT,
        write.send(Message::Text(r#"{"type":"close"}"#.into())),
    )
    .await;
    let _ = tokio::time::timeout(CLOSE_FLUSH_TIMEOUT, write.send(Message::Close(None))).await;
    let _ = events_tx.send(StreamingEvent::Ended).await;
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn build_live_ws_url_upgrades_scheme_and_appends_params() {
        let lang = LanguageConfig::Single("en".into());
        let url = build_live_ws_url(
            "https://dictation.cdslash.com/v1/audio/live",
            Some("gemini-transcribe-live-1"),
            "SMART",
            &lang,
        )
        .unwrap();
        assert_eq!(
            url,
            "wss://dictation.cdslash.com/v1/audio/live?model=gemini-transcribe-live-1&mode=SMART&language=en"
        );
    }

    #[test]
    fn build_live_ws_url_preserves_existing_query_params_and_skips_auto_language() {
        let lang = LanguageConfig::Single("auto".into());
        let url = build_live_ws_url(
            "wss://dictation.cdslash.com/v1/audio/live?mode=VERBATIM",
            Some("gemini-transcribe-live-1"),
            "SMART",
            &lang,
        )
        .unwrap();
        assert_eq!(
            url,
            "wss://dictation.cdslash.com/v1/audio/live?mode=VERBATIM&model=gemini-transcribe-live-1"
        );
    }

    #[test]
    fn reconciler_types_stable_interims_and_avoids_massive_backspace_on_smart_polish() {
        let mut r = LiveReconciler::default();

        // First interim: held until second frame confirms
        assert!(r.on_interim("Hello", true).is_empty());

        // Second identical interim: types "Hello"
        let evs = r.on_interim("Hello", true);
        assert_eq!(evs.len(), 1);
        assert!(matches!(&evs[0], StreamingEvent::Partial { text, .. } if text == "Hello"));

        // Advancing with unstable trailing word: types stable words only
        let evs = r.on_interim("Hello world, this is a live streaming test on Voxite", true);
        assert!(evs.is_empty()); // prev was "Hello", next char is ' ' so wait: "Hello" already typed!

        let evs = r.on_interim("Hello world, this is a live streaming test on VoxDite", true);
        assert_eq!(evs.len(), 1);
        assert!(
            matches!(&evs[0], StreamingEvent::Partial { text, .. } if text == " world, this is a live streaming test on"),
            "got: {evs:?}"
        );

        // Final polishes punctuation far back (", this" -> ". This") and adds " Voxtype."
        let evs = r.on_final("Hello world. This is a live streaming test on Voxtype.");
        assert_eq!(evs.len(), 1);
        assert!(
            matches!(&evs[0], StreamingEvent::Final { text, .. } if text == " Voxtype."),
            "expected suffix append instead of massive backspace, got: {evs:?}"
        );
    }

    #[test]
    fn reconciler_uses_replace_for_small_tail_correction() {
        let mut r = LiveReconciler::default();
        assert!(r.on_interim("Hello VoxDite", true).is_empty());
        let evs = r.on_interim("Hello VoxDite", true);
        assert!(matches!(&evs[0], StreamingEvent::Partial { text, .. } if text == "Hello VoxDite"));

        let evs = r.on_final("Hello Voxtype.");
        assert_eq!(evs.len(), 1);
        assert!(
            matches!(&evs[0], StreamingEvent::Replace { backspace: 4, text, .. } if text == "type."),
            "got: {evs:?}"
        );
    }

    #[test]
    fn reconciler_handles_multi_turn_separator() {
        let mut r = LiveReconciler::default();
        let evs = r.on_final("First sentence.");
        assert!(matches!(&evs[0], StreamingEvent::Final { text, .. } if text == "First sentence."));

        assert!(r.on_interim("Second", true).is_empty());
        let evs = r.on_interim("Second", true);
        assert!(matches!(&evs[0], StreamingEvent::Partial { text, .. } if text == " Second"));

        let evs = r.on_final("Second sentence.");
        assert!(matches!(&evs[0], StreamingEvent::Final { text, .. } if text == " sentence."));
    }

    #[tokio::test]
    async fn loopback_ws_streams_pcm_and_emits_live_events() {
        let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let addr = listener.local_addr().unwrap();

        let server = tokio::spawn(async move {
            let (stream, _) = listener.accept().await.unwrap();
            let mut got_auth = String::new();
            let ws = tokio_tungstenite::accept_hdr_async(
                stream,
                |req: &tokio_tungstenite::tungstenite::handshake::server::Request,
                 resp: tokio_tungstenite::tungstenite::handshake::server::Response| {
                    if let Some(v) = req.headers().get("authorization") {
                        got_auth = v.to_str().unwrap_or("").to_string();
                    }
                    Ok(resp)
                },
            )
            .await
            .unwrap();
            assert_eq!(got_auth, "Bearer test-live-key");

            let (mut write, mut read) = ws.split();
            // Expect config frame first
            let cfg_msg = read.next().await.unwrap().unwrap();
            let cfg_json: serde_json::Value =
                serde_json::from_str(cfg_msg.to_text().unwrap()).unwrap();
            assert_eq!(cfg_json["type"], "config");
            assert_eq!(cfg_json["mode"], "SMART");
            write
                .send(Message::Text(
                    r#"{"type":"ready","model":"gemini-transcribe-live-1","mode":"SMART"}"#.into(),
                ))
                .await
                .unwrap();

            // Expect one coalesced 100ms PCM frame (PCM_FRAME_BYTES = 3200)
            let audio_msg = read.next().await.unwrap().unwrap();
            assert!(matches!(audio_msg, Message::Binary(ref b) if b.len() == PCM_FRAME_BYTES));

            write
                .send(Message::Text(r#"{"type":"interim","text":"Hello"}"#.into()))
                .await
                .unwrap();
            write
                .send(Message::Text(r#"{"type":"interim","text":"Hello"}"#.into()))
                .await
                .unwrap();

            // Expect remaining tail PCM frame flushed before commit on samples_rx close
            let tail_msg = read.next().await.unwrap().unwrap();
            assert!(matches!(tail_msg, Message::Binary(ref b) if b.len() == 320));

            let commit_msg = read.next().await.unwrap().unwrap();
            assert!(commit_msg.to_text().unwrap().contains("\"commit\""));
            write
                .send(Message::Text(
                    r#"{"type":"final","text":"Hello world."}"#.into(),
                ))
                .await
                .unwrap();
        });

        let (samples_tx, samples_rx) = mpsc::channel(32);
        let params = RemoteLiveParams {
            endpoint: format!("ws://{addr}/v1/audio/live"),
            model: Some("gemini-transcribe-live-1".into()),
            mode: "SMART".into(),
            language: LanguageConfig::Single("en".into()),
            api_key: Some("test-live-key".into()),
            vocabulary: vec!["Voxtype".into()],
            type_partials: true,
            connect_timeout: Duration::from_secs(5),
        };

        let mut handle = start_remote_live_stream(params, samples_rx).unwrap();
        // Send 11 small chunks (10 * 160 = 1600 samples = 3200 bytes -> 1 frame, plus 160-sample tail)
        for _ in 0..11 {
            samples_tx.send(vec![0.0f32; 160]).await.unwrap();
        }

        let first = handle.events.recv().await.unwrap();
        assert!(matches!(first, StreamingEvent::Partial { ref text, .. } if text == "Hello"));

        drop(samples_tx);

        let second = handle.events.recv().await.unwrap();
        assert!(matches!(second, StreamingEvent::Final { ref text, .. } if text == " world."));

        let ended = handle.events.recv().await.unwrap();
        assert!(matches!(ended, StreamingEvent::Ended));

        server.await.unwrap();
    }

    #[tokio::test]
    async fn loopback_ws_closes_fast_when_already_finalized() {
        let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let addr = listener.local_addr().unwrap();

        let server = tokio::spawn(async move {
            let (stream, _) = listener.accept().await.unwrap();
            let ws = tokio_tungstenite::accept_async(stream).await.unwrap();
            let (mut write, mut read) = ws.split();

            // Consume config frame and send ready
            let _ = read.next().await.unwrap().unwrap();
            write
                .send(Message::Text(
                    r#"{"type":"ready","model":"gemini-transcribe-live-1","mode":"SMART"}"#.into(),
                ))
                .await
                .unwrap();

            // Consume one audio frame and immediately send Final (simulating a
            // user who paused before toggling dictation off).
            let _ = read.next().await.unwrap().unwrap();
            write
                .send(Message::Text(
                    r#"{"type":"final","text":"All done."}"#.into(),
                ))
                .await
                .unwrap();

            // After commit arrives, send nothing (no turn_complete) and wait
            // for the client's clean close frame.
            while let Some(Ok(msg)) = read.next().await {
                if matches!(msg, Message::Close(_)) {
                    break;
                }
            }
        });

        let (samples_tx, samples_rx) = mpsc::channel(16);
        let params = RemoteLiveParams {
            endpoint: format!("ws://{addr}/v1/audio/live"),
            model: Some("gemini-transcribe-live-1".into()),
            mode: "SMART".into(),
            language: LanguageConfig::Single("en".into()),
            api_key: None,
            vocabulary: vec![],
            type_partials: true,
            connect_timeout: Duration::from_secs(5),
        };

        let mut handle = start_remote_live_stream(params, samples_rx).unwrap();
        samples_tx.send(vec![0.0f32; 1600]).await.unwrap();

        let final_ev = handle.events.recv().await.unwrap();
        assert!(matches!(final_ev, StreamingEvent::Final { ref text, .. } if text == "All done."));

        let stop_at = std::time::Instant::now();
        drop(samples_tx);

        let ended = handle.events.recv().await.unwrap();
        assert!(matches!(ended, StreamingEvent::Ended));
        let elapsed = stop_at.elapsed();
        assert!(
            elapsed < Duration::from_millis(500),
            "expected fast close (<500ms) when already finalized, took {elapsed:?}"
        );

        server.await.unwrap();
    }
}
