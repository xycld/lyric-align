pub mod audio;
pub mod model;
pub mod postprocess;
pub mod tokenizer;
pub mod types;
pub mod viterbi;

use std::collections::HashMap;
use std::path::Path;

pub use types::{AlignInput, AlignOutput, LyricChar, LyricLine};

use model::FRAME_MS;
use tokenizer::{is_skippable, Tokenizer};

const TOKENIZER_JSON: &str = include_str!("../assets/tokenizer.json");

/// Prevents absurdly long segments when there's a big gap between lines.
const MAX_SEGMENT_SECS: f64 = 15.0;

const EN_AVG_WORD_DUR_MS: f64 = 500.0;
const EN_SEGMENT_BUFFER_MS: f64 = 2000.0;

#[derive(Debug, thiserror::Error)]
pub enum AlignError {
    #[error("audio: {0}")]
    Audio(String),
    #[error("model: {0}")]
    Model(String),
    #[error("tokenizer: {0}")]
    Tokenizer(String),
    #[error("alignment: {0}")]
    Align(String),
}

pub struct Aligner {
    model: model::Model,
    tokenizer: Tokenizer,
}

impl Aligner {
    pub fn new(model_path: &Path) -> Result<Self, AlignError> {
        let model = model::Model::from_file(model_path)?;
        let tokenizer = Tokenizer::from_json(TOKENIZER_JSON)?;
        Ok(Self { model, tokenizer })
    }

    pub fn align(&mut self, audio_path: &Path, lyrics: &AlignInput) -> Result<AlignOutput, AlignError> {
        let samples = audio::load_audio(audio_path)?;
        self.align_raw(&samples, lyrics)
    }

    /// Per-segment inference with capped segment duration.
    pub fn align_raw(&mut self, samples: &[f32], lyrics: &AlignInput) -> Result<AlignOutput, AlignError> {
        let total_samples = samples.len();
        let sample_rate = 16000.0_f64;
        let sec_per_frame = FRAME_MS / 1000.0;

        let mut new_lines: Vec<LyricLine> = Vec::with_capacity(lyrics.lines.len());

        for (line_idx, line) in lyrics.lines.iter().enumerate() {
            if line.chars.is_empty() {
                new_lines.push(LyricLine { chars: vec![] });
                continue;
            }

            let line_start_ms = line.start_ms();
            let line_end_ms = lyrics.get_line_end_ms(line_idx);
            let line_start_sec = line_start_ms as f64 / 1000.0;
            let line_end_sec = line_end_ms as f64 / 1000.0;

            let capped_end_sec = line_end_sec.min(line_start_sec + MAX_SEGMENT_SECS);
            let capped_end_ms = (capped_end_sec * 1000.0) as i64;

            let mut content_indices: Vec<usize> = Vec::new();
            for (i, lc) in line.chars.iter().enumerate() {
                let text = lc.char.trim();
                if text.is_empty() {
                    continue;
                }
                let first_ch = text.chars().next().unwrap_or(' ');
                if !is_skippable(first_ch) {
                    content_indices.push(i);
                }
            }

            let m = content_indices.len();
            if m == 0 {
                let new_chars: Vec<LyricChar> = line
                    .chars
                    .iter()
                    .map(|lc| LyricChar {
                        char: lc.char.clone(),
                        time_ms: line_start_ms,
                    })
                    .collect();
                new_lines.push(LyricLine { chars: new_chars });
                continue;
            }

            // Any content slot with multiple ASCII letters → English (word-level)
            let is_english = content_indices.iter().any(|&ci| {
                let text = line.chars[ci].char.trim();
                text.len() > 1 && text.chars().all(|c| c.is_ascii_alphabetic() || c == '\'')
            });

            // Tighten segment cap to prevent CTC from spreading few words
            // across a long audio segment
            let (capped_end_ms, capped_end_sec) = if is_english && m > 0 {
                let estimated_dur_ms = m as f64 * EN_AVG_WORD_DUR_MS + EN_SEGMENT_BUFFER_MS;
                let tight_end_ms = line_start_ms + estimated_dur_ms as i64;
                let new_capped = capped_end_ms.min(tight_end_ms);
                (new_capped, new_capped as f64 / 1000.0)
            } else {
                (capped_end_ms, capped_end_sec)
            };

            let mut syllable_list: Vec<String> = Vec::with_capacity(m);
            let mut valid_content_indices: Vec<usize> = Vec::new();
            let mut is_english_word: Vec<bool> = Vec::new();

            if is_english {
                for &ci in &content_indices {
                    let word = line.chars[ci].char.trim();
                    if let Some(tok_str) = Tokenizer::word_to_tokens_str(word) {
                        if self.tokenizer.can_tokenize(&tok_str) {
                            syllable_list.push(tok_str);
                            valid_content_indices.push(ci);
                            is_english_word.push(true);
                        }
                    }
                }
            } else {
                for &ci in &content_indices {
                    let ch = line.chars[ci].char.chars().next().unwrap_or(' ');
                    if let Some(py) = Tokenizer::char_to_pinyin(ch) {
                        if self.tokenizer.can_tokenize(&py) {
                            // 儿化音: "儿" after another character merges with
                            // the previous syllable (e.g. "花儿" → "huar")
                            if ch == '儿' && !syllable_list.is_empty() {
                                if let Some(last_py) = syllable_list.last_mut() {
                                    if !last_py.ends_with('r') {
                                        last_py.push('r');
                                    }
                                }
                                continue;
                            }
                            syllable_list.push(py);
                            valid_content_indices.push(ci);
                            is_english_word.push(false);
                        }
                    }
                }
            }

            if syllable_list.is_empty() {
                let dur_ms = capped_end_ms - line_start_ms;
                let ts_map =
                    postprocess::uniform_timestamps(&content_indices, line_start_ms, dur_ms);
                new_lines.push(build_line_from_map(line, &ts_map, line_start_ms));
                continue;
            }

            let tokens = match self.tokenizer.tokenize_syllables(&syllable_list) {
                Ok(t) => t,
                Err(_) => {
                    let dur_ms = capped_end_ms - line_start_ms;
                    let ts_map =
                        postprocess::uniform_timestamps(&content_indices, line_start_ms, dur_ms);
                    new_lines.push(build_line_from_map(line, &ts_map, line_start_ms));
                    continue;
                }
            };

            let start_sample = (line_start_sec * sample_rate) as usize;
            let end_sample = ((capped_end_sec * sample_rate) as usize).min(total_samples);

            if end_sample <= start_sample {
                let dur_ms = capped_end_ms - line_start_ms;
                let ts_map =
                    postprocess::uniform_timestamps(&content_indices, line_start_ms, dur_ms);
                new_lines.push(build_line_from_map(line, &ts_map, line_start_ms));
                continue;
            }

            let segment = &samples[start_sample..end_sample];

            let emission = match self.model.infer(segment) {
                Ok(e) => e,
                Err(_) => {
                    let dur_ms = capped_end_ms - line_start_ms;
                    let ts_map =
                        postprocess::uniform_timestamps(&content_indices, line_start_ms, dur_ms);
                    new_lines.push(build_line_from_map(line, &ts_map, line_start_ms));
                    continue;
                }
            };

            let syllable_spans = viterbi::forced_align(&emission, &tokens);

            // Frame indices are relative to segment start; offset by line_start_ms
            let mut timestamp_map: HashMap<usize, i64> = HashMap::new();

            for (char_rank, spans) in syllable_spans
                .iter()
                .enumerate()
                .take(valid_content_indices.len().min(syllable_spans.len()))
            {
                if let Some(first_span) = spans.first() {
                    let frame = first_span.start;
                    let offset = if is_english_word.get(char_rank).copied().unwrap_or(false) {
                        postprocess::dynamic_onset_offset_english(&syllable_list[char_rank])
                    } else {
                        postprocess::dynamic_onset_offset(&syllable_list[char_rank])
                    };
                    let t_ms =
                        (line_start_ms as f64 + frame as f64 * sec_per_frame * 1000.0) as i64
                            - offset;
                    let t_ms = t_ms.max(0);
                    let ci = valid_content_indices[char_rank];
                    timestamp_map.insert(ci, t_ms);
                }
            }

            if postprocess::needs_uniform_fallback(
                &timestamp_map,
                m,
                line_start_ms,
                capped_end_ms,
            ) {
                let dur_ms = capped_end_ms - line_start_ms;
                let ts_map =
                    postprocess::uniform_timestamps(&content_indices, line_start_ms, dur_ms);
                new_lines.push(build_line_from_map(line, &ts_map, line_start_ms));
                continue;
            }

            let line_dur_ms = capped_end_ms - line_start_ms;

            postprocess::anchor_clamp(
                &mut timestamp_map,
                &valid_content_indices,
                line_start_ms,
                capped_end_ms,
                line_dur_ms,
            );

            postprocess::dead_zone_compensate(
                &mut timestamp_map,
                &valid_content_indices,
                capped_end_ms,
            );

            postprocess::enforce_monotonic(&mut timestamp_map, &valid_content_indices);

            new_lines.push(build_line_from_map(line, &timestamp_map, line_start_ms));
        }

        Ok(AlignOutput { lines: new_lines })
    }
}

/// Skippable chars inherit the last known content timestamp.
fn build_line_from_map(
    original: &LyricLine,
    timestamp_map: &HashMap<usize, i64>,
    default_ms: i64,
) -> LyricLine {
    let mut new_chars: Vec<LyricChar> = Vec::with_capacity(original.chars.len());
    let mut last_t = default_ms;

    for (i, lc) in original.chars.iter().enumerate() {
        let t = if let Some(&mapped) = timestamp_map.get(&i) {
            last_t = mapped;
            mapped
        } else {
            last_t
        };
        new_chars.push(LyricChar {
            char: lc.char.clone(),
            time_ms: t,
        });
    }

    LyricLine { chars: new_chars }
}
