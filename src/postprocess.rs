use std::collections::HashMap;

use crate::tokenizer::{has_consonant_initial, english_has_consonant_initial};

const CONSONANT_ONSET_MS: i64 = 90;
const VOWEL_ONSET_MS: i64 = 45;
const EN_CONSONANT_ONSET_MS: i64 = 40;
const EN_VOWEL_ONSET_MS: i64 = 20;
const COLLAPSE_THRESHOLD_MS: i64 = 5;
const COLLAPSE_RATIO: f64 = 0.35;
const MIN_SINGING_DUR_MS: i64 = 120;
const TAIL_MARGIN_PCT: f64 = 0.15;
const MIN_TAIL_MARGIN_MS: i64 = 60;
const DEAD_ZONE_FACTOR: f64 = 3.0;

/// CTC aligns to vowel body; consonant-initial syllables need larger backward shift.
pub fn dynamic_onset_offset(pinyin: &str) -> i64 {
    if has_consonant_initial(pinyin) {
        CONSONANT_ONSET_MS
    } else {
        VOWEL_ONSET_MS
    }
}

pub fn dynamic_onset_offset_english(word: &str) -> i64 {
    if english_has_consonant_initial(word) {
        EN_CONSONANT_ONSET_MS
    } else {
        EN_VOWEL_ONSET_MS
    }
}

pub fn needs_uniform_fallback(
    timestamp_map: &HashMap<usize, i64>,
    content_count: usize,
    line_start_ms: i64,
    line_end_ms: i64,
) -> bool {
    let line_dur_ms = line_end_ms - line_start_ms;
    let avg_char_dur = line_dur_ms / content_count.max(1) as i64;

    if content_count >= 3 {
        let mut ts_vals: Vec<i64> = timestamp_map.values().copied().collect();
        ts_vals.sort();
        let n_collapsed = ts_vals
            .windows(2)
            .filter(|w| (w[1] - w[0]).abs() < COLLAPSE_THRESHOLD_MS)
            .count();
        if n_collapsed as f64 > content_count as f64 * COLLAPSE_RATIO {
            return true;
        }
    }

    // < 120ms/char suggests prose rather than singing
    if content_count > 15 && avg_char_dur < MIN_SINGING_DUR_MS {
        return true;
    }

    false
}

pub fn anchor_clamp(
    timestamp_map: &mut HashMap<usize, i64>,
    content_indices: &[usize],
    line_start_ms: i64,
    line_end_ms: i64,
    line_dur_ms: i64,
) {
    if content_indices.is_empty() {
        return;
    }

    let first_ci = content_indices[0];
    let last_ci = *content_indices.last().unwrap();

    if let Some(t) = timestamp_map.get_mut(&first_ci) {
        if *t < line_start_ms {
            *t = line_start_ms;
        }
    }

    let tail_margin = (line_dur_ms as f64 * TAIL_MARGIN_PCT) as i64;
    let tail_margin = tail_margin.max(MIN_TAIL_MARGIN_MS);
    let last_deadline = line_end_ms - tail_margin;
    if let Some(t) = timestamp_map.get_mut(&last_ci) {
        if *t > last_deadline {
            *t = last_deadline;
        }
    }
}

/// Fix last-char drift when CTC loses track near line end.
pub fn dead_zone_compensate(
    timestamp_map: &mut HashMap<usize, i64>,
    content_indices: &[usize],
    line_end_ms: i64,
) {
    if content_indices.len() < 3 {
        return;
    }

    let ts_pairs: Vec<(usize, i64)> = content_indices
        .iter()
        .enumerate()
        .filter_map(|(rank, &ci)| timestamp_map.get(&ci).map(|&t| (rank, t)))
        .collect();

    if ts_pairs.len() < 3 {
        return;
    }

    let gaps: Vec<i64> = ts_pairs.windows(2).map(|w| w[1].1 - w[0].1).collect();

    if gaps.is_empty() {
        return;
    }

    let last_gap = *gaps.last().unwrap();
    let avg_gap = if gaps.len() > 1 {
        gaps[..gaps.len() - 1].iter().sum::<i64>() as f64 / (gaps.len() - 1) as f64
    } else {
        return;
    };

    // Last char drifted — interpolate from second-to-last using avg_gap
    if avg_gap > 0.0 && last_gap as f64 > DEAD_ZONE_FACTOR * avg_gap {
        let second_last_t = ts_pairs[ts_pairs.len() - 2].1;
        let mut fixed_t = second_last_t + avg_gap as i64;
        fixed_t = fixed_t.min(line_end_ms - 30);
        let last_rank = ts_pairs.last().unwrap().0;
        let last_ci = content_indices[last_rank];
        timestamp_map.insert(last_ci, fixed_t);
    }
}

pub fn enforce_monotonic(
    timestamp_map: &mut HashMap<usize, i64>,
    content_indices: &[usize],
) {
    let mut prev_t: i64 = -1;
    for &ci in content_indices {
        if let Some(t) = timestamp_map.get_mut(&ci) {
            if *t < prev_t {
                *t = prev_t;
            }
            prev_t = *t;
        }
    }
}

pub fn uniform_timestamps(
    content_indices: &[usize],
    start_ms: i64,
    duration_ms: i64,
) -> HashMap<usize, i64> {
    let m = content_indices.len();
    let mut map = HashMap::new();
    for (rank, &ci) in content_indices.iter().enumerate() {
        let t = if m <= 1 {
            start_ms
        } else {
            start_ms + (duration_ms * rank as i64) / (m as i64 - 1)
        };
        map.insert(ci, t);
    }
    map
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_onset_offset() {
        assert_eq!(dynamic_onset_offset("shi"), CONSONANT_ONSET_MS);
        assert_eq!(dynamic_onset_offset("zhi"), CONSONANT_ONSET_MS);
        assert_eq!(dynamic_onset_offset("ba"), CONSONANT_ONSET_MS);
        assert_eq!(dynamic_onset_offset("a"), VOWEL_ONSET_MS);
        assert_eq!(dynamic_onset_offset("e"), VOWEL_ONSET_MS);
        assert_eq!(dynamic_onset_offset("ou"), VOWEL_ONSET_MS);
    }

    #[test]
    fn test_monotonic() {
        let mut map = HashMap::new();
        map.insert(0, 100);
        map.insert(1, 80);
        map.insert(2, 200);
        let indices = vec![0, 1, 2];
        enforce_monotonic(&mut map, &indices);
        assert_eq!(map[&0], 100);
        assert_eq!(map[&1], 100);
        assert_eq!(map[&2], 200);
    }

    #[test]
    fn test_anchor_clamp() {
        let mut map = HashMap::new();
        map.insert(0, 500);
        map.insert(3, 9900);
        let indices = vec![0, 1, 2, 3];
        map.insert(1, 2000);
        map.insert(2, 3000);
        anchor_clamp(&mut map, &indices, 1000, 10000, 9000);
        assert_eq!(map[&0], 1000);
        assert_eq!(map[&3], 8650);
    }

    #[test]
    fn test_uniform() {
        let indices = vec![0, 2, 4];
        let map = uniform_timestamps(&indices, 1000, 3000);
        assert_eq!(map[&0], 1000);
        assert_eq!(map[&2], 2500);
        assert_eq!(map[&4], 4000);
    }
}
