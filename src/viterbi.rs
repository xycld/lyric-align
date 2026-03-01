use ndarray::Array2;

use crate::types::TokenSpan;

const CTC_BLANK: i32 = 0;
const NEG_INF: f64 = -1e9;

/// Port of the NumPy CTC forced alignment from export_and_validate.py.
pub fn forced_align(
    log_probs: &Array2<f32>,
    targets: &[Vec<i32>],
) -> Vec<Vec<TokenSpan>> {
    let t_total = log_probs.nrows();

    // CTC topology: [blank, t1_0, blank, t1_1, blank, ..., tn_last, blank]
    let mut flat_tokens: Vec<i32> = vec![CTC_BLANK];
    let mut syllable_boundaries: Vec<(usize, usize)> = Vec::with_capacity(targets.len());

    for syllable_tokens in targets {
        let start = flat_tokens.len();
        for &t in syllable_tokens {
            flat_tokens.push(t);
            flat_tokens.push(CTC_BLANK);
        }
        let end = flat_tokens.len();
        syllable_boundaries.push((start, end));
    }

    let s_total = flat_tokens.len();

    if t_total < s_total {
        return targets.iter().map(|_| Vec::new()).collect();
    }

    let mut trellis = Array2::<f64>::from_elem((t_total, s_total), NEG_INF);

    // Can start at blank (state 0) or first token (state 1)
    trellis[[0, 0]] = log_probs[[0, flat_tokens[0] as usize]] as f64;
    if s_total > 1 {
        trellis[[0, 1]] = log_probs[[0, flat_tokens[1] as usize]] as f64;
    }

    for t in 1..t_total {
        for s in 0..s_total {
            let tok = flat_tokens[s];
            let emit = log_probs[[t, tok as usize]] as f64;

            let mut score = trellis[[t - 1, s]] + emit;

            if s > 0 {
                let prev = trellis[[t - 1, s - 1]] + emit;
                if prev > score {
                    score = prev;
                }
            }

            // Skip blank: current != blank && current != state[s-2]
            if s > 1 && flat_tokens[s] != CTC_BLANK && flat_tokens[s] != flat_tokens[s - 2] {
                let skip = trellis[[t - 1, s - 2]] + emit;
                if skip > score {
                    score = skip;
                }
            }

            trellis[[t, s]] = score;
        }
    }

    let mut path = vec![0usize; t_total];

    if s_total > 1 {
        if trellis[[t_total - 1, s_total - 1]] >= trellis[[t_total - 1, s_total - 2]] {
            path[t_total - 1] = s_total - 1;
        } else {
            path[t_total - 1] = s_total - 2;
        }
    } else {
        path[t_total - 1] = s_total - 1;
    }

    for t in (0..t_total - 1).rev() {
        let s = path[t + 1];
        let mut candidates = vec![s];
        if s > 0 {
            candidates.push(s - 1);
        }
        if s > 1 && flat_tokens[s] != CTC_BLANK && flat_tokens[s] != flat_tokens[s - 2] {
            candidates.push(s - 2);
        }

        let mut best_s = s;
        let mut best_score = trellis[[t, s]];
        for &cs in &candidates {
            let cs_score = trellis[[t, cs]];
            if cs_score > best_score {
                best_score = cs_score;
                best_s = cs;
            }
        }
        path[t] = best_s;
    }

    let mut result: Vec<Vec<TokenSpan>> = Vec::with_capacity(targets.len());

    for &(s_start, s_end) in &syllable_boundaries {
        let mut spans: Vec<TokenSpan> = Vec::new();
        let mut current_token: Option<i32> = None;
        let mut current_start: usize = 0;

        for t in 0..t_total {
            let s = path[t];
            if s >= s_start && s < s_end {
                let tok = flat_tokens[s];
                if tok != CTC_BLANK {
                    if current_token != Some(tok) {
                        if let Some(ct) = current_token {
                            spans.push(TokenSpan {
                                token: ct,
                                start: current_start,
                                end: t,
                                score: log_probs[[t, ct as usize]] as f64,
                            });
                        }
                        current_token = Some(tok);
                        current_start = t;
                    }
                } else if let Some(ct) = current_token {
                    let score = if t > 0 {
                        log_probs[[t - 1, ct as usize]] as f64
                    } else {
                        0.0
                    };
                    spans.push(TokenSpan {
                        token: ct,
                        start: current_start,
                        end: t,
                        score,
                    });
                    current_token = None;
                }
            }
        }

        if let Some(ct) = current_token {
            spans.push(TokenSpan {
                token: ct,
                start: current_start,
                end: t_total,
                score: log_probs[[t_total - 1, ct as usize]] as f64,
            });
        }

        result.push(spans);
    }

    result
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_forced_align_basic() {
        let mut log_probs = Array2::<f32>::from_elem((10, 4), -10.0);
        for t in 0..10 {
            log_probs[[t, 0]] = -1.0;
        }
        for t in 1..=3 {
            log_probs[[t, 1]] = -0.1;
        }
        for t in 5..=7 {
            log_probs[[t, 2]] = -0.1;
        }

        let targets = vec![vec![1], vec![2]];
        let result = forced_align(&log_probs, &targets);

        assert_eq!(result.len(), 2);
        assert!(!result[0].is_empty());
        assert!(!result[1].is_empty());
        assert!(result[0][0].start <= 3);
        assert!(result[1][0].start >= 4);
    }

    #[test]
    fn test_too_few_frames() {
        let log_probs = Array2::<f32>::from_elem((2, 4), -1.0);
        let targets = vec![vec![1, 2, 3]];
        let result = forced_align(&log_probs, &targets);
        assert!(result[0].is_empty());
    }
}
