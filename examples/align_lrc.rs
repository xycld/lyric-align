use std::path::PathBuf;
use std::time::Instant;

use lyric_align::{AlignInput, Aligner, LyricChar, LyricLine};

fn main() {
    let args: Vec<String> = std::env::args().collect();
    if args.len() < 4 {
        eprintln!("Usage: align_lrc <model.onnx> <audio.flac> <lyrics.lrc>");
        eprintln!("  The LRC can be word-level (with inline [mm:ss.xx] tags).");
        eprintln!("  Word-level timestamps are used as ground truth for MAE comparison.");
        std::process::exit(1);
    }

    let model_path = PathBuf::from(&args[1]);
    let audio_path = PathBuf::from(&args[2]);
    let lrc_path = PathBuf::from(&args[3]);

    let (sung_start, sung_end) = if args.len() >= 7 && args[4] == "--sung" {
        let s: usize = args[5].parse().expect("invalid sung start");
        let e: usize = args[6].parse().expect("invalid sung end");
        (s, e)
    } else {
        (0, usize::MAX)
    };

    let lrc_content = std::fs::read_to_string(&lrc_path).expect("cannot read LRC file");
    let (lyrics, ground_truth) = parse_word_lrc(&lrc_content);

    println!(
        "Loaded {} lines from {}",
        lyrics.lines.len(),
        lrc_path.display()
    );

    println!("Initializing aligner...");
    let t0 = Instant::now();
    let mut aligner = Aligner::new(&model_path).expect("failed to create aligner");
    println!("  Model loaded in {}ms", t0.elapsed().as_millis());

    println!("Aligning...");
    let t0 = Instant::now();
    let output = aligner
        .align(&audio_path, &lyrics)
        .expect("alignment failed");
    let elapsed = t0.elapsed();
    println!(
        "  Aligned {} lines in {}ms ({:.0}ms/line)",
        output.lines.len(),
        elapsed.as_millis(),
        elapsed.as_millis() as f64 / output.lines.len().max(1) as f64
    );

    println!("\n{:<5} {:<10} {:<10} {:<8} {}", "Line", "Predicted", "GT", "Err(ms)", "Char");
    println!("{}", "-".repeat(60));

    let mut all_errors: Vec<i64> = Vec::new();

    for (i, (out_line, gt_line)) in output.lines.iter().zip(ground_truth.iter()).enumerate() {
        if i < sung_start || i >= sung_end {
            continue;
        }
        let text: String = out_line.chars.iter().map(|c| c.char.as_str()).collect();
        println!("--- Line {} : {} ---", i, text);

        for (out_ch, gt_ch) in out_line.chars.iter().zip(gt_line.chars.iter()) {
            let err = (out_ch.time_ms - gt_ch.time_ms).abs();
            let gt_str = if gt_ch.time_ms != gt_line.start_ms()
                || gt_ch.char == gt_line.chars.first().map(|c| c.char.as_str()).unwrap_or("")
            {
                all_errors.push(err);
                format!("{}", format_ms(gt_ch.time_ms))
            } else {
                "  -     ".to_string()
            };
            println!(
                "  {:<10} {:<10} {:>5}   {}",
                format_ms(out_ch.time_ms),
                gt_str,
                err,
                out_ch.char
            );
        }
    }

    if !all_errors.is_empty() {
        let n = all_errors.len();
        let mae = all_errors.iter().sum::<i64>() as f64 / n as f64;
        let median = {
            let mut sorted = all_errors.clone();
            sorted.sort();
            sorted[n / 2]
        };
        let within_50 = all_errors.iter().filter(|&&e| e <= 50).count();
        let within_100 = all_errors.iter().filter(|&&e| e <= 100).count();
        let within_200 = all_errors.iter().filter(|&&e| e <= 200).count();
        let max_err = *all_errors.iter().max().unwrap();

        println!("\n{}", "=".repeat(50));
        println!("RESULTS ({} chars compared)", n);
        println!("  MAE:        {:.1}ms", mae);
        println!("  Median AE:  {}ms", median);
        println!("  Max AE:     {}ms", max_err);
        println!("  Acc @50ms:  {:.1}%", 100.0 * within_50 as f64 / n as f64);
        println!("  Acc @100ms: {:.1}%", 100.0 * within_100 as f64 / n as f64);
        println!("  Acc @200ms: {:.1}%", 100.0 * within_200 as f64 / n as f64);
    }
}

fn format_ms(ms: i64) -> String {
    let mins = ms / 60000;
    let secs = (ms % 60000) / 1000;
    let millis = ms % 1000;
    format!("{:02}:{:02}.{:03}", mins, secs, millis)
}

/// Supports two formats:
/// - Chinese: `[00:30.000]你[00:30.250]好` — per-char
/// - English: `[00:10.790]It's [00:11.360]been` — per-word
fn parse_word_lrc(content: &str) -> (AlignInput, Vec<LyricLine>) {
    let mut input_lines: Vec<LyricLine> = Vec::new();
    let mut gt_lines: Vec<LyricLine> = Vec::new();

    let is_english = detect_english_lrc(content);

    for raw_line in content.lines() {
        let raw_line = raw_line.trim();
        if !raw_line.starts_with('[') {
            continue;
        }

        let close = match raw_line.find(']') {
            Some(i) => i,
            None => continue,
        };
        let tag = &raw_line[1..close];
        let line_start_ms = match parse_timestamp(tag) {
            Some(t) => t,
            None => continue,
        };

        let rest = &raw_line[close + 1..];
        if rest.trim().is_empty() {
            continue;
        }

        let segments = extract_timed_segments(rest, line_start_ms);
        if segments.is_empty() {
            continue;
        }

        // Skip Chinese-only lines in English LRCs (bilingual translations)
        if is_english {
            let has_ascii_word = segments.iter().any(|(_, text)| {
                text.chars().any(|c| c.is_ascii_alphabetic())
            });
            if !has_ascii_word {
                continue;
            }
        }

        let mut gt_chars: Vec<LyricChar> = Vec::new();
        let mut input_chars: Vec<LyricChar> = Vec::new();

        if is_english {
            for (ms, text) in &segments {
                let word = text.trim();
                if word.is_empty() {
                    continue;
                }
                if !word.chars().any(|c| c.is_alphanumeric()) {
                    continue;
                }
                gt_chars.push(LyricChar { char: word.to_string(), time_ms: *ms });
                input_chars.push(LyricChar { char: word.to_string(), time_ms: line_start_ms });
            }
        } else {
            for (ms, text) in &segments {
                for ch in text.chars() {
                    gt_chars.push(LyricChar { char: ch.to_string(), time_ms: *ms });
                    input_chars.push(LyricChar { char: ch.to_string(), time_ms: line_start_ms });
                }
            }
        }

        if gt_chars.is_empty() {
            continue;
        }

        gt_lines.push(LyricLine { chars: gt_chars });
        input_lines.push(LyricLine { chars: input_chars });
    }

    (AlignInput { lines: input_lines }, gt_lines)
}

fn detect_english_lrc(content: &str) -> bool {
    let mut ascii_word_count = 0;
    let mut cjk_char_count = 0;

    for raw_line in content.lines() {
        let raw_line = raw_line.trim();
        if !raw_line.starts_with('[') {
            continue;
        }
        for segment in raw_line.split(']') {
            let text = segment.trim();
            if text.is_empty() || text.starts_with('[') || text.chars().next().map(|c| c.is_ascii_digit()).unwrap_or(false) {
                continue;
            }
            for ch in text.chars() {
                if ch.is_ascii_alphabetic() {
                    ascii_word_count += 1;
                } else if ch >= '\u{4E00}' && ch <= '\u{9FFF}' {
                    cjk_char_count += 1;
                }
            }
        }
    }

    ascii_word_count > cjk_char_count
}

fn extract_timed_segments(rest: &str, initial_ms: i64) -> Vec<(i64, String)> {
    let mut segments: Vec<(i64, String)> = Vec::new();
    let mut current_ms = initial_ms;
    let mut current_text = String::new();

    let mut i = 0;
    let bytes = rest.as_bytes();
    while i < bytes.len() {
        if bytes[i] == b'[' {
            if let Some(close_pos) = rest[i..].find(']') {
                let tag_str = &rest[i + 1..i + close_pos];
                if let Some(ms) = parse_timestamp(tag_str) {
                    if !current_text.is_empty() {
                        segments.push((current_ms, current_text.clone()));
                        current_text.clear();
                    }
                    current_ms = ms;
                    i += close_pos + 1;
                    continue;
                }
            }
            let ch = rest[i..].chars().next().unwrap();
            current_text.push(ch);
            i += ch.len_utf8();
        } else {
            let ch = rest[i..].chars().next().unwrap();
            current_text.push(ch);
            i += ch.len_utf8();
        }
    }
    if !current_text.is_empty() {
        segments.push((current_ms, current_text));
    }

    segments
}

fn parse_timestamp(tag: &str) -> Option<i64> {
    let parts: Vec<&str> = tag.split(':').collect();
    if parts.len() != 2 {
        return None;
    }

    let mins: i64 = parts[0].parse().ok()?;
    let sec_parts: Vec<&str> = parts[1].split('.').collect();
    if sec_parts.len() != 2 {
        return None;
    }

    let secs: i64 = sec_parts[0].parse().ok()?;
    let frac_str = sec_parts[1];
    let frac: i64 = frac_str.parse().ok()?;

    let millis = match frac_str.len() {
        2 => frac * 10,
        3 => frac,
        1 => frac * 100,
        _ => return None,
    };

    Some(mins * 60000 + secs * 1000 + millis)
}
