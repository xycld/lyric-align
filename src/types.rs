use serde::{Deserialize, Serialize};

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct LyricChar {
    pub char: String,
    pub time_ms: i64,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct LyricLine {
    pub chars: Vec<LyricChar>,
}

impl LyricLine {
    pub fn start_ms(&self) -> i64 {
        self.chars.first().map(|c| c.time_ms).unwrap_or(0)
    }

    pub fn text(&self) -> String {
        self.chars.iter().map(|c| c.char.as_str()).collect()
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct AlignInput {
    pub lines: Vec<LyricLine>,
}

impl AlignInput {
    /// End time = start of next line, or last char + estimated duration.
    pub fn get_line_end_ms(&self, line_idx: usize) -> i64 {
        if line_idx + 1 < self.lines.len() {
            return self.lines[line_idx + 1].start_ms();
        }
        let line = &self.lines[line_idx];
        if line.chars.len() >= 2 {
            let dur = line.chars.last().unwrap().time_ms - line.start_ms();
            let avg = dur / (line.chars.len() as i64 - 1).max(1);
            return line.chars.last().unwrap().time_ms + avg;
        }
        line.chars.last().map(|c| c.time_ms).unwrap_or(0) + 500
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct AlignOutput {
    pub lines: Vec<LyricLine>,
}

#[derive(Debug, Clone)]
pub struct TokenSpan {
    pub token: i32,
    pub start: usize,
    pub end: usize,
    pub score: f64,
}
