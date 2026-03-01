use std::collections::HashMap;

use pinyin::ToPinyin;

use crate::AlignError;

const CONSONANT_INITIALS: &[&str] = &[
    "zh", "ch", "sh", "b", "p", "m", "f", "d", "t", "n", "l",
    "g", "k", "h", "j", "q", "x", "r", "z", "c", "s", "y", "w",
];

const ENGLISH_CONSONANTS: &[char] = &[
    'b', 'c', 'd', 'f', 'g', 'h', 'j', 'k', 'l', 'm', 'n',
    'p', 'q', 'r', 's', 't', 'v', 'w', 'x', 'y', 'z',
];

pub struct Tokenizer {
    token_map: HashMap<String, i32>,
}

impl Tokenizer {
    pub fn from_json(json: &str) -> Result<Self, AlignError> {
        let map: HashMap<String, i32> = serde_json::from_str(json)
            .map_err(|e| AlignError::Tokenizer(format!("parse tokenizer.json: {e}")))?;
        Ok(Self { token_map: map })
    }

    pub fn char_to_pinyin(ch: char) -> Option<String> {
        ch.to_pinyin().map(|p| p.plain().to_string())
    }

    pub fn word_to_tokens_str(word: &str) -> Option<String> {
        let lower: String = word.to_lowercase()
            .chars()
            .filter(|c| c.is_ascii_lowercase())
            .collect();
        if lower.is_empty() {
            None
        } else {
            Some(lower)
        }
    }

    /// E.g. "tian" → [7, 2, 1, 4]
    pub fn pinyin_to_tokens(&self, pinyin: &str) -> Result<Vec<i32>, AlignError> {
        let mut tokens = Vec::with_capacity(pinyin.len());
        for c in pinyin.chars() {
            let key = c.to_string();
            let &id = self.token_map.get(&key).ok_or_else(|| {
                AlignError::Tokenizer(format!("unknown token char '{c}' in pinyin '{pinyin}'"))
            })?;
            tokens.push(id);
        }
        Ok(tokens)
    }

    pub fn tokenize_syllables(&self, pinyins: &[String]) -> Result<Vec<Vec<i32>>, AlignError> {
        pinyins.iter().map(|py| self.pinyin_to_tokens(py)).collect()
    }

    pub fn can_tokenize(&self, pinyin: &str) -> bool {
        pinyin.chars().all(|c| self.token_map.contains_key(&c.to_string()))
    }
}

pub fn has_consonant_initial(pinyin: &str) -> bool {
    let lower = pinyin.to_lowercase();
    // Check two-char initials first, then single-char
    for &initial in CONSONANT_INITIALS {
        if lower.starts_with(initial) {
            return true;
        }
    }
    false
}

pub fn english_has_consonant_initial(word: &str) -> bool {
    word.chars()
        .next()
        .map(|c| ENGLISH_CONSONANTS.contains(&c.to_ascii_lowercase()))
        .unwrap_or(false)
}

pub fn is_skippable(ch: char) -> bool {
    if ch.is_whitespace() {
        return true;
    }
    use unicode_general_category::get_general_category;
    use unicode_general_category::GeneralCategory;
    let cat = get_general_category(ch);
    matches!(
        cat,
        GeneralCategory::ConnectorPunctuation
            | GeneralCategory::DashPunctuation
            | GeneralCategory::ClosePunctuation
            | GeneralCategory::FinalPunctuation
            | GeneralCategory::InitialPunctuation
            | GeneralCategory::OtherPunctuation
            | GeneralCategory::OpenPunctuation
            | GeneralCategory::CurrencySymbol
            | GeneralCategory::ModifierSymbol
            | GeneralCategory::MathSymbol
            | GeneralCategory::OtherSymbol
    )
}
