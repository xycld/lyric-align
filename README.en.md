# lyric-align

CTC forced alignment for Chinese and English lyrics, powered by ONNX Runtime. Given an audio file and line-level lyrics (LRC format), produces per-character (Chinese) or per-word (English) timestamps. Pure Rust, no Python dependency.

[中文](README.md)

## Usage

```rust
use lyric_align::{Aligner, AlignInput, LyricLine, LyricChar};

let mut aligner = Aligner::new("path/to/model.onnx".as_ref())?;

let input = AlignInput {
    lines: vec![
        LyricLine {
            chars: vec![
                LyricChar { char: "你".into(), time_ms: 1000 },
                LyricChar { char: "好".into(), time_ms: 1000 },
            ],
        },
    ],
};

let result = aligner.align("audio.flac".as_ref(), &input)?;
```

## Model

This library requires a CTC acoustic model in ONNX format, not included in this repository due to size and licensing.

Download from Hugging Face: [xycld/lyric-align-mms-fa](https://huggingface.co/xycld/lyric-align-mms-fa)

- `mms_fa_uint8.onnx` — UINT8 quantized (recommended, ~300MB)
- `mms_fa.onnx` + `mms_fa.onnx.data` — FP32 (~1.2GB)

Place downloaded files in the `assets/` directory.

### Model License

The default model is derived from Meta's [Massively Multilingual Speech](https://ai.meta.com/blog/multilingual-model-speech-recognition/) project, licensed under **CC-BY-NC-4.0**. Non-commercial use with attribution is permitted; commercial use requires separate permission from Meta.

The code in this repository is licensed under Apache-2.0, independent of the model license.

## License

Apache-2.0 — see [LICENSE](LICENSE).
