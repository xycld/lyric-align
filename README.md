# lyric-align

基于 ONNX Runtime 的中英文歌词 CTC 强制对齐库。给定音频文件和行级歌词（LRC 格式），输出逐字（中文）或逐词（英文）时间戳。纯 Rust，无 Python 依赖。

[English](README.en.md)

## 用法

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

## 模型

本库需要 ONNX 格式的 CTC 声学模型，因体积和许可证原因不包含在仓库中。

从 Hugging Face 下载：[xycld/lyric-align-mms-fa](https://huggingface.co/xycld/lyric-align-mms-fa)

- `mms_fa_uint8.onnx` — UINT8 量化（推荐，~300MB）
- `mms_fa.onnx` + `mms_fa.onnx.data` — FP32（~1.2GB）

下载后放置在 `assets/` 目录。

### 模型许可证

默认模型来源于 Meta 的 [Massively Multilingual Speech](https://ai.meta.com/blog/multilingual-model-speech-recognition/) 项目，许可证为 **CC-BY-NC-4.0**。可用于非商业用途（需署名），商业用途需另行获得 Meta 授权。

本仓库代码使用 Apache-2.0 许可证，与模型许可证无关。

## 许可证

Apache-2.0 — 详见 [LICENSE](LICENSE)。
