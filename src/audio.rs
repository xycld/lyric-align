use std::path::Path;

use rubato::{Resampler, SincFixedIn, SincInterpolationParameters, SincInterpolationType, WindowFunction};
use symphonia::core::audio::SampleBuffer;
use symphonia::core::codecs::DecoderOptions;
use symphonia::core::formats::FormatOptions;
use symphonia::core::io::MediaSourceStream;
use symphonia::core::meta::MetadataOptions;
use symphonia::core::probe::Hint;

use crate::AlignError;

const TARGET_SR: u32 = 16000;

pub fn load_audio(path: &Path) -> Result<Vec<f32>, AlignError> {
    let file = std::fs::File::open(path)
        .map_err(|e| AlignError::Audio(format!("cannot open {}: {e}", path.display())))?;

    let mss = MediaSourceStream::new(Box::new(file), Default::default());

    let mut hint = Hint::new();
    if let Some(ext) = path.extension().and_then(|e| e.to_str()) {
        hint.with_extension(ext);
    }

    let probed = symphonia::default::get_probe()
        .format(&hint, mss, &FormatOptions::default(), &MetadataOptions::default())
        .map_err(|e| AlignError::Audio(format!("probe failed: {e}")))?;

    let mut format = probed.format;
    let track = format
        .default_track()
        .ok_or_else(|| AlignError::Audio("no audio track found".into()))?;

    let sample_rate = track.codec_params.sample_rate
        .ok_or_else(|| AlignError::Audio("unknown sample rate".into()))?;
    let channels = track.codec_params.channels
        .map(|c| c.count())
        .unwrap_or(1);
    let track_id = track.id;

    let mut decoder = symphonia::default::get_codecs()
        .make(&track.codec_params, &DecoderOptions::default())
        .map_err(|e| AlignError::Audio(format!("decoder init failed: {e}")))?;

    let mut all_samples: Vec<f32> = Vec::new();

    loop {
        let packet = match format.next_packet() {
            Ok(p) => p,
            Err(symphonia::core::errors::Error::IoError(ref e))
                if e.kind() == std::io::ErrorKind::UnexpectedEof => break,
            Err(e) => return Err(AlignError::Audio(format!("read packet: {e}"))),
        };
        if packet.track_id() != track_id {
            continue;
        }

        let decoded = decoder
            .decode(&packet)
            .map_err(|e| AlignError::Audio(format!("decode: {e}")))?;

        let spec = *decoded.spec();
        let num_frames = decoded.capacity();
        let mut sample_buf = SampleBuffer::<f32>::new(num_frames as u64, spec);
        sample_buf.copy_interleaved_ref(decoded);
        let samples = sample_buf.samples();

        if channels > 1 {
            for frame in 0..(samples.len() / channels) {
                let mut sum = 0.0f32;
                for ch in 0..channels {
                    sum += samples[frame * channels + ch];
                }
                all_samples.push(sum / channels as f32);
            }
        } else {
            all_samples.extend_from_slice(samples);
        }
    }

    if sample_rate != TARGET_SR {
        all_samples = resample(&all_samples, sample_rate, TARGET_SR)?;
    }

    Ok(all_samples)
}

fn resample(input: &[f32], from_sr: u32, to_sr: u32) -> Result<Vec<f32>, AlignError> {
    let ratio = to_sr as f64 / from_sr as f64;
    let params = SincInterpolationParameters {
        sinc_len: 256,
        f_cutoff: 0.95,
        interpolation: SincInterpolationType::Linear,
        oversampling_factor: 256,
        window: WindowFunction::BlackmanHarris2,
    };

    let chunk_size = 1024;
    let mut resampler = SincFixedIn::<f64>::new(ratio, 2.0, params, chunk_size, 1)
        .map_err(|e| AlignError::Audio(format!("resampler init: {e}")))?;

    let mut output: Vec<f32> = Vec::with_capacity((input.len() as f64 * ratio * 1.1) as usize);

    let mut pos = 0;
    while pos + chunk_size <= input.len() {
        let chunk_f64: Vec<f64> = input[pos..pos + chunk_size].iter().map(|&s| s as f64).collect();
        let result = resampler
            .process(&[chunk_f64], None)
            .map_err(|e| AlignError::Audio(format!("resample: {e}")))?;
        for &s in &result[0] {
            output.push(s as f32);
        }
        pos += chunk_size;
    }

    if pos < input.len() {
        let remaining = input.len() - pos;
        let mut last_chunk = vec![0.0f64; chunk_size];
        for (i, &s) in input[pos..].iter().enumerate() {
            last_chunk[i] = s as f64;
        }
        let result = resampler
            .process(&[last_chunk], None)
            .map_err(|e| AlignError::Audio(format!("resample tail: {e}")))?;
        // Only take proportional output for actual input samples
        let expected_out = (remaining as f64 * ratio).ceil() as usize;
        let take = expected_out.min(result[0].len());
        for &s in &result[0][..take] {
            output.push(s as f32);
        }
    }

    Ok(output)
}
