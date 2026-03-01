use std::path::Path;

use ndarray::Array2;
use ort::session::Session;
use ort::value::TensorRef;

use crate::AlignError;

/// 16kHz / 320 hop = 50fps → 20ms/frame.
pub const FRAME_MS: f64 = 20.0;

pub struct Model {
    session: Session,
}

impl Model {
    pub fn from_file(model_path: &Path) -> Result<Self, AlignError> {
        let session = Session::builder()
            .map_err(|e| AlignError::Model(format!("session builder: {e}")))?
            .with_intra_threads(4)
            .map_err(|e| AlignError::Model(format!("set threads: {e}")))?
            .commit_from_file(model_path)
            .map_err(|e| AlignError::Model(format!("load model: {e}")))?;
        Ok(Self { session })
    }

    /// Returns log-probability emission matrix [num_frames, num_labels].
    pub fn infer(&mut self, samples: &[f32]) -> Result<Array2<f32>, AlignError> {
        let len = samples.len();
        let input = ndarray::Array2::from_shape_vec((1, len), samples.to_vec())
            .map_err(|e| AlignError::Model(format!("input shape: {e}")))?;

        let input_ref = TensorRef::from_array_view(&input)
            .map_err(|e| AlignError::Model(format!("tensor ref: {e}")))?;

        let outputs = self
            .session
            .run(ort::inputs![input_ref])
            .map_err(|e| AlignError::Model(format!("inference: {e}")))?;

        let log_probs_view = outputs[0]
            .try_extract_array::<f32>()
            .map_err(|e| AlignError::Model(format!("extract output: {e}")))?;

        let shape = log_probs_view.shape();
        let num_frames = shape[1];
        let num_labels = shape[2];

        let flat: Vec<f32> = log_probs_view.iter().copied().collect();
        let emission = Array2::from_shape_vec(
            (num_frames, num_labels),
            flat[..num_frames * num_labels].to_vec(),
        )
        .map_err(|e| AlignError::Model(format!("reshape emission: {e}")))?;

        Ok(emission)
    }
}
