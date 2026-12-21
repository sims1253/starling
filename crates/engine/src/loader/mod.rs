//! Unified zero-copy weight source supporting Starling GGUF v2/v3 and HuggingFace Safetensors.

pub mod gguf;
pub mod safetensors;

use crate::tensor::{TensorData, TensorView};
use crate::{EngineError, Result};
use std::io::Read;
use std::path::Path;

pub use gguf::{GgufFile, GgufValue};
pub use safetensors::SafetensorsFile;

/// Common read interface over a loaded checkpoint file.
pub trait WeightSource {
    /// Returns `true` if a tensor with `name` exists.
    fn contains(&self, name: &str) -> bool;

    /// Returns all tensor names in the file.
    fn tensor_names(&self) -> Vec<&str>;

    /// Returns a borrowed zero-copy [`TensorView`] directly from mapped archive storage.
    fn get_tensor_view(&self, name: &str) -> Result<TensorView<'_>>;

    /// Loads a tensor into an owned [`TensorData`] in standard row-major PyTorch shape order.
    fn get_tensor(&self, name: &str) -> Result<TensorData>;

    /// Reads metadata string if present (GGUF KV store).
    fn meta_str(&self, _key: &str) -> Option<&str> {
        None
    }

    /// Reads metadata `u32` (widening from smaller unsigned/non-negative ints if present).
    fn meta_u32(&self, _key: &str) -> Option<u32> {
        None
    }

    /// Reads metadata `f32` if present.
    fn meta_f32(&self, _key: &str) -> Option<f32> {
        None
    }

    /// Reads metadata `Vec<i64>` if present.
    fn meta_i64_array(&self, _key: &str) -> Option<Vec<i64>> {
        None
    }

    /// Reads metadata `Vec<String>` if present.
    fn meta_str_array(&self, _key: &str) -> Option<Vec<String>> {
        None
    }
}

/// Auto-detecting checkpoint handle opened from a `.gguf` or `.safetensors` file.
pub enum CheckpointFile {
    Gguf(GgufFile),
    Safetensors(SafetensorsFile),
}

impl CheckpointFile {
    pub fn open(path: impl AsRef<Path>) -> Result<Self> {
        let p = path.as_ref();
        match p.extension().and_then(|s| s.to_str()) {
            Some(ext) if ext.eq_ignore_ascii_case("gguf") => Ok(Self::Gguf(GgufFile::open(p)?)),
            Some(ext) if ext.eq_ignore_ascii_case("safetensors") => {
                Ok(Self::Safetensors(SafetensorsFile::open(p)?))
            }
            _ => {
                // Sniff only the 4-byte GGUF magic header without reading multi-GB files into RAM.
                let mut f = std::fs::File::open(p)?;
                let mut magic = [0u8; 4];
                if f.read_exact(&mut magic).is_ok() && &magic == b"GGUF" {
                    Ok(Self::Gguf(GgufFile::open(p)?))
                } else {
                    Err(EngineError::Format(format!(
                        "unrecognized checkpoint format for {}",
                        p.display()
                    )))
                }
            }
        }
    }
}

impl WeightSource for CheckpointFile {
    fn contains(&self, name: &str) -> bool {
        match self {
            Self::Gguf(g) => g.contains(name),
            Self::Safetensors(s) => s.contains(name),
        }
    }

    fn tensor_names(&self) -> Vec<&str> {
        match self {
            Self::Gguf(g) => g.tensor_names(),
            Self::Safetensors(s) => s.tensor_names(),
        }
    }

    fn get_tensor_view(&self, name: &str) -> Result<TensorView<'_>> {
        match self {
            Self::Gguf(g) => g.get_tensor_view(name),
            Self::Safetensors(s) => s.get_tensor_view(name),
        }
    }

    fn get_tensor(&self, name: &str) -> Result<TensorData> {
        match self {
            Self::Gguf(g) => g.get_tensor(name),
            Self::Safetensors(s) => s.get_tensor(name),
        }
    }

    fn meta_str(&self, key: &str) -> Option<&str> {
        match self {
            Self::Gguf(g) => g.meta_str(key),
            Self::Safetensors(_) => None,
        }
    }

    fn meta_u32(&self, key: &str) -> Option<u32> {
        match self {
            Self::Gguf(g) => g.meta_u32(key),
            Self::Safetensors(_) => None,
        }
    }

    fn meta_f32(&self, key: &str) -> Option<f32> {
        match self {
            Self::Gguf(g) => g.meta_f32(key),
            Self::Safetensors(_) => None,
        }
    }

    fn meta_i64_array(&self, key: &str) -> Option<Vec<i64>> {
        match self {
            Self::Gguf(g) => g.meta_i64_array(key),
            Self::Safetensors(_) => None,
        }
    }

    fn meta_str_array(&self, key: &str) -> Option<Vec<String>> {
        match self {
            Self::Gguf(g) => g.meta_str_array(key),
            Self::Safetensors(_) => None,
        }
    }
}
