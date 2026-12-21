//! Pure-Rust zero-copy HuggingFace Safetensors reader.

use crate::loader::WeightSource;
use crate::tensor::{Dtype, TensorData, TensorView};
use crate::{EngineError, Result};
use memmap2::Mmap;
use serde::Deserialize;
use std::collections::HashMap;
use std::fs::File;
use std::path::Path;

#[derive(Debug, Deserialize)]
struct StEntry {
    dtype: String,
    shape: Vec<usize>,
    data_offsets: [usize; 2],
}

#[derive(Debug, Clone)]
struct TensorInfo {
    dtype: Dtype,
    shape: Vec<usize>,
    start: usize,
    end: usize,
}

enum Backing {
    Mmap(Mmap),
    Bytes(Vec<u8>),
}

impl Backing {
    fn as_slice(&self) -> &[u8] {
        match self {
            Self::Mmap(m) => m.as_ref(),
            Self::Bytes(b) => b.as_slice(),
        }
    }
}

/// Memory-mapped or in-memory `.safetensors` archive.
pub struct SafetensorsFile {
    backing: Backing,
    data_offset: usize,
    tensors: HashMap<String, TensorInfo>,
    pub metadata: HashMap<String, String>,
}

fn parse_dtype(dtype: &str, name: &str) -> Result<Dtype> {
    match dtype {
        "F32" => Ok(Dtype::F32),
        "F16" => Ok(Dtype::F16),
        "BF16" => Ok(Dtype::Bf16),
        other => Err(EngineError::UnsupportedDtype {
            name: name.to_owned(),
            dtype: other.to_owned(),
        }),
    }
}

impl SafetensorsFile {
    /// Opens and memory-maps a `.safetensors` file from disk.
    pub fn open(path: impl AsRef<Path>) -> Result<Self> {
        let file = File::open(path)?;
        // SAFETY: file is opened read-only and held for the lifetime of Mmap.
        let mmap = unsafe { Mmap::map(&file)? };
        Self::parse(Backing::Mmap(mmap))
    }

    /// Parses a `.safetensors` archive from an owned byte buffer.
    pub fn from_bytes(bytes: Vec<u8>) -> Result<Self> {
        Self::parse(Backing::Bytes(bytes))
    }

    fn parse(backing: Backing) -> Result<Self> {
        let buf = backing.as_slice();
        if buf.len() < 8 {
            return Err(EngineError::Format(
                "safetensors buffer shorter than 8 bytes".into(),
            ));
        }
        let header_len = usize::try_from(u64::from_le_bytes(buf[0..8].try_into().unwrap()))
            .map_err(|_| EngineError::Format("safetensors header length overflow".into()))?;
        let data_offset = 8usize
            .checked_add(header_len)
            .ok_or_else(|| EngineError::Format("safetensors header offset overflow".into()))?;
        if data_offset > buf.len() {
            return Err(EngineError::Format(format!(
                "safetensors header truncated ({data_offset} > {})",
                buf.len()
            )));
        }
        let header_val: serde_json::Value = serde_json::from_slice(&buf[8..data_offset])?;
        let obj = header_val
            .as_object()
            .ok_or_else(|| EngineError::Format("safetensors header is not a JSON object".into()))?;

        let mut metadata = HashMap::new();
        let mut tensors = HashMap::new();
        let payload_len = buf.len() - data_offset;

        for (k, v) in obj {
            if k == "__metadata__" {
                if let Some(m) = v.as_object() {
                    for (mk, mv) in m {
                        if let Some(s) = mv.as_str() {
                            metadata.insert(mk.clone(), s.to_owned());
                        }
                    }
                }
                continue;
            }
            let entry: StEntry = serde_json::from_value(v.clone())?;
            let [start, end] = entry.data_offsets;
            if start > end || end > payload_len {
                return Err(EngineError::Format(format!(
                    "safetensors tensor {k} offsets [{start}, {end}) out of bounds (payload {payload_len})"
                )));
            }
            // Allow skipping unsupported non-weight buffers (e.g. I64 num_batches_tracked)
            // without failing archive open.
            let Ok(dtype) = parse_dtype(&entry.dtype, k) else {
                continue;
            };
            let n_elems: usize = entry
                .shape
                .iter()
                .try_fold(1usize, |acc, &d| acc.checked_mul(d))
                .ok_or_else(|| EngineError::Format(format!("shape overflow for {k}")))?;
            let expected = dtype.byte_len(n_elems)?;
            if end - start != expected {
                return Err(EngineError::Format(format!(
                    "safetensors tensor {k} byte len {} != expected {expected}",
                    end - start
                )));
            }
            tensors.insert(
                k.clone(),
                TensorInfo {
                    dtype,
                    shape: entry.shape,
                    start,
                    end,
                },
            );
        }

        Ok(Self {
            backing,
            data_offset,
            tensors,
            metadata,
        })
    }

    /// Returns a zero-copy byte slice referencing `name` inside the mapped archive.
    pub fn raw_slice(&self, name: &str) -> Result<(Dtype, &[usize], &[u8])> {
        let info = self
            .tensors
            .get(name)
            .ok_or_else(|| EngineError::MissingTensor(name.to_owned()))?;
        let s = self.data_offset + info.start;
        let e = self.data_offset + info.end;
        Ok((info.dtype, &info.shape, &self.backing.as_slice()[s..e]))
    }

    /// Minimal safetensors encoder used by unit tests.
    pub fn encode(tensors: &[(&str, Dtype, &[usize], &[u8])]) -> Result<Vec<u8>> {
        let mut header = serde_json::Map::new();
        let mut payload = Vec::new();
        for &(name, dtype, shape, data) in tensors {
            let ds = match dtype {
                Dtype::F32 => "F32",
                Dtype::F16 => "F16",
                Dtype::Bf16 => "BF16",
                other => {
                    return Err(EngineError::UnsupportedDtype {
                        name: name.to_owned(),
                        dtype: format!("{other:?}"),
                    });
                }
            };
            let n_elems: usize = shape.iter().product();
            let expected = dtype.byte_len(n_elems)?;
            if data.len() != expected {
                return Err(EngineError::Format(format!(
                    "safetensors encode {name}: expected {expected} bytes, got {}",
                    data.len()
                )));
            }
            let start = payload.len();
            payload.extend_from_slice(data);
            let end = payload.len();
            header.insert(
                name.to_owned(),
                serde_json::json!({
                    "dtype": ds,
                    "shape": shape,
                    "data_offsets": [start, end],
                }),
            );
        }
        let header_bytes = serde_json::to_vec(&serde_json::Value::Object(header))?;
        let mut out = Vec::with_capacity(8 + header_bytes.len() + payload.len());
        out.extend_from_slice(&(header_bytes.len() as u64).to_le_bytes());
        out.extend_from_slice(&header_bytes);
        out.extend_from_slice(&payload);
        Ok(out)
    }
}

impl WeightSource for SafetensorsFile {
    fn contains(&self, name: &str) -> bool {
        self.tensors.contains_key(name)
    }

    fn tensor_names(&self) -> Vec<&str> {
        self.tensors.keys().map(|s| s.as_str()).collect()
    }

    fn get_tensor_view(&self, name: &str) -> Result<TensorView<'_>> {
        let (dtype, shape, data) = self.raw_slice(name)?;
        Ok(TensorView { dtype, shape, data })
    }

    fn get_tensor(&self, name: &str) -> Result<TensorData> {
        let (dtype, shape, slice) = self.raw_slice(name)?;
        Ok(TensorData {
            dtype,
            shape: shape.to_vec(),
            data: slice.to_vec(),
        })
    }
}
