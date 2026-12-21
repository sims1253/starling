//! Pure-Rust zero-copy GGUF v2/v3 reader (zero GGML dependency).
//!
//! Tensor dimensions in GGUF are stored innermost-first (`ne[0], ne[1], ...`).
//! This reader reverses them on lookup so callers receive standard row-major
//! PyTorch shapes (`[out_features, in_features]`, etc.).

use crate::loader::WeightSource;
use crate::tensor::{Dtype, TensorData, TensorView};
use crate::{EngineError, Result};
use memmap2::Mmap;
use std::collections::HashMap;
use std::fs::File;
use std::path::Path;

const GGUF_MAGIC: &[u8; 4] = b"GGUF";
const MAX_GGUF_ARRAY_DEPTH: usize = 8;
const MAX_GGUF_RANK: usize = 8;
const MAX_PREALLOC: usize = 4096;

const DEFAULT_ALIGNMENT: usize = 32;

// GGML tensor type IDs supported directly by Starling.
const GGML_TYPE_F32: u32 = 0;
const GGML_TYPE_F16: u32 = 1;
const GGML_TYPE_Q4_0: u32 = 2;
const GGML_TYPE_Q8_0: u32 = 8;
const GGML_TYPE_BF16: u32 = 30;

/// Owned GGUF metadata value.
#[derive(Debug, Clone)]
pub enum GgufValue {
    U8(u8),
    I8(i8),
    U16(u16),
    I16(i16),
    U32(u32),
    I32(i32),
    F32(f32),
    Bool(bool),
    Str(String),
    Array(Vec<GgufValue>),
    U64(u64),
    I64(i64),
    F64(f64),
}

impl GgufValue {
    pub fn as_str(&self) -> Option<&str> {
        match self {
            Self::Str(s) => Some(s.as_str()),
            _ => None,
        }
    }

    pub fn as_u32(&self) -> Option<u32> {
        match *self {
            Self::U8(v) => Some(v as u32),
            Self::U16(v) => Some(v as u32),
            Self::U32(v) => Some(v),
            Self::U64(v) => u32::try_from(v).ok(),
            Self::I8(v) if v >= 0 => Some(v as u32),
            Self::I16(v) if v >= 0 => Some(v as u32),
            Self::I32(v) if v >= 0 => Some(v as u32),
            Self::I64(v) if v >= 0 => u32::try_from(v).ok(),
            _ => None,
        }
    }

    pub fn as_i64(&self) -> Option<i64> {
        match *self {
            Self::U8(v) => Some(v as i64),
            Self::I8(v) => Some(v as i64),
            Self::U16(v) => Some(v as i64),
            Self::I16(v) => Some(v as i64),
            Self::U32(v) => Some(v as i64),
            Self::I32(v) => Some(v as i64),
            Self::U64(v) => i64::try_from(v).ok(),
            Self::I64(v) => Some(v),
            _ => None,
        }
    }

    pub fn as_f32(&self) -> Option<f32> {
        match *self {
            Self::F32(v) => Some(v),
            Self::F64(v) => Some(v as f32),
            _ => None,
        }
    }
}

#[derive(Debug, Clone)]
struct TensorInfo {
    /// Row-major PyTorch shape (reversed from GGUF's `ne`).
    shape: Vec<usize>,
    dtype: Dtype,
    offset: usize,
    byte_len: usize,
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

/// Memory-mapped or in-memory GGUF v2/v3 file.
pub struct GgufFile {
    backing: Backing,
    data_offset: usize,
    pub version: u32,
    pub metadata: HashMap<String, GgufValue>,
    tensors: HashMap<String, TensorInfo>,
}

struct Cursor<'a> {
    buf: &'a [u8],
    pos: usize,
}

impl<'a> Cursor<'a> {
    fn new(buf: &'a [u8]) -> Self {
        Self { buf, pos: 0 }
    }

    fn take(&mut self, n: usize) -> Result<&'a [u8]> {
        let end = self
            .pos
            .checked_add(n)
            .ok_or_else(|| EngineError::Format("GGUF offset overflow".into()))?;
        if end > self.buf.len() {
            return Err(EngineError::Format(format!(
                "GGUF truncated: need {n} bytes at offset {}, file len {}",
                self.pos,
                self.buf.len()
            )));
        }
        let s = &self.buf[self.pos..end];
        self.pos = end;
        Ok(s)
    }

    fn u8(&mut self) -> Result<u8> {
        Ok(self.take(1)?[0])
    }

    fn i8(&mut self) -> Result<i8> {
        Ok(self.u8()? as i8)
    }

    fn u16(&mut self) -> Result<u16> {
        let b = self.take(2)?;
        Ok(u16::from_le_bytes([b[0], b[1]]))
    }

    fn i16(&mut self) -> Result<i16> {
        Ok(self.u16()? as i16)
    }

    fn u32(&mut self) -> Result<u32> {
        let b = self.take(4)?;
        Ok(u32::from_le_bytes([b[0], b[1], b[2], b[3]]))
    }

    fn i32(&mut self) -> Result<i32> {
        Ok(self.u32()? as i32)
    }

    fn u64(&mut self) -> Result<u64> {
        let b = self.take(8)?;
        Ok(u64::from_le_bytes(b.try_into().unwrap()))
    }

    fn i64(&mut self) -> Result<i64> {
        Ok(self.u64()? as i64)
    }

    fn f32(&mut self) -> Result<f32> {
        Ok(f32::from_bits(self.u32()?))
    }

    fn f64(&mut self) -> Result<f64> {
        Ok(f64::from_bits(self.u64()?))
    }

    fn string(&mut self) -> Result<String> {
        let len = usize::try_from(self.u64()?)
            .map_err(|_| EngineError::Format("GGUF string length overflow".into()))?;
        let bytes = self.take(len)?;
        std::str::from_utf8(bytes)
            .map(|s| s.to_owned())
            .map_err(|e| EngineError::Format(format!("invalid UTF-8 in GGUF string: {e}")))
    }

    fn value(&mut self, vtype: u32, depth: usize) -> Result<GgufValue> {
        if depth > MAX_GGUF_ARRAY_DEPTH {
            return Err(EngineError::Format(
                "GGUF metadata array nesting exceeds limit".into(),
            ));
        }
        match vtype {
            0 => Ok(GgufValue::U8(self.u8()?)),
            1 => Ok(GgufValue::I8(self.i8()?)),
            2 => Ok(GgufValue::U16(self.u16()?)),
            3 => Ok(GgufValue::I16(self.i16()?)),
            4 => Ok(GgufValue::U32(self.u32()?)),
            5 => Ok(GgufValue::I32(self.i32()?)),
            6 => Ok(GgufValue::F32(self.f32()?)),
            7 => Ok(GgufValue::Bool(self.u8()? != 0)),
            8 => Ok(GgufValue::Str(self.string()?)),
            9 => {
                let elem_type = self.u32()?;
                let count = usize::try_from(self.u64()?)
                    .map_err(|_| EngineError::Format("GGUF array length overflow".into()))?;
                let mut items = Vec::with_capacity(count.min(MAX_PREALLOC));
                for _ in 0..count {
                    items.push(self.value(elem_type, depth + 1)?);
                }
                Ok(GgufValue::Array(items))
            }
            10 => Ok(GgufValue::U64(self.u64()?)),
            11 => Ok(GgufValue::I64(self.i64()?)),
            12 => Ok(GgufValue::F64(self.f64()?)),
            _ => Err(EngineError::Format(format!(
                "unknown GGUF metadata value type {vtype}"
            ))),
        }
    }
}

fn ggml_type_to_dtype(ggml_type: u32, name: &str) -> Result<Dtype> {
    match ggml_type {
        GGML_TYPE_F32 => Ok(Dtype::F32),
        GGML_TYPE_F16 => Ok(Dtype::F16),
        GGML_TYPE_BF16 => Ok(Dtype::Bf16),
        GGML_TYPE_Q8_0 => Ok(Dtype::Q8_0),
        GGML_TYPE_Q4_0 => Ok(Dtype::Q4_0),
        other => Err(EngineError::UnsupportedDtype {
            name: name.to_owned(),
            dtype: format!("ggml_type({other})"),
        }),
    }
}

fn align_up(offset: usize, alignment: usize) -> usize {
    if alignment <= 1 {
        return offset;
    }
    let rem = offset % alignment;
    if rem == 0 {
        offset
    } else {
        offset + (alignment - rem)
    }
}

impl GgufFile {
    /// Opens and memory-maps a GGUF v2/v3 file from disk.
    pub fn open(path: impl AsRef<Path>) -> Result<Self> {
        let file = File::open(path)?;
        // SAFETY: file is opened read-only and held for the lifetime of Mmap.
        let mmap = unsafe { Mmap::map(&file)? };
        Self::parse(Backing::Mmap(mmap))
    }

    /// Parses a GGUF v2/v3 file from an owned byte buffer.
    pub fn from_bytes(bytes: Vec<u8>) -> Result<Self> {
        Self::parse(Backing::Bytes(bytes))
    }

    fn parse(backing: Backing) -> Result<Self> {
        let buf = backing.as_slice();
        let mut cur = Cursor::new(buf);

        let magic = cur.take(4)?;
        if magic != GGUF_MAGIC {
            return Err(EngineError::Format("bad GGUF magic header".into()));
        }
        let version = cur.u32()?;
        if version != 2 && version != 3 {
            return Err(EngineError::Format(format!(
                "unsupported GGUF version {version} (expected 2 or 3)"
            )));
        }
        let tensor_count = usize::try_from(cur.u64()?)
            .map_err(|_| EngineError::Format("GGUF tensor_count overflow".into()))?;
        let kv_count = usize::try_from(cur.u64()?)
            .map_err(|_| EngineError::Format("GGUF kv_count overflow".into()))?;

        let mut metadata = HashMap::with_capacity(kv_count.min(MAX_PREALLOC));
        for _ in 0..kv_count {
            let key = cur.string()?;
            let vtype = cur.u32()?;
            let val = cur.value(vtype, 0)?;
            metadata.insert(key, val);
        }

        let alignment = metadata
            .get("general.alignment")
            .and_then(|v| v.as_u32())
            .map(|v| v as usize)
            .filter(|&a| a > 0 && a.is_power_of_two())
            .unwrap_or(DEFAULT_ALIGNMENT);

        let mut tensors = HashMap::with_capacity(tensor_count.min(MAX_PREALLOC));
        for _ in 0..tensor_count {
            let name = cur.string()?;
            let n_dims = cur.u32()? as usize;
            if n_dims > MAX_GGUF_RANK {
                return Err(EngineError::Format(format!(
                    "GGUF tensor {name} rank {n_dims} exceeds max {MAX_GGUF_RANK}"
                )));
            }
            let mut ne = Vec::with_capacity(n_dims);
            for _ in 0..n_dims {
                let d = usize::try_from(cur.u64()?)
                    .map_err(|_| EngineError::Format("GGUF tensor dim overflow".into()))?;
                ne.push(d);
            }
            // Reverse GGML innermost-first dims -> standard row-major PyTorch order.
            ne.reverse();
            let ggml_type = cur.u32()?;
            let offset = usize::try_from(cur.u64()?)
                .map_err(|_| EngineError::Format("GGUF tensor offset overflow".into()))?;
            let dtype = ggml_type_to_dtype(ggml_type, &name)?;
            let n_elems: usize = ne
                .iter()
                .try_fold(1usize, |acc, &d| acc.checked_mul(d))
                .ok_or_else(|| EngineError::Format(format!("shape overflow for {name}")))?;
            let byte_len = dtype.byte_len(n_elems)?;
            tensors.insert(
                name,
                TensorInfo {
                    shape: ne,
                    dtype,
                    offset,
                    byte_len,
                },
            );
        }

        let data_offset = align_up(cur.pos, alignment);
        // Validate every tensor slice fits within file bounds.
        for (name, info) in &tensors {
            let start = data_offset
                .checked_add(info.offset)
                .ok_or_else(|| EngineError::Format(format!("offset overflow for {name}")))?;
            let end = start
                .checked_add(info.byte_len)
                .ok_or_else(|| EngineError::Format(format!("end offset overflow for {name}")))?;
            if end > buf.len() {
                return Err(EngineError::Format(format!(
                    "GGUF tensor {name} exceeds file bounds ({end} > {})",
                    buf.len()
                )));
            }
        }

        Ok(Self {
            backing,
            data_offset,
            version,
            metadata,
            tensors,
        })
    }

    /// Returns a zero-copy byte slice referencing `name` inside the mapped GGUF buffer.
    pub fn raw_slice(&self, name: &str) -> Result<(Dtype, &[usize], &[u8])> {
        let info = self
            .tensors
            .get(name)
            .ok_or_else(|| EngineError::MissingTensor(name.to_owned()))?;
        let start = self.data_offset + info.offset;
        let end = start + info.byte_len;
        Ok((
            info.dtype,
            &info.shape,
            &self.backing.as_slice()[start..end],
        ))
    }

    /// Minimal GGUF v3 writer used by tests and conversion helpers.
    pub fn encode_v3(
        metadata: &[(&str, GgufValue)],
        tensors: &[(&str, Dtype, &[usize], &[u8])],
    ) -> Result<Vec<u8>> {
        let mut out = Vec::new();
        out.extend_from_slice(GGUF_MAGIC);
        out.extend_from_slice(&3u32.to_le_bytes());
        out.extend_from_slice(&(tensors.len() as u64).to_le_bytes());
        out.extend_from_slice(&(metadata.len() as u64).to_le_bytes());

        fn write_str(out: &mut Vec<u8>, s: &str) {
            out.extend_from_slice(&(s.len() as u64).to_le_bytes());
            out.extend_from_slice(s.as_bytes());
        }
        fn val_type(v: &GgufValue) -> u32 {
            match v {
                GgufValue::U8(_) => 0,
                GgufValue::I8(_) => 1,
                GgufValue::U16(_) => 2,
                GgufValue::I16(_) => 3,
                GgufValue::U32(_) => 4,
                GgufValue::I32(_) => 5,
                GgufValue::F32(_) => 6,
                GgufValue::Bool(_) => 7,
                GgufValue::Str(_) => 8,
                GgufValue::Array(_) => 9,
                GgufValue::U64(_) => 10,
                GgufValue::I64(_) => 11,
                GgufValue::F64(_) => 12,
            }
        }
        fn write_val(out: &mut Vec<u8>, v: &GgufValue) {
            match v {
                GgufValue::U8(x) => out.push(*x),
                GgufValue::I8(x) => out.push(*x as u8),
                GgufValue::U16(x) => out.extend_from_slice(&x.to_le_bytes()),
                GgufValue::I16(x) => out.extend_from_slice(&x.to_le_bytes()),
                GgufValue::U32(x) => out.extend_from_slice(&x.to_le_bytes()),
                GgufValue::I32(x) => out.extend_from_slice(&x.to_le_bytes()),
                GgufValue::F32(x) => out.extend_from_slice(&x.to_le_bytes()),
                GgufValue::Bool(x) => out.push(u8::from(*x)),
                GgufValue::Str(s) => write_str(out, s),
                GgufValue::Array(items) => {
                    let et = items.first().map(val_type).unwrap_or(5);
                    out.extend_from_slice(&et.to_le_bytes());
                    out.extend_from_slice(&(items.len() as u64).to_le_bytes());
                    for it in items {
                        write_val(out, it);
                    }
                }
                GgufValue::U64(x) => out.extend_from_slice(&x.to_le_bytes()),
                GgufValue::I64(x) => out.extend_from_slice(&x.to_le_bytes()),
                GgufValue::F64(x) => out.extend_from_slice(&x.to_le_bytes()),
            }
        }

        for (k, v) in metadata {
            write_str(&mut out, k);
            out.extend_from_slice(&val_type(v).to_le_bytes());
            write_val(&mut out, v);
        }

        let mut running_offset = 0usize;
        let mut offsets = Vec::with_capacity(tensors.len());
        for (name, dtype, shape, data) in tensors {
            let n_elems: usize = shape.iter().product();
            let expected = dtype.byte_len(n_elems)?;
            if data.len() != expected {
                return Err(EngineError::Format(format!(
                    "encode_v3 tensor {name}: expected {expected} bytes, got {}",
                    data.len()
                )));
            }
            write_str(&mut out, name);
            out.extend_from_slice(&(shape.len() as u32).to_le_bytes());
            // Write reversed (GGML innermost-first).
            for &d in shape.iter().rev() {
                out.extend_from_slice(&(d as u64).to_le_bytes());
            }
            let gt = match dtype {
                Dtype::F32 => GGML_TYPE_F32,
                Dtype::F16 => GGML_TYPE_F16,
                Dtype::Bf16 => GGML_TYPE_BF16,
                Dtype::Q8_0 => GGML_TYPE_Q8_0,
                Dtype::Q4_0 => GGML_TYPE_Q4_0,
            };
            out.extend_from_slice(&gt.to_le_bytes());
            out.extend_from_slice(&(running_offset as u64).to_le_bytes());
            offsets.push(running_offset);
            running_offset = align_up(running_offset + data.len(), DEFAULT_ALIGNMENT);
        }

        let header_end = align_up(out.len(), DEFAULT_ALIGNMENT);
        out.resize(header_end, 0);
        for ((_, _, _, data), off) in tensors.iter().zip(offsets.iter()) {
            let abs = header_end + off;
            if out.len() < abs {
                out.resize(abs, 0);
            }
            out.extend_from_slice(data);
        }
        Ok(out)
    }
}

impl WeightSource for GgufFile {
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

    fn meta_str(&self, key: &str) -> Option<&str> {
        self.metadata.get(key)?.as_str()
    }

    fn meta_u32(&self, key: &str) -> Option<u32> {
        self.metadata.get(key)?.as_u32()
    }

    fn meta_f32(&self, key: &str) -> Option<f32> {
        self.metadata.get(key)?.as_f32()
    }

    fn meta_i64_array(&self, key: &str) -> Option<Vec<i64>> {
        match self.metadata.get(key)? {
            GgufValue::Array(items) => items.iter().map(|v| v.as_i64()).collect(),
            _ => None,
        }
    }

    fn meta_str_array(&self, key: &str) -> Option<Vec<String>> {
        match self.metadata.get(key)? {
            GgufValue::Array(items) => items
                .iter()
                .map(|v| v.as_str().map(str::to_owned))
                .collect(),
            _ => None,
        }
    }
}
