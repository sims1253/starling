//! Single-file 256-byte-aligned mmap'd cache for repacked GPU weights.
//!
//! Avoids repeating load-time `BF16 -> FP16` conversion and `Q8_0` quantization
//! across `starling-engine` restarts. Each cache file is validated against:
//! - magic bytes and binary format version
//! - engine version hash (compile-time crate version + cache schema tag)
//! - GPU quantization policy and backend capability flags
//! - source checkpoint byte length and fast sampled FNV-1a fingerprint
//! - header and entry-table FNV-1a checksums
//! - 256-byte alignment and strict bounds checking on every payload slice
//!
//! Updates use atomic write-to-temp + `sync_all` + rename so readers never
//! observe partially written files, and any corrupt/stale cache falls back
//! seamlessly to live repacking.

use crate::backend::GpuQuantPolicy;
use std::fs::{File, OpenOptions};
use std::io::{BufWriter, Read, Seek, SeekFrom, Write};
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};

/// Magic prefix identifying Starling GPU weight cache files.
pub const CACHE_MAGIC: &[u8; 8] = b"STLRWC01";
/// Binary layout version (bump whenever header/entry layout or packing changes).
pub const CACHE_FORMAT_VERSION: u32 = 1;
/// Required byte alignment for the header, data section, and every blob offset.
pub const CACHE_ALIGN: u64 = 256;
/// Fixed size of the file header in bytes.
pub const HEADER_SIZE: usize = 256;
/// Fixed size of each entry descriptor in bytes.
pub const ENTRY_SIZE: usize = 64;

const FNV_OFFSET_BASIS: u64 = 0xcbf2_9ce4_8422_2325;
const FNV_PRIME: u64 = 0x0000_0100_0000_01b3;
const SAMPLE_WINDOW: usize = 4096;
const SAMPLE_COUNT: usize = 30;
const MAX_ENTRIES: usize = 16_384;

/// Backend capability bit: native FP16 shader packing enabled.
pub const CAP_USE_F16: u32 = 1 << 0;
/// Backend capability bit: `vec4<u32>` loads supported.
pub const CAP_VEC4_U32: u32 = 1 << 1;
/// Backend capability bit: uniform hardware plane size (32 or 64).
pub const CAP_FIXED_PLANE: u32 = 1 << 2;

static TMP_NONCE: AtomicU64 = AtomicU64::new(0);

/// Weight payload encoding stored inside the cache.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[repr(u8)]
pub enum CachedWeightKind {
    F32 = 0,
    PackedF16 = 1,
    PackedBf16 = 2,
    PackedQ8_0 = 3,
}

impl CachedWeightKind {
    fn from_u8(v: u8) -> Option<Self> {
        match v {
            0 => Some(Self::F32),
            1 => Some(Self::PackedF16),
            2 => Some(Self::PackedBf16),
            3 => Some(Self::PackedQ8_0),
            _ => None,
        }
    }
}

/// Identifies a source checkpoint and its sidecar weight-cache file.
#[derive(Debug, Clone)]
pub struct WeightCacheTarget {
    pub source_path: PathBuf,
    pub cache_path: PathBuf,
    pub quant_policy: GpuQuantPolicy,
    pub backend_caps: u32,
}

impl WeightCacheTarget {
    /// Resolves the sidecar cache path for `source_path`, respecting
    /// `STARLING_GPU_CACHE=0` (disable) and `STARLING_GPU_CACHE_DIR` (override).
    pub fn for_source(
        source_path: &Path,
        quant_policy: GpuQuantPolicy,
        backend_caps: u32,
    ) -> Option<Self> {
        if cache_disabled_by_env() {
            return None;
        }
        let cache_path = default_cache_path(source_path);
        Some(Self {
            source_path: source_path.to_path_buf(),
            cache_path,
            quant_policy,
            backend_caps,
        })
    }

    /// Constructs a target with an explicit cache file path (useful for tests/tools).
    pub fn with_path(
        source_path: &Path,
        cache_path: &Path,
        quant_policy: GpuQuantPolicy,
        backend_caps: u32,
    ) -> Self {
        Self {
            source_path: source_path.to_path_buf(),
            cache_path: cache_path.to_path_buf(),
            quant_policy,
            backend_caps,
        }
    }
}

fn cache_disabled_by_env() -> bool {
    std::env::var("STARLING_GPU_CACHE")
        .map(|v| {
            matches!(
                v.trim().to_ascii_lowercase().as_str(),
                "0" | "false" | "no" | "off"
            )
        })
        .unwrap_or(false)
}

/// Default sidecar path: `<source>.wcache`, or `<STARLING_GPU_CACHE_DIR>/<hash>.wcache`.
pub fn default_cache_path(source_path: &Path) -> PathBuf {
    if let Ok(dir) = std::env::var("STARLING_GPU_CACHE_DIR") {
        let trimmed = dir.trim();
        if !trimmed.is_empty() {
            let key = source_path
                .canonicalize()
                .unwrap_or_else(|_| source_path.to_path_buf());
            let hash = fnv1a_bytes(key.to_string_lossy().as_bytes());
            return PathBuf::from(trimmed).join(format!("{hash:016x}.wcache"));
        }
    }
    let mut os = source_path.as_os_str().to_os_string();
    os.push(".wcache");
    PathBuf::from(os)
}

/// Encodes `GpuQuantPolicy` to a stable integer tag for the cache header.
pub fn quant_policy_code(policy: GpuQuantPolicy) -> u32 {
    match policy {
        GpuQuantPolicy::HybridF16EncQ8Dec => 0,
        GpuQuantPolicy::F16 => 1,
        GpuQuantPolicy::Bf16 => 2,
        GpuQuantPolicy::AllQ8_0 => 3,
    }
}

/// Stable hash tying cache files to this engine version and packing schema.
pub fn engine_version_hash() -> u64 {
    let tag = concat!("starling-engine:", env!("CARGO_PKG_VERSION"), ":wcache-v1");
    fnv1a_bytes(tag.as_bytes())
}

#[inline]
fn fnv1a_update(mut hash: u64, bytes: &[u8]) -> u64 {
    for &b in bytes {
        hash ^= b as u64;
        hash = hash.wrapping_mul(FNV_PRIME);
    }
    hash
}

#[inline]
fn fnv1a_bytes(bytes: &[u8]) -> u64 {
    fnv1a_update(FNV_OFFSET_BASIS, bytes)
}

#[inline]
fn align_up(value: u64, align: u64) -> Option<u64> {
    let mask = align - 1;
    value.checked_add(mask).map(|v| v & !mask)
}

/// Computes `(file_size, sampled_fnv1a)` over `path` in constant bounded I/O.
///
/// Files up to 256 KiB are hashed in full; larger checkpoints hash the first
/// 4 KiB, last 4 KiB, and 30 evenly spaced 4 KiB windows across the interior.
pub fn sampled_fnv1a_file(path: &Path) -> std::io::Result<(u64, u64)> {
    let mut file = File::open(path)?;
    let size = file.metadata()?.len();
    let mut hash = fnv1a_update(FNV_OFFSET_BASIS, &size.to_le_bytes());
    let mut buf = vec![0u8; SAMPLE_WINDOW];

    if size <= (SAMPLE_WINDOW * 64) as u64 {
        loop {
            let n = file.read(&mut buf)?;
            if n == 0 {
                break;
            }
            hash = fnv1a_update(hash, &buf[..n]);
        }
        return Ok((size, hash));
    }

    // First window.
    file.read_exact(&mut buf)?;
    hash = fnv1a_update(hash, &buf);

    // Interior windows evenly spaced across the file.
    let max_offset = size - SAMPLE_WINDOW as u64;
    for i in 1..=SAMPLE_COUNT {
        let offset = (max_offset as u128 * i as u128 / (SAMPLE_COUNT as u128 + 1)) as u64;
        file.seek(SeekFrom::Start(offset))?;
        file.read_exact(&mut buf)?;
        hash = fnv1a_update(hash, &buf);
    }

    // Last window.
    file.seek(SeekFrom::Start(max_offset))?;
    file.read_exact(&mut buf)?;
    hash = fnv1a_update(hash, &buf);

    Ok((size, hash))
}

/// Parsed descriptor for one cached weight matrix.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct WeightCacheEntry {
    pub entry_index: u32,
    pub kind: CachedWeightKind,
    pub has_bias: bool,
    pub out_features: u32,
    pub in_features: u32,
    pub primary_offset: u64,
    pub primary_len: u64,
    pub secondary_offset: u64,
    pub secondary_len: u64,
    pub bias_offset: u64,
    pub bias_len: u64,
}

impl WeightCacheEntry {
    fn encode(&self, out: &mut [u8; ENTRY_SIZE]) {
        out.fill(0);
        out[0..4].copy_from_slice(&self.entry_index.to_le_bytes());
        out[4] = self.kind as u8;
        out[5] = u8::from(self.has_bias);
        out[8..12].copy_from_slice(&self.out_features.to_le_bytes());
        out[12..16].copy_from_slice(&self.in_features.to_le_bytes());
        out[16..24].copy_from_slice(&self.primary_offset.to_le_bytes());
        out[24..32].copy_from_slice(&self.primary_len.to_le_bytes());
        out[32..40].copy_from_slice(&self.secondary_offset.to_le_bytes());
        out[40..48].copy_from_slice(&self.secondary_len.to_le_bytes());
        out[48..56].copy_from_slice(&self.bias_offset.to_le_bytes());
        out[56..64].copy_from_slice(&self.bias_len.to_le_bytes());
    }

    fn decode(src: &[u8]) -> Option<Self> {
        if src.len() != ENTRY_SIZE {
            return None;
        }
        let kind = CachedWeightKind::from_u8(src[4])?;
        let has_bias = match src[5] {
            0 => false,
            1 => true,
            _ => return None,
        };
        let reserved = u16::from_le_bytes([src[6], src[7]]);
        if reserved != 0 {
            return None;
        }
        Some(Self {
            entry_index: u32::from_le_bytes(src[0..4].try_into().ok()?),
            kind,
            has_bias,
            out_features: u32::from_le_bytes(src[8..12].try_into().ok()?),
            in_features: u32::from_le_bytes(src[12..16].try_into().ok()?),
            primary_offset: u64::from_le_bytes(src[16..24].try_into().ok()?),
            primary_len: u64::from_le_bytes(src[24..32].try_into().ok()?),
            secondary_offset: u64::from_le_bytes(src[32..40].try_into().ok()?),
            secondary_len: u64::from_le_bytes(src[40..48].try_into().ok()?),
            bias_offset: u64::from_le_bytes(src[48..56].try_into().ok()?),
            bias_len: u64::from_le_bytes(src[56..64].try_into().ok()?),
        })
    }

    fn validate_shape_and_bounds(&self, data_offset: u64, total_bytes: u64) -> bool {
        let out_f = self.out_features as u64;
        let in_f = self.in_features as u64;
        let Some(elems) = out_f.checked_mul(in_f) else {
            return false;
        };
        if elems == 0 {
            return false;
        }
        let (exp_primary, exp_secondary) = match self.kind {
            CachedWeightKind::F32 => (elems.checked_mul(4), Some(0)),
            CachedWeightKind::PackedF16 | CachedWeightKind::PackedBf16 => {
                if !in_f.is_multiple_of(2) {
                    return false;
                }
                (elems.checked_mul(2), Some(0))
            }
            CachedWeightKind::PackedQ8_0 => {
                if !in_f.is_multiple_of(32) {
                    return false;
                }
                let blocks = elems / 32;
                (Some(elems), blocks.checked_mul(4))
            }
        };
        if exp_primary != Some(self.primary_len) || exp_secondary != Some(self.secondary_len) {
            return false;
        }
        let check_slice = |off: u64, len: u64| -> bool {
            off >= data_offset
                && off.is_multiple_of(CACHE_ALIGN)
                && off.checked_add(len).is_some_and(|end| end <= total_bytes)
        };
        if !check_slice(self.primary_offset, self.primary_len) {
            return false;
        }
        if self.secondary_len > 0 {
            if !check_slice(self.secondary_offset, self.secondary_len) {
                return false;
            }
        } else if self.secondary_offset != 0 {
            return false;
        }
        if self.has_bias {
            let Some(exp_bias) = out_f.checked_mul(4) else {
                return false;
            };
            if self.bias_len != exp_bias || !check_slice(self.bias_offset, self.bias_len) {
                return false;
            }
        } else if self.bias_offset != 0 || self.bias_len != 0 {
            return false;
        }
        true
    }
}

/// Validated, memory-mapped repacked GPU weight cache.
pub struct MappedWeightCache {
    mmap: memmap2::Mmap,
    entries: Vec<WeightCacheEntry>,
}

impl MappedWeightCache {
    /// Opens and strictly validates an existing cache file for `target`.
    /// Returns `None` on missing, stale, incompatible, or corrupted files.
    pub fn open(target: &WeightCacheTarget) -> Option<Self> {
        let (src_size, src_fp) = sampled_fnv1a_file(&target.source_path).ok()?;
        let file = File::open(&target.cache_path).ok()?;
        let file_len = file.metadata().ok()?.len();
        if file_len < HEADER_SIZE as u64 {
            return None;
        }
        // SAFETY: Starling updates cache files exclusively via write-to-temp + rename,
        // never mutating or truncating an existing cache file in place.
        let mmap = unsafe { memmap2::Mmap::map(&file).ok()? };
        #[cfg(unix)]
        let _ = mmap.advise(memmap2::Advice::Sequential);
        if mmap.len() as u64 != file_len {
            return None;
        }

        let hdr = &mmap[..HEADER_SIZE];
        if &hdr[0..8] != CACHE_MAGIC {
            return None;
        }
        let format_version = u32::from_le_bytes(hdr[8..12].try_into().ok()?);
        let quant_policy = u32::from_le_bytes(hdr[12..16].try_into().ok()?);
        let backend_caps = u32::from_le_bytes(hdr[16..20].try_into().ok()?);
        let entry_count = u32::from_le_bytes(hdr[20..24].try_into().ok()?) as usize;
        let eng_hash = u64::from_le_bytes(hdr[24..32].try_into().ok()?);
        let cached_src_size = u64::from_le_bytes(hdr[32..40].try_into().ok()?);
        let cached_src_fp = u64::from_le_bytes(hdr[40..48].try_into().ok()?);
        let table_offset = u64::from_le_bytes(hdr[48..56].try_into().ok()?);
        let data_offset = u64::from_le_bytes(hdr[56..64].try_into().ok()?);
        let total_bytes = u64::from_le_bytes(hdr[64..72].try_into().ok()?);
        let table_checksum = u64::from_le_bytes(hdr[72..80].try_into().ok()?);
        let header_checksum = u64::from_le_bytes(hdr[80..88].try_into().ok()?);

        if fnv1a_bytes(&hdr[0..80]) != header_checksum {
            return None;
        }
        if format_version != CACHE_FORMAT_VERSION
            || quant_policy != quant_policy_code(target.quant_policy)
            || backend_caps != target.backend_caps
            || eng_hash != engine_version_hash()
            || cached_src_size != src_size
            || cached_src_fp != src_fp
            || total_bytes != file_len
            || table_offset != HEADER_SIZE as u64
            || !data_offset.is_multiple_of(CACHE_ALIGN)
            || entry_count > MAX_ENTRIES
        {
            return None;
        }

        let table_bytes = (entry_count as u64).checked_mul(ENTRY_SIZE as u64)?;
        let expected_data_offset = align_up(table_offset.checked_add(table_bytes)?, CACHE_ALIGN)?;
        if data_offset != expected_data_offset || data_offset > total_bytes {
            return None;
        }

        let table_start = table_offset as usize;
        let table_end = table_start.checked_add(table_bytes as usize)?;
        let table_slice = &mmap[table_start..table_end];
        if fnv1a_bytes(table_slice) != table_checksum {
            return None;
        }

        let mut entries = Vec::with_capacity(entry_count);
        for i in 0..entry_count {
            let entry = WeightCacheEntry::decode(&table_slice[i * ENTRY_SIZE..(i + 1) * ENTRY_SIZE])?;
            if entry.entry_index as usize != i {
                return None;
            }
            if !entry.validate_shape_and_bounds(data_offset, total_bytes) {
                return None;
            }
            entries.push(entry);
        }

        // Verify strictly monotonic non-overlapping payload layout.
        let mut cursor = data_offset;
        for entry in &entries {
            if entry.primary_offset < cursor {
                return None;
            }
            cursor = align_up(entry.primary_offset.checked_add(entry.primary_len)?, CACHE_ALIGN)?;
            if entry.secondary_len > 0 {
                if entry.secondary_offset < cursor {
                    return None;
                }
                cursor =
                    align_up(entry.secondary_offset.checked_add(entry.secondary_len)?, CACHE_ALIGN)?;
            }
            if entry.has_bias {
                if entry.bias_offset < cursor {
                    return None;
                }
                cursor = align_up(entry.bias_offset.checked_add(entry.bias_len)?, CACHE_ALIGN)?;
            }
        }
        if cursor > total_bytes {
            return None;
        }

        Some(Self { mmap, entries })
    }

    pub fn entry_count(&self) -> usize {
        self.entries.len()
    }

    pub fn get(&self, index: usize) -> Option<(&WeightCacheEntry, &[u8], Option<&[u8]>, Option<&[u8]>)> {
        let entry = self.entries.get(index)?;
        let primary = self.slice(entry.primary_offset, entry.primary_len)?;
        let secondary = if entry.secondary_len > 0 {
            Some(self.slice(entry.secondary_offset, entry.secondary_len)?)
        } else {
            None
        };
        let bias = if entry.has_bias {
            Some(self.slice(entry.bias_offset, entry.bias_len)?)
        } else {
            None
        };
        Some((entry, primary, secondary, bias))
    }

    fn slice(&self, offset: u64, len: u64) -> Option<&[u8]> {
        let start = usize::try_from(offset).ok()?;
        let end = start.checked_add(usize::try_from(len).ok()?)?;
        self.mmap.get(start..end)
    }
}

struct PendingEntry {
    kind: CachedWeightKind,
    out_features: u32,
    in_features: u32,
    primary: Vec<u8>,
    secondary: Option<Vec<u8>>,
    bias: Option<Vec<u8>>,
}

/// Accumulates repacked GPU weights and writes a single 256-byte-aligned cache
/// file atomically via temp file + `sync_all` + rename.
pub struct WeightCacheBuilder {
    target: WeightCacheTarget,
    entries: Vec<PendingEntry>,
}

impl WeightCacheBuilder {
    pub fn new(target: WeightCacheTarget) -> Self {
        Self {
            target,
            entries: Vec::new(),
        }
    }

    pub fn push(
        &mut self,
        kind: CachedWeightKind,
        out_features: usize,
        in_features: usize,
        primary: Vec<u8>,
        secondary: Option<Vec<u8>>,
        bias: Option<Vec<u8>>,
    ) {
        let Ok(out_f) = u32::try_from(out_features) else {
            return;
        };
        let Ok(in_f) = u32::try_from(in_features) else {
            return;
        };
        self.entries.push(PendingEntry {
            kind,
            out_features: out_f,
            in_features: in_f,
            primary,
            secondary,
            bias,
        });
    }

    /// Commits the cache file atomically.
    pub fn finish(self) -> std::io::Result<()> {
        if self.entries.is_empty() {
            return Ok(());
        }
        let (src_size, src_fp) = sampled_fnv1a_file(&self.target.source_path)?;

        let table_offset = HEADER_SIZE as u64;
        let table_len = (self.entries.len() as u64)
            .checked_mul(ENTRY_SIZE as u64)
            .ok_or_else(|| std::io::Error::other("weight cache table overflow"))?;
        let data_offset = align_up(
            table_offset
                .checked_add(table_len)
                .ok_or_else(|| std::io::Error::other("weight cache offset overflow"))?,
            CACHE_ALIGN,
        )
        .ok_or_else(|| std::io::Error::other("weight cache align overflow"))?;

        let mut cursor = data_offset;
        let mut table = Vec::with_capacity(self.entries.len() * ENTRY_SIZE);
        for (i, pe) in self.entries.iter().enumerate() {
            let primary_offset = cursor;
            let primary_len = pe.primary.len() as u64;
            cursor = align_up(
                cursor
                    .checked_add(primary_len)
                    .ok_or_else(|| std::io::Error::other("weight cache size overflow"))?,
                CACHE_ALIGN,
            )
            .ok_or_else(|| std::io::Error::other("weight cache align overflow"))?;

            let (secondary_offset, secondary_len) = match &pe.secondary {
                Some(sec) if !sec.is_empty() => {
                    let off = cursor;
                    let len = sec.len() as u64;
                    cursor = align_up(
                        cursor
                            .checked_add(len)
                            .ok_or_else(|| std::io::Error::other("weight cache size overflow"))?,
                        CACHE_ALIGN,
                    )
                    .ok_or_else(|| std::io::Error::other("weight cache align overflow"))?;
                    (off, len)
                }
                _ => (0, 0),
            };

            let (bias_offset, bias_len) = match &pe.bias {
                Some(b) if !b.is_empty() => {
                    let off = cursor;
                    let len = b.len() as u64;
                    cursor = align_up(
                        cursor
                            .checked_add(len)
                            .ok_or_else(|| std::io::Error::other("weight cache size overflow"))?,
                        CACHE_ALIGN,
                    )
                    .ok_or_else(|| std::io::Error::other("weight cache align overflow"))?;
                    (off, len)
                }
                _ => (0, 0),
            };

            let desc = WeightCacheEntry {
                entry_index: i as u32,
                kind: pe.kind,
                has_bias: pe.bias.as_ref().is_some_and(|b| !b.is_empty()),
                out_features: pe.out_features,
                in_features: pe.in_features,
                primary_offset,
                primary_len,
                secondary_offset,
                secondary_len,
                bias_offset,
                bias_len,
            };
            let mut raw = [0u8; ENTRY_SIZE];
            desc.encode(&mut raw);
            table.extend_from_slice(&raw);
        }
        let total_bytes = cursor;
        let table_checksum = fnv1a_bytes(&table);

        let mut hdr = [0u8; HEADER_SIZE];
        hdr[0..8].copy_from_slice(CACHE_MAGIC);
        hdr[8..12].copy_from_slice(&CACHE_FORMAT_VERSION.to_le_bytes());
        hdr[12..16].copy_from_slice(&quant_policy_code(self.target.quant_policy).to_le_bytes());
        hdr[16..20].copy_from_slice(&self.target.backend_caps.to_le_bytes());
        hdr[20..24].copy_from_slice(&(self.entries.len() as u32).to_le_bytes());
        hdr[24..32].copy_from_slice(&engine_version_hash().to_le_bytes());
        hdr[32..40].copy_from_slice(&src_size.to_le_bytes());
        hdr[40..48].copy_from_slice(&src_fp.to_le_bytes());
        hdr[48..56].copy_from_slice(&table_offset.to_le_bytes());
        hdr[56..64].copy_from_slice(&data_offset.to_le_bytes());
        hdr[64..72].copy_from_slice(&total_bytes.to_le_bytes());
        hdr[72..80].copy_from_slice(&table_checksum.to_le_bytes());
        let header_checksum = fnv1a_bytes(&hdr[0..80]);
        hdr[80..88].copy_from_slice(&header_checksum.to_le_bytes());

        if let Some(parent) = self.target.cache_path.parent() {
            if !parent.as_os_str().is_empty() {
                std::fs::create_dir_all(parent)?;
            }
        }
        let nonce = TMP_NONCE.fetch_add(1, Ordering::Relaxed);
        let tmp_path = {
            let mut s = self.target.cache_path.as_os_str().to_os_string();
            s.push(format!(".{}.{nonce}.tmp", std::process::id()));
            PathBuf::from(s)
        };

        let write_result = (|| -> std::io::Result<()> {
            let file = OpenOptions::new()
                .write(true)
                .create_new(true)
                .open(&tmp_path)?;
            let mut w = BufWriter::with_capacity(1024 * 1024, file);
            w.write_all(&hdr)?;
            w.write_all(&table)?;

            let pad = vec![0u8; CACHE_ALIGN as usize];
            let mut pos = table_offset + table.len() as u64;
            let write_pad = |w: &mut BufWriter<File>, pos: &mut u64| -> std::io::Result<()> {
                let target_pos = (*pos + CACHE_ALIGN - 1) & !(CACHE_ALIGN - 1);
                let rem = (target_pos - *pos) as usize;
                if rem > 0 {
                    w.write_all(&pad[..rem])?;
                    *pos = target_pos;
                }
                Ok(())
            };
            write_pad(&mut w, &mut pos)?;

            for pe in &self.entries {
                w.write_all(&pe.primary)?;
                pos += pe.primary.len() as u64;
                write_pad(&mut w, &mut pos)?;
                if let Some(sec) = &pe.secondary {
                    if !sec.is_empty() {
                        w.write_all(sec)?;
                        pos += sec.len() as u64;
                        write_pad(&mut w, &mut pos)?;
                    }
                }
                if let Some(bias) = &pe.bias {
                    if !bias.is_empty() {
                        w.write_all(bias)?;
                        pos += bias.len() as u64;
                        write_pad(&mut w, &mut pos)?;
                    }
                }
            }
            debug_assert_eq!(pos, total_bytes);
            w.flush()?;
            w.into_inner()
                .map_err(|e| e.into_error())?
                .sync_all()?;
            std::fs::rename(&tmp_path, &self.target.cache_path)?;
            #[cfg(unix)]
            if let Some(parent) = self.target.cache_path.parent() {
                let dir = if parent.as_os_str().is_empty() {
                    Path::new(".")
                } else {
                    parent
                };
                if let Ok(d) = File::open(dir) {
                    let _ = d.sync_all();
                }
            }
            Ok(())
        })();

        if write_result.is_err() {
            let _ = std::fs::remove_file(&tmp_path);
        }
        write_result
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn temp_dir(label: &str) -> PathBuf {
        let dir = std::env::temp_dir().join(format!(
            "starling-wcache-{label}-{}-{}",
            std::process::id(),
            TMP_NONCE.fetch_add(1, Ordering::Relaxed)
        ));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        dir
    }

    #[test]
    fn roundtrip_alignment_and_staleness_checks() {
        let dir = temp_dir("roundtrip");
        let src = dir.join("model.gguf");
        let cache = dir.join("model.gguf.wcache");
        let mut model_bytes = vec![0x42u8; 512 * 1024];
        model_bytes[123_456] = 0x7f;
        std::fs::write(&src, &model_bytes).unwrap();

        let target = WeightCacheTarget::with_path(
            &src,
            &cache,
            GpuQuantPolicy::HybridF16EncQ8Dec,
            CAP_USE_F16 | CAP_VEC4_U32 | CAP_FIXED_PLANE,
        );

        let mut builder = WeightCacheBuilder::new(target.clone());
        let f16_bytes = vec![0xABu8; 64 * 32 * 2];
        let bias_bytes = vec![0x01u8; 64 * 4];
        builder.push(
            CachedWeightKind::PackedF16,
            64,
            32,
            f16_bytes.clone(),
            None,
            Some(bias_bytes.clone()),
        );
        let q8_qs = vec![7u8; 32 * 64];
        let q8_scales = vec![0x3Fu8; 32 * 2 * 4];
        builder.push(
            CachedWeightKind::PackedQ8_0,
            32,
            64,
            q8_qs.clone(),
            Some(q8_scales.clone()),
            None,
        );
        builder.finish().unwrap();

        // Warm hit succeeds with 256-byte aligned offsets and exact byte equality.
        let mapped = MappedWeightCache::open(&target).expect("cache should validate");
        assert_eq!(mapped.entry_count(), 2);
        let (e0, p0, s0, b0) = mapped.get(0).unwrap();
        assert_eq!(e0.kind, CachedWeightKind::PackedF16);
        assert_eq!(e0.primary_offset % CACHE_ALIGN, 0);
        assert_eq!(e0.bias_offset % CACHE_ALIGN, 0);
        assert_eq!(p0, f16_bytes.as_slice());
        assert!(s0.is_none());
        assert_eq!(b0, Some(bias_bytes.as_slice()));

        let (e1, p1, s1, b1) = mapped.get(1).unwrap();
        assert_eq!(e1.kind, CachedWeightKind::PackedQ8_0);
        assert_eq!(e1.primary_offset % CACHE_ALIGN, 0);
        assert_eq!(e1.secondary_offset % CACHE_ALIGN, 0);
        assert_eq!(p1, q8_qs.as_slice());
        assert_eq!(s1, Some(q8_scales.as_slice()));
        assert!(b1.is_none());

        // Policy mismatch rejected.
        let mut wrong_policy = target.clone();
        wrong_policy.quant_policy = GpuQuantPolicy::AllQ8_0;
        assert!(MappedWeightCache::open(&wrong_policy).is_none());

        // Backend caps mismatch rejected.
        let mut wrong_caps = target.clone();
        wrong_caps.backend_caps = 0;
        assert!(MappedWeightCache::open(&wrong_caps).is_none());

        // Corruption rejected.
        let mut raw = std::fs::read(&cache).unwrap();
        let last = raw.len() - 1;
        raw[0] ^= 0xff;
        std::fs::write(&cache, &raw).unwrap();
        assert!(MappedWeightCache::open(&target).is_none());
        raw[0] ^= 0xff;
        raw[last] ^= 0x01; // trailing pad byte is fine; corrupt entry table instead:
        raw[HEADER_SIZE + 5] = 9;
        std::fs::write(&cache, &raw).unwrap();
        assert!(MappedWeightCache::open(&target).is_none());

        // Source mutation invalidates fingerprint.
        builder_rewrite(&target);
        assert!(MappedWeightCache::open(&target).is_some());
        model_bytes[0] ^= 0x01;
        std::fs::write(&src, &model_bytes).unwrap();
        assert!(MappedWeightCache::open(&target).is_none());

        let _ = std::fs::remove_dir_all(&dir);
    }

    fn builder_rewrite(target: &WeightCacheTarget) {
        let mut b = WeightCacheBuilder::new(target.clone());
        b.push(CachedWeightKind::F32, 4, 4, vec![0u8; 64], None, None);
        b.finish().unwrap();
    }
}
