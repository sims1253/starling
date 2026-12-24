//! Model catalog, verified downloads, and process memory helpers.

pub mod catalog;
pub mod download;
pub mod memory;

pub use catalog::{default_catalog, CatalogEntry};
pub use download::{
    delete_model_files, download_model, scan_install, verify_placed_file, DownloadError,
};
pub use memory::{
    available_memory, estimate_resident, fmt_size, process_peak_rss, process_rss, swap_plan,
    SwapPlan, SWAP_MARGIN_BYTES,
};

#[derive(Clone, Debug, PartialEq, serde::Serialize, serde::Deserialize)]
pub enum InstallState {
    NotInstalled,
    Downloading { done: u64, total: u64 },
    Verifying,
    NeedsVerification,
    Installed,
    Failed(String),
}

pub fn sha256_file(path: &std::path::Path) -> std::io::Result<String> {
    use sha2::{Digest, Sha256};
    use std::fs::File;
    use std::io::{BufReader, Read};

    let mut reader = BufReader::new(File::open(path)?);
    let mut hasher = Sha256::new();
    let mut buf = [0u8; 64 * 1024];
    loop {
        let n = reader.read(&mut buf)?;
        if n == 0 {
            break;
        }
        hasher.update(&buf[..n]);
    }
    Ok(to_hex(&hasher.finalize()))
}

pub fn to_hex(bytes: &[u8]) -> String {
    let mut out = String::with_capacity(bytes.len() * 2);
    for b in bytes {
        use std::fmt::Write as _;
        let _ = write!(&mut out, "{b:02x}");
    }
    out
}
