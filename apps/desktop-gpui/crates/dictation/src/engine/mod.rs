//! Verified model downloads and process memory helper.

pub mod catalog;
pub mod download;
pub mod memory;

pub use catalog::CatalogEntry;
pub use download::{delete_model_files, download_model, scan_install, DownloadError};
pub use memory::process_rss;

#[derive(Clone, Debug, PartialEq, serde::Serialize, serde::Deserialize)]
pub enum InstallState {
    NotInstalled,
    Downloading { done: u64, total: u64 },
    Verifying,
    NeedsVerification,
    Installed,
    Failed(String),
}

pub fn to_hex(bytes: &[u8]) -> String {
    let mut out = String::with_capacity(bytes.len() * 2);
    for b in bytes {
        use std::fmt::Write as _;
        let _ = write!(&mut out, "{b:02x}");
    }
    out
}
