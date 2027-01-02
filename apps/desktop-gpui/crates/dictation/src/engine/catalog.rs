//! Verified model download entry pinning a URL, file name, size, and sha256.

/// One downloadable model file pinned to an exact URL, byte size, and sha256.
#[derive(Clone, Debug, PartialEq)]
pub struct CatalogEntry {
    /// Pinned download URL (exact revision).
    pub url: String,
    /// File name inside the models dir.
    pub file_name: String,
    /// Exact expected size in bytes.
    pub size_bytes: u64,
    /// Expected sha256 (hex).
    pub sha256: String,
}

impl CatalogEntry {
    /// Builds an entry, deriving `file_name` from the URL's last path segment.
    pub fn new(url: &str, size_bytes: u64, sha256: &str) -> CatalogEntry {
        CatalogEntry {
            url: url.to_string(),
            file_name: url_file_name(url),
            size_bytes,
            sha256: sha256.to_string(),
        }
    }
}

/// The last path segment of a URL, percent-decoding left alone.
pub fn url_file_name(url: &str) -> String {
    url.rsplit('/')
        .next()
        .filter(|segment| !segment.is_empty())
        .unwrap_or(url)
        .to_string()
}
