//! Shared storage error type and small path/time utilities used by
//! [`crate::store_v2`] and [`crate::journal`].

use std::io;
use std::path::Path;

use time::format_description::FormatItem;
use time::macros::format_description;
use time::OffsetDateTime;

const RFC3339_MILLIS: &[FormatItem] =
    format_description!("[year]-[month]-[day]T[hour]:[minute]:[second].[subsecond digits:3]Z");

#[derive(Debug, thiserror::Error)]
pub enum StorageError {
    #[error("dictation session {0} was not found")]
    NotFound(String),
    #[error("{0}")]
    Io(#[from] std::io::Error),
    #[error("stored dictation session is invalid: {0}")]
    Invalid(String),
    /// The platform data directory could not be resolved (on Linux,
    /// `$XDG_DATA_HOME` and `$HOME` are both unset).
    #[error("could not resolve the user data directory; set XDG_DATA_HOME or HOME")]
    DataDirUnavailable,
}

/// RFC3339 UTC with exactly 3 subsecond digits (JS `Date.toISOString()`):
/// `2026-09-15T12:34:56.789Z`.
pub fn now_iso() -> String {
    iso_utc(OffsetDateTime::now_utc())
}

/// `at` in the [`now_iso`] shape. Stored timestamps all share it, so
/// they order correctly as plain strings (the retention cutoffs compare
/// that way, #342).
pub fn iso_utc(at: OffsetDateTime) -> String {
    at.to_offset(time::UtcOffset::UTC)
        .format(RFC3339_MILLIS)
        .expect("a UTC time formats as RFC3339 with milliseconds")
}

/// Whether `id` is safe to join onto a filesystem path as one component:
/// non-empty, no separators or newlines, not `.` or `..`. Shared by capture
/// ids, journal ids, and any other identifier that becomes a path (R21).
pub(crate) fn is_safe_path_component(id: &str) -> bool {
    !id.is_empty()
        && !id.contains('/')
        && !id.contains('\\')
        && !id.contains('\r')
        && !id.contains('\n')
        && id != "."
        && id != ".."
}

/// fsync a directory's own entry (POSIX; best-effort no-op elsewhere) so
/// renames and creations inside it survive a power loss (#205). Shared by
/// the journal's tombstone path and the storage-v2 staging→audio
/// promotion.
pub(crate) fn sync_dir(dir: &Path) -> io::Result<()> {
    #[cfg(unix)]
    {
        std::fs::File::open(dir)?.sync_all()?;
    }
    #[cfg(not(unix))]
    {
        let _ = dir;
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn now_iso_has_millisecond_precision_and_utc_suffix() {
        let stamp = now_iso();

        assert_eq!(
            stamp.len(),
            24,
            "expected YYYY-MM-DDTHH:MM:SS.mmmZ: {stamp}"
        );
        let bytes = stamp.as_bytes();
        assert_eq!(bytes[4], b'-');
        assert_eq!(bytes[7], b'-');
        assert_eq!(bytes[10], b'T');
        assert_eq!(bytes[13], b':');
        assert_eq!(bytes[16], b':');
        assert_eq!(bytes[19], b'.');
        assert_eq!(bytes[23], b'Z');
        assert!(stamp[..23].bytes().all(|byte| byte.is_ascii_digit()
            || byte == b'-'
            || byte == b'T'
            || byte == b':'
            || byte == b'.'));
        assert!(stamp[20..23].bytes().all(|byte| byte.is_ascii_digit()));
    }

    #[test]
    fn path_component_safety_rejects_traversal_and_emptiness() {
        assert!(is_safe_path_component("c_0123abcd"));
        assert!(is_safe_path_component("j_plain"));
        for bad in ["", ".", "..", "a/b", "a\\b", "a\nb", "a\rb"] {
            assert!(!is_safe_path_component(bad), "rejected: {bad:?}");
        }
    }
}
