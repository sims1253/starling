//! Opt-in pure-Rust local repository vocabulary miner.
//!
//! Scans a source directory read-only (skipping dotdirs, `target/`,
//! `node_modules/`, lockfiles, minified bundles, and binary files) to surface
//! recurring technical identifiers (`camelCase`, `PascalCase`, `snake_case`,
//! and crate/package names) as **explicit opt-in** dictionary hint suggestions.
//!
//! Never modifies user dictionaries, config files, or raw transcripts.

use std::collections::{BTreeMap, BTreeSet};
use std::fs::{self, File};
use std::io::Read;
use std::path::{Path, PathBuf};

use serde::{Deserialize, Serialize};

/// Defaults bounding local repository traversal.
pub const DEFAULT_MAX_DEPTH: usize = 12;
pub const DEFAULT_MAX_FILES: usize = 5_000;
pub const DEFAULT_MAX_FILE_BYTES: u64 = 256 * 1024;
pub const DEFAULT_MAX_SUGGESTIONS: usize = 50;

const SKIP_DIRS: &[&str] = &[
    "target",
    "node_modules",
    "dist",
    "build",
    "vendor",
    "__pycache__",
    "out",
];

const SKIP_FILES: &[&str] = &[
    "cargo.lock",
    "package-lock.json",
    "pnpm-lock.yaml",
    "yarn.lock",
    "bun.lock",
    "bun.lockb",
    "uv.lock",
    "poetry.lock",
    "go.sum",
    "flake.lock",
    "gemfile.lock",
    "composer.lock",
];

const SOURCE_EXTENSIONS: &[&str] = &[
    "rs", "ts", "tsx", "js", "jsx", "mjs", "cjs", "py", "go", "java", "kt", "kts", "swift", "c",
    "cc", "cpp", "h", "hpp", "toml", "md", "mdx", "json", "yaml", "yml", "sh",
];

const STOPWORDS: &[&str] = &[
    "self",
    "true",
    "false",
    "none",
    "some",
    "null",
    "undefined",
    "unwrap",
    "unwrap_or",
    "unwrap_or_else",
    "unwrap_or_default",
    "with_capacity",
    "to_string",
    "to_owned",
    "to_vec",
    "to_ascii_lowercase",
    "as_str",
    "as_ref",
    "as_mut",
    "as_bytes",
    "into_iter",
    "from_str",
    "from_utf8",
    "default_value",
    "is_empty",
    "is_none",
    "is_some",
    "is_ok",
    "is_err",
    "push_str",
    "starts_with",
    "ends_with",
    "contains_key",
    "insert_str",
    "read_to_string",
    "create_dir_all",
    "from_millis",
    "from_secs",
    "println",
    "eprintln",
    "format",
    "assert_eq",
    "assert_ne",
    "debug_assert",
    "debug_assert_eq",
    "serde_json",
    "derive_debug",
    "hash_map",
    "btree_map",
    "hash_set",
    "btree_set",
    "use_state",
    "use_effect",
    "use_memo",
    "use_ref",
    "use_callback",
    "console_log",
    "target_os",
    "target_arch",
    "target_feature",
    "cargo_pkg_version",
    "cargo_manifest_dir",
    "allow_dead_code",
    "clippy_all",
    "std_env",
];

/// Configuration for [`mine_repo_vocab`].
#[derive(Clone, Debug)]
pub struct VocabMineOptions {
    pub max_depth: usize,
    pub max_files: usize,
    pub max_file_bytes: u64,
    pub max_suggestions: usize,
}

impl Default for VocabMineOptions {
    fn default() -> Self {
        Self {
            max_depth: DEFAULT_MAX_DEPTH,
            max_files: DEFAULT_MAX_FILES,
            max_file_bytes: DEFAULT_MAX_FILE_BYTES,
            max_suggestions: DEFAULT_MAX_SUGGESTIONS,
        }
    }
}

/// Kind of technical identifier extracted from the repository.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum VocabKind {
    CamelCase,
    SnakeCase,
    CrateName,
}

/// Proposed opt-in dictionary hint derived from a mined identifier.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct DictionaryHint {
    pub word: String,
    pub replacement: String,
}

/// One ranked vocabulary suggestion.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct VocabSuggestion {
    pub term: String,
    pub kind: VocabKind,
    pub file_count: usize,
    pub occurrences: usize,
    pub hint: DictionaryHint,
}

/// Read-only output of [`mine_repo_vocab`].
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct VocabMineReport {
    pub root: PathBuf,
    pub files_scanned: usize,
    pub files_skipped: usize,
    pub suggestions: Vec<VocabSuggestion>,
    /// Explicitly reminds callers that nothing was modified.
    pub opt_in_only: bool,
}

struct TermStats {
    kind: VocabKind,
    file_count: usize,
    occurrences: usize,
}

/// Scans `root` read-only and returns ranked technical identifier suggestions.
pub fn mine_repo_vocab(root: &Path, options: &VocabMineOptions) -> Result<VocabMineReport, String> {
    if !root.exists() {
        return Err(format!("repository path does not exist: {}", root.display()));
    }
    if !root.is_dir() {
        return Err(format!("repository path is not a directory: {}", root.display()));
    }

    let stopwords: BTreeSet<&'static str> = STOPWORDS.iter().copied().collect();
    let mut stats: BTreeMap<String, TermStats> = BTreeMap::new();
    let mut files_scanned = 0usize;
    let mut files_skipped = 0usize;

    walk_dir(
        root,
        0,
        options,
        &stopwords,
        &mut stats,
        &mut files_scanned,
        &mut files_skipped,
    );

    let mut suggestions: Vec<VocabSuggestion> = stats
        .into_iter()
        .map(|(term, st)| VocabSuggestion {
            hint: DictionaryHint {
                word: spoken_form(&term),
                replacement: term.clone(),
            },
            term,
            kind: st.kind,
            file_count: st.file_count,
            occurrences: st.occurrences,
        })
        .collect();

    suggestions.sort_by(|a, b| {
        b.file_count
            .cmp(&a.file_count)
            .then_with(|| b.occurrences.cmp(&a.occurrences))
            .then_with(|| a.term.cmp(&b.term))
    });
    suggestions.truncate(options.max_suggestions);

    Ok(VocabMineReport {
        root: root.to_path_buf(),
        files_scanned,
        files_skipped,
        suggestions,
        opt_in_only: true,
    })
}

fn walk_dir(
    dir: &Path,
    depth: usize,
    options: &VocabMineOptions,
    stopwords: &BTreeSet<&'static str>,
    stats: &mut BTreeMap<String, TermStats>,
    files_scanned: &mut usize,
    files_skipped: &mut usize,
) {
    if depth > options.max_depth || *files_scanned >= options.max_files {
        return;
    }
    let Ok(read_dir) = fs::read_dir(dir) else {
        return;
    };
    let mut entries: Vec<_> = read_dir.flatten().collect();
    entries.sort_by_key(|e| e.file_name());

    for entry in entries {
        if *files_scanned >= options.max_files {
            break;
        }
        let name_os = entry.file_name();
        let Some(name) = name_os.to_str() else {
            continue;
        };
        // Skip hidden dotdirs and dotfiles (`.git`, `.cache`, `.env`, etc.).
        if name.starts_with('.') {
            continue;
        }
        let Ok(file_type) = entry.file_type() else {
            continue;
        };
        // Never follow symlinks to avoid cycles and escaping `root`.
        if file_type.is_symlink() {
            *files_skipped += 1;
            continue;
        }
        let path = entry.path();
        if file_type.is_dir() {
            let lower = name.to_ascii_lowercase();
            if SKIP_DIRS.contains(&lower.as_str()) {
                continue;
            }
            walk_dir(
                &path,
                depth + 1,
                options,
                stopwords,
                stats,
                files_scanned,
                files_skipped,
            );
            continue;
        }
        if !file_type.is_file() {
            continue;
        }
        if should_skip_file(name) {
            *files_skipped += 1;
            continue;
        }
        let Ok(meta) = entry.metadata() else {
            *files_skipped += 1;
            continue;
        };
        if meta.len() == 0 || meta.len() > options.max_file_bytes {
            *files_skipped += 1;
            continue;
        }
        let Some(text) = read_utf8_if_text(&path, options.max_file_bytes) else {
            *files_skipped += 1;
            continue;
        };
        *files_scanned += 1;

        let mut per_file: BTreeMap<String, (VocabKind, usize)> = BTreeMap::new();
        if name.eq_ignore_ascii_case("Cargo.toml") {
            extract_cargo_crate_names(&text, &mut per_file);
        }
        extract_identifiers(&text, stopwords, &mut per_file);

        for (term, (kind, count)) in per_file {
            let entry = stats.entry(term).or_insert(TermStats {
                kind,
                file_count: 0,
                occurrences: 0,
            });
            // Prefer CrateName classification when seen in Cargo.toml.
            if kind == VocabKind::CrateName {
                entry.kind = VocabKind::CrateName;
            }
            entry.file_count += 1;
            entry.occurrences += count;
        }
    }
}

fn should_skip_file(name: &str) -> bool {
    let lower = name.to_ascii_lowercase();
    if SKIP_FILES.contains(&lower.as_str()) {
        return true;
    }
    if lower.ends_with(".min.js")
        || lower.ends_with(".min.css")
        || lower.ends_with(".bundle.js")
        || lower.ends_with(".bundle.css")
        || lower.ends_with(".map")
    {
        return true;
    }
    let Some(ext) = Path::new(&lower).extension().and_then(|s| s.to_str()) else {
        return true;
    };
    !SOURCE_EXTENSIONS.contains(&ext)
}

fn read_utf8_if_text(path: &Path, max_bytes: u64) -> Option<String> {
    let mut file = File::open(path).ok()?;
    let mut buf = Vec::new();
    file.by_ref()
        .take(max_bytes.saturating_add(1))
        .read_to_end(&mut buf)
        .ok()?;
    if buf.len() as u64 > max_bytes {
        return None;
    }
    let probe = &buf[..buf.len().min(512)];
    if probe.contains(&0) {
        return None;
    }
    String::from_utf8(buf).ok()
}

fn extract_cargo_crate_names(text: &str, out: &mut BTreeMap<String, (VocabKind, usize)>) {
    let mut section = "";
    for raw_line in text.lines() {
        let line = raw_line.split('#').next().unwrap_or("").trim();
        if line.is_empty() {
            continue;
        }
        if let Some(hdr) = line.strip_prefix('[').and_then(|s| s.strip_suffix(']')) {
            section = hdr.trim();
            continue;
        }
        if section == "package" {
            if let Some(rest) = line.strip_prefix("name") {
                if let Some(val) = rest.trim_start().strip_prefix('=') {
                    let name = val.trim().trim_matches('"').trim_matches('\'');
                    if is_valid_crate_name(name) {
                        let e = out.entry(name.to_string()).or_insert((VocabKind::CrateName, 0));
                        e.0 = VocabKind::CrateName;
                        e.1 += 1;
                    }
                }
            }
        } else if section == "dependencies"
            || section == "dev-dependencies"
            || section == "build-dependencies"
            || section.ends_with(".dependencies")
            || section.ends_with(".dev-dependencies")
            || section == "workspace.dependencies"
        {
            if let Some((key, _)) = line.split_once('=') {
                let name = key.trim().trim_matches('"').trim_matches('\'');
                if is_valid_crate_name(name) && (name.contains('-') || name.contains('_')) {
                    let e = out.entry(name.to_string()).or_insert((VocabKind::CrateName, 0));
                    e.0 = VocabKind::CrateName;
                    e.1 += 1;
                }
            }
        }
    }
}

fn is_valid_crate_name(name: &str) -> bool {
    name.len() >= 4
        && name.len() <= 48
        && name
            .bytes()
            .all(|b| b.is_ascii_alphanumeric() || b == b'-' || b == b'_')
        && name.bytes().any(|b| b.is_ascii_alphabetic())
}

fn extract_identifiers(
    text: &str,
    stopwords: &BTreeSet<&'static str>,
    out: &mut BTreeMap<String, (VocabKind, usize)>,
) {
    let bytes = text.as_bytes();
    let mut i = 0;
    while i < bytes.len() {
        let b = bytes[i];
        if b.is_ascii_alphabetic() || b == b'_' {
            let start = i;
            i += 1;
            while i < bytes.len() && (bytes[i].is_ascii_alphanumeric() || bytes[i] == b'_') {
                i += 1;
            }
            let tok = &text[start..i];
            if let Some(kind) = classify_identifier(tok, stopwords) {
                let e = out.entry(tok.to_string()).or_insert((kind, 0));
                e.1 += 1;
            }
        } else {
            i += 1;
        }
    }
}

fn classify_identifier(tok: &str, stopwords: &BTreeSet<&'static str>) -> Option<VocabKind> {
    let trimmed = tok.trim_matches('_');
    if trimmed.len() < 4 || trimmed.len() > 48 || tok != trimmed {
        return None;
    }
    if !tok.bytes().any(|b| b.is_ascii_alphabetic()) {
        return None;
    }
    // Skip pure hex literals/hashes (e.g. "deadbeef", "a1b2c3d4").
    if tok.len() >= 8 && tok.bytes().all(|b| b.is_ascii_hexdigit()) {
        return None;
    }
    let lower = tok.to_ascii_lowercase();
    if stopwords.contains(lower.as_str()) {
        return None;
    }

    if tok.contains('_') {
        // Require at least two non-empty segments and avoid screaming constants with 1-char parts only.
        let parts: Vec<&str> = tok.split('_').collect();
        if parts.len() >= 2 && parts.iter().all(|p| !p.is_empty()) && parts.iter().any(|p| p.len() >= 2) {
            return Some(VocabKind::SnakeCase);
        }
        return None;
    }

    // camelCase / PascalCase (including acronym-prefixed names like HTTPServer / GPUCache).
    let bytes = tok.as_bytes();
    let has_transition = bytes.windows(2).any(|w| {
        (w[0].is_ascii_lowercase() || w[0].is_ascii_digit()) && w[1].is_ascii_uppercase()
    }) || bytes
        .windows(3)
        .any(|w| w[0].is_ascii_uppercase() && w[1].is_ascii_uppercase() && w[2].is_ascii_lowercase());
    if has_transition {
        return Some(VocabKind::CamelCase);
    }

    None
}

/// Generates a natural spoken-phrase hint for a technical identifier.
pub fn spoken_form(term: &str) -> String {
    if term.contains('_') || term.contains('-') {
        return term
            .split(|c| c == '_' || c == '-')
            .filter(|s| !s.is_empty())
            .map(|s| s.to_ascii_lowercase())
            .collect::<Vec<_>>()
            .join(" ");
    }
    let mut out = String::with_capacity(term.len() + 6);
    let chars: Vec<char> = term.chars().collect();
    for (i, &c) in chars.iter().enumerate() {
        if i > 0 && c.is_ascii_uppercase() {
            let prev = chars[i - 1];
            let next_lower = chars.get(i + 1).is_some_and(|n| n.is_ascii_lowercase());
            if prev.is_ascii_lowercase() || prev.is_ascii_digit() || (prev.is_ascii_uppercase() && next_lower) {
                out.push(' ');
            }
        }
        out.push(c.to_ascii_lowercase());
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn mines_identifiers_and_skips_noise_dirs_and_bundles() {
        let tmp = tempfile::tempdir().unwrap();
        let root = tmp.path();

        // Skipped directories and files.
        fs::create_dir_all(root.join(".git")).unwrap();
        fs::write(root.join(".git/config"), "GitInternalToken").unwrap();
        fs::create_dir_all(root.join("target/debug")).unwrap();
        fs::write(root.join("target/debug/out.rs"), "fn TargetBuildNoise() {}").unwrap();
        fs::create_dir_all(root.join("node_modules/pkg")).unwrap();
        fs::write(root.join("node_modules/pkg/index.js"), "const NodeModuleNoise = 1;").unwrap();
        fs::write(root.join("Cargo.lock"), "LockfileNoiseToken").unwrap();
        fs::write(root.join("app.min.js"), "var MinifiedBundleNoise=1;").unwrap();
        fs::write(root.join("bin.rs"), b"\0\x01\x02BinaryNoiseToken").unwrap();

        // Real project files.
        fs::write(
            root.join("Cargo.toml"),
            "[package]\nname = \"starling-engine\"\n[dependencies]\ncubecl-wgpu = \"0.11\"\n",
        )
        .unwrap();
        fs::create_dir_all(root.join("src")).unwrap();
        fs::write(
            root.join("src/lib.rs"),
            "pub struct GpuCohere2Session; fn pack_q8_weights() { let _ = GpuCohere2Session; }\n",
        )
        .unwrap();
        fs::write(
            root.join("src/main.rs"),
            "use GpuCohere2Session; fn main() { pack_q8_weights(); }\n",
        )
        .unwrap();

        let report = mine_repo_vocab(root, &VocabMineOptions::default()).unwrap();
        assert!(report.opt_in_only);
        assert_eq!(report.files_scanned, 3);

        let terms: Vec<&str> = report.suggestions.iter().map(|s| s.term.as_str()).collect();
        assert!(terms.contains(&"GpuCohere2Session"), "{terms:?}");
        assert!(terms.contains(&"pack_q8_weights"), "{terms:?}");
        assert!(terms.contains(&"starling-engine"), "{terms:?}");
        assert!(terms.contains(&"cubecl-wgpu"), "{terms:?}");

        for forbidden in [
            "GitInternalToken",
            "TargetBuildNoise",
            "NodeModuleNoise",
            "LockfileNoiseToken",
            "MinifiedBundleNoise",
            "BinaryNoiseToken",
        ] {
            assert!(!terms.contains(&forbidden), "should have skipped {forbidden}");
        }

        // Verify spoken hints.
        assert_eq!(spoken_form("GpuCohere2Session"), "gpu cohere2 session");
        assert_eq!(spoken_form("pack_q8_weights"), "pack q8 weights");
        assert_eq!(spoken_form("starling-engine"), "starling engine");
    }
}
