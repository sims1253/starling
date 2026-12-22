//! Verified, resumable model downloads into the managed models directory.
//!
//! Each file streams through `starling_dictation`'s downloader, which keeps a
//! `.part` until the pinned size and SHA-256 match and only then renames it
//! into place. A stopped download therefore resumes, and a multi-file
//! checkpoint becomes usable exactly when its last file lands.

use std::path::Path;
use std::sync::atomic::AtomicBool;

use starling_dictation::disk::{FreeSpaceProbe, SystemProbe};
use starling_dictation::engine::CatalogEntry;
use starling_dictation::engine::download::{
    DownloadError, delete_model_files, download_model, model_files,
};

/// Space left free after a download, for recordings and the history store.
const HEADROOM_BYTES: u64 = 512 * 1024 * 1024;

/// One file pinned to an exact revision, size, and digest.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct RemoteFile {
    pub url: &'static str,
    /// Destination relative to the models directory.
    pub path: &'static str,
    pub size_bytes: u64,
    pub sha256: &'static str,
}

pub fn total_bytes(files: &[RemoteFile]) -> u64 {
    files.iter().map(|f| f.size_bytes).sum()
}

/// Downloads whatever part of `files` is missing, in order. `progress(done)`
/// counts bytes across all files. Blocking; `cancel` stops it within a chunk.
pub fn download(
    files: &[RemoteFile],
    models_dir: &Path,
    progress: &dyn Fn(u64),
    cancel: &AtomicBool,
) -> Result<(), DownloadError> {
    let present = check_space(files, models_dir)?;
    // Checking a partial file takes a while; do not show a resume as a restart.
    let progress = |done: u64| progress(done.max(present));
    progress(0);
    let mut finished = 0;
    for file in files {
        let (dir, entry) = target(file, models_dir);
        download_model(&dir, &entry, &|done, _| progress(finished + done), cancel)?;
        finished += file.size_bytes;
    }
    Ok(())
}

/// Removes downloaded, partial, and marker files.
pub fn discard(files: &[RemoteFile], models_dir: &Path) {
    for file in files {
        let (dir, entry) = target(file, models_dir);
        if let Err(err) = delete_model_files(&dir, &entry) {
            log::warn!("{err}");
        }
    }
}

fn target(file: &RemoteFile, models_dir: &Path) -> (std::path::PathBuf, CatalogEntry) {
    let path = models_dir.join(file.path);
    let name = path.file_name().expect("catalog paths name a file");
    let entry = CatalogEntry {
        file_name: name.to_string_lossy().into_owned(),
        ..CatalogEntry::new(
            file.path,
            "",
            "",
            file.url,
            file.size_bytes,
            file.sha256,
            false,
            "",
        )
    };
    (path.parent().unwrap_or(models_dir).to_path_buf(), entry)
}

/// Returns how many bytes are already on disk.
fn check_space(files: &[RemoteFile], models_dir: &Path) -> Result<u64, DownloadError> {
    let present: u64 = files
        .iter()
        .map(|file| {
            let (dir, entry) = target(file, models_dir);
            let paths = model_files(&dir, &entry);
            let size = |path| std::fs::metadata(path).map_or(0, |m| m.len());
            size(&paths.final_path)
                .max(size(&paths.part_path))
                .min(file.size_bytes)
        })
        .sum();
    let missing = total_bytes(files) - present;
    // An unreadable probe must not block a download that may well fit.
    match SystemProbe.available_bytes(models_dir) {
        Ok(free) if missing > 0 && free < missing + HEADROOM_BYTES => {
            let gb = |bytes: u64| bytes as f64 / 1e9;
            Err(DownloadError::Io(format!(
                "not enough disk space: {:.1} GB needed, {:.1} GB free",
                gb(missing + HEADROOM_BYTES),
                gb(free)
            )))
        }
        _ => Ok(present),
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::io::{BufRead, BufReader, Write};
    use std::sync::Mutex;
    use std::sync::atomic::Ordering;

    /// Serves `/a` and `/b`, honouring `Range`, and logs each request.
    fn serve(bodies: [&'static [u8]; 2], requests: &'static Mutex<Vec<String>>) -> String {
        let listener = std::net::TcpListener::bind("127.0.0.1:0").unwrap();
        let base = format!("http://{}", listener.local_addr().unwrap());
        std::thread::spawn(move || {
            for mut stream in listener.incoming().flatten() {
                let (mut path, mut start) = (String::new(), 0);
                for line in BufReader::new(stream.try_clone().unwrap()).lines() {
                    let line = line.unwrap().to_ascii_lowercase();
                    if line.is_empty() {
                        break;
                    }
                    if let Some(rest) = line.strip_prefix("get ") {
                        path = rest.split(' ').next().unwrap().to_string();
                    } else if let Some(range) = line.strip_prefix("range: bytes=") {
                        start = range.trim_end_matches('-').parse().unwrap();
                    }
                }
                requests.lock().unwrap().push(format!("{path}@{start}"));
                let body = bodies[usize::from(path == "/b")];
                let status = if start > 0 {
                    let last = body.len() - 1;
                    format!(
                        "206 Partial Content\r\ncontent-range: bytes {start}-{last}/{}",
                        body.len()
                    )
                } else {
                    "200 OK".to_string()
                };
                let body = &body[start..];
                let _ = write!(
                    stream,
                    "HTTP/1.1 {status}\r\ncontent-length: {}\r\nconnection: close\r\n\r\n",
                    body.len()
                );
                let _ = stream.write_all(body);
            }
        });
        base
    }

    #[test]
    fn a_stopped_checkpoint_resumes_and_reports_combined_progress() {
        static REQUESTS: Mutex<Vec<String>> = Mutex::new(Vec::new());
        let base = serve([b"hello", b"world!"], &REQUESTS);
        let leak = |s: String| -> &'static str { Box::leak(s.into_boxed_str()) };
        let files = [
            RemoteFile {
                url: leak(format!("{base}/a")),
                path: "m/sub/a.json",
                size_bytes: 5,
                sha256: "2cf24dba5fb0a30e26e83b2ac5b9e29e1b161e5c1fa7425e73043362938b9824",
            },
            RemoteFile {
                url: leak(format!("{base}/b")),
                path: "m/b.bin",
                size_bytes: 6,
                sha256: "711e9609339e92b03ddc0a211827dba421f38f9ed8b9d806e1ffdd8c15ffa03d",
            },
        ];
        let dir = tempfile::tempdir().unwrap();
        // Stop as soon as the second file is reached.
        let cancel = AtomicBool::new(false);
        let stop = |done| cancel.store(done >= 5, Ordering::Relaxed);
        assert_eq!(
            download(&files, dir.path(), &stop, &cancel),
            Err(DownloadError::Cancelled)
        );
        assert!(!dir.path().join("m/b.bin").exists());

        std::fs::create_dir_all(dir.path().join("m")).unwrap();
        std::fs::write(dir.path().join("m/b.bin.part"), b"wor").unwrap();
        REQUESTS.lock().unwrap().clear();
        let seen = Mutex::new(Vec::new());
        let record = |done| seen.lock().unwrap().push(done);
        cancel.store(false, Ordering::Relaxed);
        // The first file may have been cut short too; either way both end up whole.
        download(&files, dir.path(), &record, &cancel).unwrap();
        assert_eq!(
            std::fs::read(dir.path().join("m/sub/a.json")).unwrap(),
            b"hello"
        );
        assert_eq!(
            std::fs::read(dir.path().join("m/b.bin")).unwrap(),
            b"world!"
        );
        assert!(REQUESTS.lock().unwrap().contains(&"/b@3".to_string()));
        let seen = seen.into_inner().unwrap();
        assert!(
            seen[0] >= 3 && seen.is_sorted() && seen.last() == Some(&11),
            "{seen:?}"
        );

        discard(&files, dir.path());
        assert_eq!(
            std::fs::read_dir(dir.path().join("m/sub")).unwrap().count(),
            0
        );
        assert!(!dir.path().join("m/b.bin").exists());
    }
}
