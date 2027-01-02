//! Process resident-memory helper used by `starlingd` status diagnostics.

#[cfg(target_os = "linux")]
use std::fs;

/// Current resident set size of a process in bytes (Linux `VmRSS`,
/// Windows working set); `None` when unknown.
pub fn process_rss(pid: u32) -> Option<u64> {
    #[cfg(target_os = "linux")]
    {
        read_proc_status_field(&format!("/proc/{pid}/status"), "VmRSS")
    }
    #[cfg(target_os = "windows")]
    {
        windows_process_rss(pid)
    }
    #[cfg(not(any(target_os = "linux", target_os = "windows")))]
    {
        let _ = pid;
        None
    }
}

#[cfg(target_os = "linux")]
fn read_proc_status_field(path: &str, field: &str) -> Option<u64> {
    let text = fs::read_to_string(path).ok()?;
    let prefix = format!("{field}:");
    for line in text.lines() {
        if let Some(rest) = line.strip_prefix(&prefix) {
            let kb: u64 = rest.trim().trim_end_matches("kB").trim().parse().ok()?;
            return Some(kb.saturating_mul(1024));
        }
    }
    None
}

#[cfg(target_os = "windows")]
fn windows_process_rss(pid: u32) -> Option<u64> {
    use windows_sys::Win32::System::ProcessStatus::{
        GetProcessMemoryInfo, PROCESS_MEMORY_COUNTERS,
    };
    use windows_sys::Win32::System::Threading::{OpenProcess, PROCESS_QUERY_LIMITED_INFORMATION};
    unsafe {
        let handle = OpenProcess(PROCESS_QUERY_LIMITED_INFORMATION, 0, pid);
        if handle.is_null() {
            return None;
        }
        let mut counters: PROCESS_MEMORY_COUNTERS = std::mem::zeroed();
        let ok = GetProcessMemoryInfo(
            handle,
            &mut counters,
            std::mem::size_of::<PROCESS_MEMORY_COUNTERS>() as u32,
        ) != 0;
        windows_sys::Win32::Foundation::CloseHandle(handle);
        ok.then_some(counters.WorkingSetSize as u64)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn proc_status_rss_parses() {
        if cfg!(target_os = "linux") {
            let rss = process_rss(std::process::id()).expect("own VmRSS");
            assert!(rss > 0);
        }
        assert_eq!(process_rss(u32::MAX), None);
    }
}
