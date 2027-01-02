//! Fault-injection and peer-race tests for `StoreV2` covering crash-step
//! recovery, compression races, and retention/sweep interleaving around the
//! live `StoreV2` API.

use super::*;
use tempfile::TempDir;

fn store_in(dir: &TempDir) -> StoreV2 {
    StoreV2::open(dir.path().join("v2")).expect("open v2 store")
}

fn journals_dir(dir: &TempDir) -> PathBuf {
    let tree = dir.path().join("v2").join("journals");
    std::fs::create_dir_all(&tree).expect("journals tree");
    tree
}

fn ramp(len: usize, offset: u32) -> Vec<f32> {
    (0..len)
        .map(|i| ((offset as usize + i) % 997) as f32 * 0.0001)
        .collect()
}

fn speechy(len: usize, seed: u32) -> Vec<f32> {
    let mut state = seed | 1;
    (0..len)
        .map(|i| {
            state ^= state << 13;
            state ^= state >> 17;
            state ^= state << 5;
            let t = i as f32 / 16_000.0;
            let envelope = 0.6 + 0.4 * (2.0 * std::f32::consts::PI * 10.0 * t).sin();
            0.35 * envelope * (2.0 * std::f32::consts::PI * 220.0 * t).sin()
                + (state as f32 / u32::MAX as f32 - 0.5) * 0.01
        })
        .collect()
}

fn take_at(store: &mut StoreV2, rate: u32, samples: &[f32]) -> String {
    let mut take = store
        .begin_take_at_rate(rate, TakeMeta::for_device("test-device"))
        .expect("begin take");
    take.append_and_seal(samples).expect("append");
    take.finalize()
        .expect("finalize")
        .commit_marked(store, CommitMark::Complete)
        .expect("commit")
        .record
        .id
}

fn insert_attempt(store: &mut StoreV2, capture_id: &str, status: &str) {
    let attempt = AttemptRecord {
        id: format!("{capture_id}#a:{}", uuid::Uuid::new_v4().simple()),
        capture_id: capture_id.to_string(),
        backend: "engine:test".to_string(),
        model_hash: None,
        language: None,
        options_json: None,
        text: if status == "completed" { "hello there".to_string() } else { String::new() },
        partial_or_final: if status == "completed" { "final" } else { "partial" }.to_string(),
        status: status.to_string(),
        timing_json: None,
        extra_json: None,
        created_utc: None,
    };
    store.insert_attempt(&attempt).expect("insert attempt");
}

fn backdate(store: &StoreV2, id: &str, days_ago: i64) {
    let created = iso_utc(time::OffsetDateTime::now_utc() - time::Duration::days(days_ago));
    store
        .conn
        .execute("UPDATE captures SET created_utc = ?2 WHERE id = ?1", params![id, created])
        .expect("backdate");
}

fn age_file(path: &Path, age: std::time::Duration) {
    let file = OpenOptions::new().write(true).open(path).expect("open");
    file.set_modified(std::time::SystemTime::now() - age)
        .expect("set mtime");
}

fn seal_count(store: &StoreV2) -> i64 {
    store
        .conn
        .query_row("SELECT COUNT(*) FROM recovery_seals", [], |row| row.get(0))
        .expect("count seals")
}

fn has_intent(store: &StoreV2, id: &str) -> bool {
    store
        .conn
        .query_row(
            "SELECT 1 FROM transcription_intents WHERE capture_id = ?1",
            params![id],
            |_| Ok(true),
        )
        .optional()
        .expect("intent query")
        .unwrap_or(false)
}

#[test]
fn staging_salvage_crash_steps_preserve_cut_vs_complete_status() {
    for step in [RecoveryStep::SealNoted, RecoveryStep::Sealed, RecoveryStep::Moved] {
        // Complete take with pending intent.
        let dir = TempDir::new().expect("tempdir");
        let samples = ramp(800, 0);
        let id = {
            let mut store = store_in(&dir);
            let mut take = store
                .begin_take_at_rate(16_000, TakeMeta::for_device("mic"))
                .expect("begin");
            take.append_and_seal(&samples).expect("append");
            let finalized = take.finalize().expect("finalize");
            store.note_pending_intent(&finalized.id).expect("intent");
            store.crash_after = Some(step);
            assert!(store.reconcile().is_err(), "{step:?}");
            finalized.id
        };
        let mut store = store_in(&dir);
        store.reconcile().expect("reconcile");
        let record = store.get_capture(&id).expect("get").expect("row");
        assert_eq!(record.frame_count, 800, "{step:?}");
        assert_eq!(store.load_audio(&id).expect("audio").samples, samples);
        assert!(record.recovery_note().unwrap().contains("finished cleanly"));
        assert!(has_intent(&store, &id), "{step:?}: intent survives");

        // Cut take with unconfirmed tail.
        let dir = TempDir::new().expect("tempdir");
        let confirmed = ramp(800, 1);
        let cut_id = {
            let mut store = store_in(&dir);
            let mut take = store
                .begin_take_at_rate(16_000, TakeMeta::for_device("mic"))
                .expect("begin");
            take.append_frames(&confirmed).expect("append");
            take.write_boundary().expect("boundary");
            take.append_frames(&ramp(120, 800)).expect("unconfirmed tail");
            let id = take.id().to_string();
            drop(take);
            store.crash_after = Some(step);
            assert!(store.reconcile().is_err(), "{step:?}");
            id
        };
        let mut store = store_in(&dir);
        let report = store.reconcile().expect("reconcile");
        assert!(report.promoted_finalized.is_empty(), "{step:?}");
        let record = store.get_capture(&cut_id).expect("get").expect("row");
        assert_eq!(record.status, CaptureStatus::Interrupted, "{step:?}");
        assert_eq!(record.frame_count, 800, "{step:?}");
        assert_eq!(store.load_audio(&cut_id).expect("audio").samples, confirmed);
        assert!(record.recovery_note().unwrap().contains("gap flagged"));
        assert!(!has_intent(&store, &cut_id), "{step:?}");
        assert_eq!(seal_count(&store), 0, "{step:?}");
    }
}

#[test]
fn journal_recovery_crash_steps_preserve_cut_and_complete_takes() {
    for torn_tail in [false, true] {
        for step in [RecoveryStep::SealNoted, RecoveryStep::Sealed, RecoveryStep::Moved] {
            let dir = TempDir::new().expect("tempdir");
            let tree = journals_dir(&dir);
            let confirmed = ramp(4_800, 1);
            {
                let mut writer =
                    JournalWriter::create_named(&tree, "j_cut".to_string(), 16_000).expect("writer");
                writer.append_frames(&confirmed).expect("append");
                writer.write_boundary().expect("boundary");
                if torn_tail {
                    writer.append_frames(&ramp(800, 9)).expect("tail");
                }
            }
            {
                let mut store = store_in(&dir);
                store.crash_after = Some(step);
                let report = store
                    .recover_capture_journals_where(&tree, |_| true, true)
                    .expect("scan");
                assert_eq!(report.failed.len(), 1);
                assert_eq!(seal_count(&store), 1);
            }
            let mut store = store_in(&dir);
            store.reconcile().expect("reconcile");
            store
                .recover_capture_journals_where(&tree, |_| true, true)
                .expect("rescan");
            let record = store.get_capture("j_cut").unwrap().expect("row");
            assert_eq!(record.status, CaptureStatus::Interrupted);
            assert_eq!(record.frame_count, 4_800);
            assert_eq!(store.load_audio("j_cut").expect("audio").samples, confirmed);
            assert!(!has_intent(&store, "j_cut"));
            assert_eq!(seal_count(&store), 0);
        }
    }

    // Complete journal whose adoption dies after its move keeps its intent.
    let dir = TempDir::new().expect("tempdir");
    let tree = journals_dir(&dir);
    let path = {
        let mut writer =
            JournalWriter::create_named(&tree, "j_stopped".to_string(), 16_000).expect("writer");
        writer.append_frames(&ramp(4_800, 3)).expect("append");
        writer.finalize().expect("finalize");
        writer.path().to_path_buf()
    };
    age_file(&path, FINALIZED_ADOPTION_GRACE + std::time::Duration::from_secs(5));
    {
        let mut store = store_in(&dir);
        store.crash_after = Some(RecoveryStep::Moved);
        assert_eq!(
            store
                .recover_capture_journals_where(&tree, |_| true, true)
                .expect("scan")
                .failed
                .len(),
            1
        );
    }
    let mut store = store_in(&dir);
    store.reconcile().expect("reconcile");
    assert_eq!(store.get_capture("j_stopped").unwrap().expect("row").frame_count, 4_800);
    assert!(has_intent(&store, "j_stopped"));
}

#[test]
fn compression_and_retention_races_under_write_lock_are_safe() {
    let dir = TempDir::new().expect("tempdir");
    let mut store = store_in(&dir);

    // Deleting a take while compression prepares off the lock skips publishing.
    let racing = take_at(&mut store, 16_000, &speechy(16_000, 9));
    let job = store.compression_candidates(1).unwrap().remove(0);
    let prepared = prepare_compression(&job).expect("prepare");
    store.delete_capture(&racing).expect("delete");
    assert!(matches!(
        store.commit_compression(prepared).expect("commit"),
        CompressionOutcome::Skipped(_)
    ));
    assert!(!store.flac_path(&racing).exists());
    assert!(store.quarantine_path(&racing).exists());

    // Starting a recognition attempt while compression runs skips publishing.
    let busy = take_at(&mut store, 16_000, &speechy(16_000, 11));
    let job = store.compression_candidates(1).unwrap().remove(0);
    let prepared = prepare_compression(&job).expect("prepare");
    insert_attempt(&mut store, &busy, "started");
    assert!(matches!(
        store.commit_compression(prepared).expect("commit"),
        CompressionOutcome::Skipped(_)
    ));
    assert!(store.audio_path(&busy).exists());
    assert!(!store.flac_path(&busy).exists());

    // Peer starts an attempt right before retention takes its write lock: audio is held.
    let raced = take_at(&mut store, 16_000, &speechy(16_000, 13));
    insert_attempt(&mut store, &raced, "completed");
    backdate(&store, &raced, 90);
    let db_path = store.root().join(DB_FILE);
    let raced_clone = raced.clone();
    store.before_retention_lock = Some(TestHook(Box::new(move || {
        let peer = Connection::open(db_path).expect("peer");
        peer.execute(
            "INSERT INTO recognition_attempts
             (id, capture_id, backend, text, partial_or_final, status)
             VALUES (?1, ?2, 'engine:peer', '', 'partial', 'started')",
            params![format!("{raced_clone}#a:peer"), raced_clone],
        )
        .expect("peer start");
    })));
    let mut policy = RetentionPolicy::default();
    policy.limits.insert(
        STANDARD_CLASS.to_string(),
        ClassLimits {
            max_age_days: Some(30),
            max_total_bytes: None,
        },
    );
    let report = store
        .apply_retention_policy_now(|| &policy, || false)
        .expect("retention");
    assert!(report.retired.is_empty(), "{report:?}");
    assert_eq!(store.audio_at_rest(&raced).unwrap(), AudioAtRest::Journal);

    // Sweep honours stop callback before unlinking quarantined files.
    let stopped = store.sweep_retention_until(|| true).expect("sweep stop");
    assert!(stopped.stopped && stopped.swept.is_empty());
    let swept = store.sweep_retention_until(|| false).expect("sweep");
    assert_eq!(swept.swept.len(), 1);
}
