use starling_engine::loader::SafetensorsFile;
use starling_engine::tensor::Dtype;
use starling_engine::vad::{SileroVad, SileroWeights, VadConfig};
use starling_engine::{EngineError, VadEvent, VadProvider};

fn f32_to_le_bytes(v: &[f32]) -> Vec<u8> {
    v.iter().flat_map(|x| x.to_le_bytes()).collect()
}

#[test]
fn silero_weights_from_source_roundtrip_and_validation() {
    let w = SileroWeights::synthetic_for_test();
    let stft_b = f32_to_le_bytes(&w.stft_basis);
    let e0_w = f32_to_le_bytes(&w.conv_enc[0].weight);
    let e0_b = f32_to_le_bytes(&w.conv_enc[0].bias);
    let e1_w = f32_to_le_bytes(&w.conv_enc[1].weight);
    let e1_b = f32_to_le_bytes(&w.conv_enc[1].bias);
    let e2_w = f32_to_le_bytes(&w.conv_enc[2].weight);
    let e2_b = f32_to_le_bytes(&w.conv_enc[2].bias);
    let e3_w = f32_to_le_bytes(&w.conv_enc[3].weight);
    let e3_b = f32_to_le_bytes(&w.conv_enc[3].bias);
    let wi = f32_to_le_bytes(&w.lstm_wi);
    let wh = f32_to_le_bytes(&w.lstm_wh);
    let lb = f32_to_le_bytes(&w.lstm_b);
    let ow = f32_to_le_bytes(&w.out_conv.weight);
    let ob = f32_to_le_bytes(&w.out_conv.bias);

    let archive = SafetensorsFile::encode(&[
        ("stft.basis", Dtype::F32, &[258, 1, 256], &stft_b),
        ("encoder.0.weight", Dtype::F32, &[128, 129, 3], &e0_w),
        ("encoder.0.bias", Dtype::F32, &[128], &e0_b),
        ("encoder.1.weight", Dtype::F32, &[64, 128, 3], &e1_w),
        ("encoder.1.bias", Dtype::F32, &[64], &e1_b),
        ("encoder.2.weight", Dtype::F32, &[64, 64, 3], &e2_w),
        ("encoder.2.bias", Dtype::F32, &[64], &e2_b),
        ("encoder.3.weight", Dtype::F32, &[128, 64, 3], &e3_w),
        ("encoder.3.bias", Dtype::F32, &[128], &e3_b),
        ("lstm.weight_ih", Dtype::F32, &[512, 128], &wi),
        ("lstm.weight_hh", Dtype::F32, &[512, 128], &wh),
        ("lstm.bias", Dtype::F32, &[512], &lb),
        ("decoder.out.weight", Dtype::F32, &[1, 128, 1], &ow),
        ("decoder.out.bias", Dtype::F32, &[1], &ob),
    ])
    .unwrap();
    let st = SafetensorsFile::from_bytes(archive).unwrap();
    let loaded = SileroWeights::from_source(&st).unwrap();

    let mut vad_a = SileroVad::new(w, VadConfig::default());
    let mut vad_b = SileroVad::new(loaded.clone(), VadConfig::default());
    let tone: Vec<f32> = (0..512)
        .map(|i| (2.0 * std::f32::consts::PI * 300.0 * i as f32 / 16_000.0).sin() * 0.2)
        .collect();
    let p_a = vad_a.process_window(&tone).unwrap();
    let p_b = vad_b.process_window(&tone).unwrap();
    assert!((p_a - p_b).abs() < 1e-7);

    // Corrupted bias length must fail validation cleanly.
    let mut bad = loaded;
    bad.lstm_b.pop();
    assert!(matches!(
        bad.validate(),
        Err(EngineError::ShapeMismatch { .. })
    ));
}

#[test]
fn silero_vad_window_validation_and_determinism() {
    let w = SileroWeights::synthetic_for_test();
    let mut vad = SileroVad::new(w, VadConfig::default());
    assert_eq!(vad.sample_rate(), 16_000);
    assert_eq!(vad.window_samples(), 512);

    assert!(matches!(
        vad.process_window(&[0.0; 256]),
        Err(EngineError::InvalidInput(_))
    ));

    let silence = [0.0f32; 512];
    let tone: Vec<f32> = (0..512)
        .map(|i| (2.0 * std::f32::consts::PI * 440.0 * i as f32 / 16_000.0).sin() * 0.5)
        .collect();

    let p0 = vad.process_window(&silence).unwrap();
    let p1 = vad.process_window(&tone).unwrap();
    assert!((0.0..=1.0).contains(&p0));
    assert!((0.0..=1.0).contains(&p1));

    // Reset restores exact initial recurrent state.
    vad.reset();
    let p0_again = vad.process_window(&silence).unwrap();
    assert!((p0 - p0_again).abs() < 1e-7);
}

#[test]
fn silero_vad_hysteresis_balanced_events_and_padding() {
    // Configure weights so silence yields low probability and tone yields high probability.
    let mut w = SileroWeights::synthetic_for_test();
    w.out_conv.bias = vec![-2.0];
    w.out_conv.weight = vec![1.0; 128];
    let cfg = VadConfig {
        threshold: 0.5,
        neg_threshold: 0.35,
        min_speech_samples: 1024,  // 2 windows
        min_silence_samples: 1024, // 2 windows
        speech_pad_samples: 128,
    };
    let mut vad = SileroVad::new(w, cfg);

    // 1. Quiet lead-in (3 windows = 1536 samples)
    let quiet = vec![0.0f32; 1536];
    assert!(vad.process_chunk(&quiet).unwrap().is_empty());

    // 2. Sustained speech (6 windows = 3072 samples) delivered in an unaligned chunk
    let loud: Vec<f32> = (0..3072)
        .map(|i| (2.0 * std::f32::consts::PI * 300.0 * i as f32 / 16_000.0).sin())
        .collect();
    let evs = vad.process_chunk(&loud).unwrap();
    let start_ev = evs
        .iter()
        .find_map(|e| match e {
            VadEvent::SpeechStart { sample_offset, .. } => Some(*sample_offset),
            _ => None,
        })
        .expect("expected SpeechStart event");
    // Onset was at 1536, left-padded by 128 -> 1408.
    assert_eq!(start_ev, 1408);

    // 3. Flush closes open segment cleanly
    let end_evs = vad.flush().unwrap();
    assert_eq!(end_evs.len(), 1);
    match end_evs[0] {
        VadEvent::SpeechEnd {
            start_sample,
            end_sample,
        } => {
            assert_eq!(start_sample, 1408);
            assert!(end_sample >= start_sample + 1024);
            assert!(end_sample <= 4608);
        }
        _ => panic!("expected SpeechEnd from flush"),
    }
    // Second flush is a no-op
    assert!(vad.flush().unwrap().is_empty());
}

#[test]
fn silero_vad_drops_short_transient_noise_without_unmatched_start() {
    let mut w = SileroWeights::synthetic_for_test();
    w.out_conv.bias = vec![-2.0];
    w.out_conv.weight = vec![1.0; 128];
    let cfg = VadConfig {
        threshold: 0.5,
        neg_threshold: 0.35,
        min_speech_samples: 4096, // longer than the burst + LSTM tail
        min_silence_samples: 512,
        speech_pad_samples: 0,
    };
    let mut vad = SileroVad::new(w, cfg);

    // Every emitted SpeechStart must be balanced by a SpeechEnd after flush().
    let mut burst = vec![0.0f32; 512];
    for (i, s) in burst.iter_mut().enumerate() {
        *s = (2.0 * std::f32::consts::PI * 300.0 * i as f32 / 16_000.0).sin();
    }
    let silence = vec![0.0f32; 2048];
    let mut all = vad.process_chunk(&burst).unwrap();
    all.extend(vad.process_chunk(&silence).unwrap());
    all.extend(vad.flush().unwrap());
    let starts = all
        .iter()
        .filter(|e| matches!(e, VadEvent::SpeechStart { .. }))
        .count();
    let ends = all
        .iter()
        .filter(|e| matches!(e, VadEvent::SpeechEnd { .. }))
        .count();
    assert_eq!(starts, ends, "unbalanced VAD events: {all:?}");
}
