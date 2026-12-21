use half::{bf16, f16};
use starling_engine::backend::{ComputeBackend, CpuSimdBackend};
use starling_engine::loader::{GgufFile, GgufValue, SafetensorsFile, WeightSource};
use starling_engine::tensor::{Dtype, LinearWeight};
use starling_engine::{AudioChunk, CancelToken, EngineError, SynthesisProvider, TtsOptions};

#[test]
fn gguf_v3_roundtrip_all_dtypes_and_metadata() {
    let f32_vals: Vec<f32> = (0..64).map(|i| (i as f32 - 32.0) * 0.125).collect();
    let f32_bytes: Vec<u8> = f32_vals.iter().flat_map(|v| v.to_le_bytes()).collect();
    let f16_bytes: Vec<u8> = f32_vals
        .iter()
        .flat_map(|v| f16::from_f32(*v).to_bits().to_le_bytes())
        .collect();
    let bf16_bytes: Vec<u8> = f32_vals
        .iter()
        .flat_map(|v| bf16::from_f32(*v).to_bits().to_le_bytes())
        .collect();
    let q8_bytes = LinearWeight::pack_f32_to_q8_0_gguf_bytes(&f32_vals).unwrap();
    let q4_bytes = LinearWeight::pack_f32_to_q4_0_gguf_bytes(&f32_vals).unwrap();

    let meta = vec![
        ("general.architecture", GgufValue::Str("cohere2".into())),
        ("cohere2.enc.num_layers", GgufValue::U32(24)),
        ("cohere2.enc.rms_norm_eps", GgufValue::F32(1e-5)),
        (
            "cohere2.lang_codes",
            GgufValue::Array(vec![
                GgufValue::Str("en".into()),
                GgufValue::Str("de".into()),
            ]),
        ),
        (
            "cohere2.align.dilations",
            GgufValue::Array(vec![GgufValue::I32(1), GgufValue::I32(2)]),
        ),
    ];
    let raw = GgufFile::encode_v3(
        &meta,
        &[
            ("w.f32", Dtype::F32, &[2, 32], &f32_bytes),
            ("w.f16", Dtype::F16, &[2, 32], &f16_bytes),
            ("w.bf16", Dtype::Bf16, &[2, 32], &bf16_bytes),
            ("w.q8", Dtype::Q8_0, &[2, 32], &q8_bytes),
            ("w.q4", Dtype::Q4_0, &[2, 32], &q4_bytes),
        ],
    )
    .unwrap();

    let g = GgufFile::from_bytes(raw).unwrap();
    assert_eq!(g.meta_str("general.architecture"), Some("cohere2"));
    assert_eq!(g.meta_u32("cohere2.enc.num_layers"), Some(24));
    assert!((g.meta_f32("cohere2.enc.rms_norm_eps").unwrap() - 1e-5).abs() < 1e-12);
    assert_eq!(
        g.meta_str_array("cohere2.lang_codes").unwrap(),
        vec!["en", "de"]
    );
    assert_eq!(
        g.meta_i64_array("cohere2.align.dilations").unwrap(),
        vec![1, 2]
    );

    // Check shape order is PyTorch row-major [out=2, in=32].
    for name in ["w.f32", "w.f16", "w.bf16", "w.q8", "w.q4"] {
        let t = g.get_tensor(name).unwrap();
        assert_eq!(t.shape, vec![2, 32]);
    }

    let backend = CpuSimdBackend::new();
    let x: Vec<f32> = (0..32).map(|i| ((i as f32) * 0.17).sin()).collect();
    let w_ref =
        LinearWeight::from_tensor(&g.get_tensor("w.f32").unwrap(), Some(vec![0.5, -0.25])).unwrap();
    let mut y_ref = vec![0.0f32; 2];
    backend.linear(&x, 1, &w_ref, &mut y_ref).unwrap();

    for (name, tol) in [
        ("w.f16", 1e-2),
        ("w.bf16", 5e-2),
        ("w.q8", 0.25),
        ("w.q4", 1.5),
    ] {
        let t = g.get_tensor(name).unwrap();
        let w = LinearWeight::from_tensor(&t, Some(vec![0.5, -0.25])).unwrap();
        let mut y = vec![0.0f32; 2];
        backend.linear(&x, 1, &w, &mut y).unwrap();
        for i in 0..2 {
            assert!(
                (y[i] - y_ref[i]).abs() <= tol,
                "{name}[{i}]: got {} expected {} (tol {tol})",
                y[i],
                y_ref[i]
            );
        }
    }
}

#[test]
fn safetensors_roundtrip_and_bf16_repack() {
    let vals: Vec<f32> = (0..128).map(|i| ((i as f32) * 0.31).cos()).collect();
    let bf16_bytes: Vec<u8> = vals
        .iter()
        .flat_map(|v| bf16::from_f32(*v).to_bits().to_le_bytes())
        .collect();
    let raw =
        SafetensorsFile::encode(&[("lin.weight", Dtype::Bf16, &[4, 32], &bf16_bytes)]).unwrap();
    let st = SafetensorsFile::from_bytes(raw).unwrap();
    let t = st.get_tensor("lin.weight").unwrap();
    assert_eq!(t.dtype, Dtype::Bf16);
    assert_eq!(t.shape, vec![4, 32]);

    let w = LinearWeight::from_tensor(&t, None).unwrap();
    let q8 = w.quantize_q8_0().unwrap();
    assert_eq!(q8.dtype(), Dtype::Q8_0);
    let mut row = vec![0.0f32; 32];
    q8.row_to_f32(2, &mut row).unwrap();
    let mut ref_row = vec![0.0f32; 32];
    w.row_to_f32(2, &mut ref_row).unwrap();
    for i in 0..32 {
        assert!((row[i] - ref_row[i]).abs() < 0.02);
    }
}

struct MockTts;
impl SynthesisProvider for MockTts {
    fn model_name(&self) -> &str {
        "mock-tts"
    }
    fn sample_rate(&self) -> u32 {
        24_000
    }
    fn synthesize_streaming(
        &self,
        _text: &str,
        _options: &TtsOptions,
        cancel: &CancelToken,
        on_chunk: &mut dyn FnMut(AudioChunk) -> std::result::Result<(), EngineError>,
    ) -> starling_engine::Result<()> {
        for i in 0..4 {
            cancel.check()?;
            on_chunk(AudioChunk {
                samples: vec![0.1; 128],
                sample_rate: 24_000,
                is_final: i == 3,
            })?;
        }
        Ok(())
    }
}

#[test]
fn synthesis_provider_seam_supports_streaming_cancellation() {
    let tts = MockTts;
    let cancel = CancelToken::new();
    let mut received = 0usize;
    let res = tts.synthesize_streaming("hello", &TtsOptions::default(), &cancel, &mut |chunk| {
        received += chunk.samples.len();
        if received >= 256 {
            cancel.cancel();
        }
        Ok(())
    });
    assert!(matches!(res, Err(EngineError::Cancelled)));
    assert_eq!(received, 256);
}
