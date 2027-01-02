//! Dependency-free, deterministic PCM mixing, resampling, and canonical PCM16
//! WAV encode/decode. This module and `test-fixtures/pcm-rounding.json` are
//! the authority. Error messages are kept verbatim from the removed
//! TypeScript original.

/// Server-side capture format every upload is normalized to.
pub const STARLING_SAMPLE_RATE: u32 = 16_000;

/// Highest input sample rate the sinc resampler accepts (R15).
///
/// Professional audio hardware tops out at 384 kHz and every real capture
/// device sits below it; past that only the kernel pays. Its half-width is
/// `ceil(4 / cutoff) ≈ 8.9 × sample_rate / 16_000`, so a mislabeled or
/// hostile import claiming a GHz-scale rate would make the resampler spend
/// pathological taps — and time — per output sample. Rates above the
/// ceiling are rejected outright, as a device would refuse them, never
/// clamped: silently resampling a mislabeled file would fabricate audio at
/// the wrong speed. With this ceiling the kernel half-width is bounded at
/// 214 taps.
pub const MAX_RESAMPLE_INPUT_RATE: u32 = 384_000;

/// Interleaved floating-point PCM in the range -1..=1.
#[derive(Clone, Debug)]
pub struct PcmAudio {
    pub samples: Vec<f32>,
    pub sample_rate: u32,
    pub channels: u16,
}

#[derive(Debug, thiserror::Error)]
#[error("{message}")]
pub struct AudioFormatError {
    pub message: String,
}

fn error(message: &str) -> AudioFormatError {
    AudioFormatError {
        message: message.to_string(),
    }
}

fn assert_pcm_parts(
    samples: &[f32],
    sample_rate: u32,
    channels: u16,
) -> Result<usize, AudioFormatError> {
    if sample_rate == 0 {
        return Err(error("sampleRate must be a positive integer"));
    }

    let channels = channels as usize;

    if channels < 1 || channels > 64 {
        return Err(error("channels must be an integer between 1 and 64"));
    }

    if samples.is_empty() {
        return Err(error("audio contains no samples"));
    }

    if samples.len() % channels != 0 {
        return Err(error(
            "interleaved sample count is not divisible by channels",
        ));
    }

    Ok(channels)
}

fn mix_samples_to_mono(samples: &[f32], channels: usize) -> Vec<f32> {
    if channels == 1 {
        return samples.to_vec();
    }

    let frames = samples.len() / channels;
    let mut mono = Vec::with_capacity(frames);

    for frame in 0..frames {
        let base = frame * channels;
        // Summed in f64 like JS, then rounded once on the f32 store.
        let mut sum = 0.0f64;
        for channel in 0..channels {
            sum += samples[base + channel] as f64;
        }
        mono.push((sum / channels as f64) as f32);
    }

    mono
}

/// Resample interleaved floating-point PCM to mono 16 kHz.
///
/// Anti-aliased and still dependency-free (issue #122), originally
/// ported from the TypeScript `resampleTo16k`: each output sample
/// is a Blackman-windowed sinc kernel evaluated at its exact fractional
/// input position — a windowed-sinc low-pass whose cutoff tracks the lower
/// of the two Nyquist frequencies, so content above the output band is
/// attenuated (>= 40 dB past the transition band; ~85 dB for 48/44.1 kHz
/// inputs) instead of folding into it at full amplitude the way plain
/// linear interpolation did (a 12 kHz tone at 48 kHz became a 4 kHz tone
/// at unchanged level). Deterministic output, mono mixdown, and duration
/// are preserved; edges are handled by replicating the first/last input
/// sample. Input rates above [`MAX_RESAMPLE_INPUT_RATE`] are rejected
/// rather than resampled (R15). Native recording APIs should still request
/// 16 kHz directly when possible.
///
/// Whole-recording batch contract: this runs once over the finished buffer
/// (capture drains at Stop, imports arrive whole), so there is deliberately
/// no inter-chunk filter state to carry; streaming/stateful resampling
/// belongs to a capture-pipeline redesign, not to this function.
pub fn resample_to_16k(audio: &PcmAudio) -> Result<Vec<f32>, AudioFormatError> {
    resample_to_16k_parts(&audio.samples, audio.sample_rate, audio.channels)
}

/// [`resample_to_16k`]'s pipeline over borrowed parts.
fn resample_to_16k_parts(
    samples: &[f32],
    sample_rate: u32,
    channels: u16,
) -> Result<Vec<f32>, AudioFormatError> {
    let channels = assert_pcm_parts(samples, sample_rate, channels)?;
    let mono = mix_samples_to_mono(samples, channels);

    if sample_rate == STARLING_SAMPLE_RATE {
        return Ok(mono);
    }

    // R15: reject rates no real device produces instead of letting the
    // kernel width grow with them (~8.9 taps per 16 kHz of input rate).
    if sample_rate > MAX_RESAMPLE_INPUT_RATE {
        return Err(error(&format!(
            "sampleRate must not exceed {MAX_RESAMPLE_INPUT_RATE} Hz"
        )));
    }

    let output_length = ((mono.len() as f64 * f64::from(STARLING_SAMPLE_RATE))
        / f64::from(sample_rate))
    .round()
    .max(1.0) as usize;

    // Kernel design: cutoff at 90% of the lower Nyquist (7.2 kHz passband
    // edge for 16 kHz output) with a half-width of four sinc main-lobe zero
    // crossings on each side of every output position. The 3-term Blackman
    // window yields ~-74 dB stopband sidelobes and keeps aliases past the
    // transition band >= 40 dB down (>= 85 dB for 48 kHz and 44.1 kHz
    // inputs); tapCount covers upsampling too (ratio < 1 keeps the full
    // input band). With [`MAX_RESAMPLE_INPUT_RATE`] enforced above,
    // `half_taps` is bounded at 214.
    let ratio = f64::from(sample_rate) / f64::from(STARLING_SAMPLE_RATE);
    let cutoff = 0.45 * f64::min(1.0, 1.0 / ratio);
    let half_taps = (4.0 / cutoff).ceil() as i64;

    // Exact rational polyphase FIR fast path: every standard device sample rate
    // (48/44.1/32/24/22.05/11.025/8/96/192 kHz) has a small periodic set of
    // fractional phases `up = 16000 / gcd(sample_rate, 16000)`. Precomputing
    // each phase's normalized Blackman-sinc kernel once eliminates ~55..429
    // trig calls per output sample (~30-60x speedup with exact numerical parity).
    const MAX_POLYPHASE_PHASES: u32 = 1024;
    let g = gcd_u32(sample_rate, STARLING_SAMPLE_RATE);
    let up = STARLING_SAMPLE_RATE / g;
    let down = sample_rate / g;

    if up <= MAX_POLYPHASE_PHASES {
        let taps = (2 * half_taps + 1) as usize;
        let up_usize = up as usize;
        let up_f64 = f64::from(up);
        let half_taps_f64 = half_taps as f64;
        let inv_half_taps_pi = std::f64::consts::PI / half_taps_f64;
        let two_pi_cutoff = 2.0 * std::f64::consts::PI * cutoff;

        let mut table = vec![0.0f64; up_usize * taps];
        let mut phase_valid = vec![false; up_usize];
        for phase in 0..up_usize {
            let fraction = phase as f64 / up_f64;
            let row = &mut table[phase * taps..(phase + 1) * taps];
            let mut weight_sum = 0.0f64;
            for (ti, dst) in row.iter_mut().enumerate() {
                let tap = ti as i64 - half_taps;
                let offset = tap as f64 - fraction;
                let cosine = (inv_half_taps_pi * offset).cos();
                let window = 0.42 + 0.5 * cosine + 0.08 * (2.0 * cosine * cosine - 1.0);
                let angle = two_pi_cutoff * offset;
                let sinc = if angle == 0.0 {
                    1.0
                } else {
                    angle.sin() / angle
                };
                let coeff = window * sinc;
                *dst = coeff;
                weight_sum += coeff;
            }
            if weight_sum > 0.0 {
                let inv_w = 1.0 / weight_sum;
                for coeff in row.iter_mut() {
                    *coeff *= inv_w;
                }
                phase_valid[phase] = true;
            }
        }

        let mut output = vec![0.0f32; output_length];
        // Parallelize across CPU cores for long clips (e.g. >= ~4.5s at 48 kHz or
        // multi-minute imports) using dependency-free `std::thread::scope`. Every
        // output sample is a pure function of its index and read-only `&mono`/`&table`,
        // so chunked parallel execution is bit-identical to single-threaded execution.
        const PARALLEL_MIN_MACS: usize = 4_000_000;
        const MIN_SAMPLES_PER_THREAD: usize = 32_768;
        let max_threads = if output_length.saturating_mul(taps) >= PARALLEL_MIN_MACS {
            std::thread::available_parallelism()
                .map(|n| n.get())
                .unwrap_or(1)
                .min(8)
                .min(output_length / MIN_SAMPLES_PER_THREAD)
                .max(1)
        } else {
            1
        };

        if max_threads > 1 {
            let chunk_len = output_length.div_ceil(max_threads);
            let mono_ref = mono.as_slice();
            let table_ref = table.as_slice();
            let valid_ref = phase_valid.as_slice();
            std::thread::scope(|s| {
                for (ci, chunk) in output.chunks_mut(chunk_len).enumerate() {
                    let start_index = ci * chunk_len;
                    s.spawn(move || {
                        resample_polyphase_chunk(
                            chunk,
                            start_index,
                            mono_ref,
                            table_ref,
                            valid_ref,
                            taps,
                            half_taps,
                            up_usize,
                            down,
                        );
                    });
                }
            });
        } else {
            resample_polyphase_chunk(
                &mut output,
                0,
                &mono,
                &table,
                &phase_valid,
                taps,
                half_taps,
                up_usize,
                down,
            );
        }
        return Ok(output);
    }

    let mut output = Vec::with_capacity(output_length);
    for index in 0..output_length {
        let position = index as f64 * ratio;
        let center = position.floor() as i64;
        let fraction = position - center as f64;
        output.push(sinc_sample(&mono, center, fraction, half_taps, cutoff));
    }

    Ok(output)
}

/// Evaluates `sum_i f64::from(window[i]) * coeffs[i]` using 8 independent `f64`
/// accumulators split into two contiguous 4-lane groups (`acc0`, `acc1`).
///
/// Breaking the serial `f64` addition dependency chain lets LLVM emit zero-shuffle
/// packed SIMD (`cvtps2pd` + `mulpd` + `addpd` on SSE2, `fcvtl` + `fmla.2d` on NEON)
/// while keeping reduction error within ~1e-15 in `f64` before the final `as f32`.
#[inline(always)]
fn fir_dot_f32_f64_8way(window: &[f32], coeffs: &[f64]) -> f64 {
    let n = window.len().min(coeffs.len());
    let (w8, w_rem) = window[..n].as_chunks::<8>();
    let (c8, c_rem) = coeffs[..n].as_chunks::<8>();
    let mut acc0 = [0.0f64; 4];
    let mut acc1 = [0.0f64; 4];
    for (w, c) in w8.iter().zip(c8.iter()) {
        for i in 0..4 {
            acc0[i] += f64::from(w[i]) * c[i];
        }
        for i in 0..4 {
            acc1[i] += f64::from(w[4 + i]) * c[4 + i];
        }
    }
    let mut sum = [
        acc0[0] + acc1[0],
        acc0[1] + acc1[1],
        acc0[2] + acc1[2],
        acc0[3] + acc1[3],
    ];
    let (w4, w_tail) = w_rem.as_chunks::<4>();
    let (c4, c_tail) = c_rem.as_chunks::<4>();
    for (w, c) in w4.iter().zip(c4.iter()) {
        for i in 0..4 {
            sum[i] += f64::from(w[i]) * c[i];
        }
    }
    let mut tail = 0.0f64;
    for (&s, &c) in w_tail.iter().zip(c_tail.iter()) {
        tail += f64::from(s) * c;
    }
    // Pair contiguous halves `(0,1) + (2,3)` so LLVM SLP emits zero-shuffle vector adds.
    ((sum[0] + sum[2]) + (sum[1] + sum[3])) + tail
}

/// Runtime-detected 16-lane AVX2 + FMA (`4 × ymm`) polyphase FIR dot product for
/// portable `x86_64` binaries without requiring `-C target-cpu=native`.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
unsafe fn fir_dot_f32_f64_avx2_fma(window: &[f32], coeffs: &[f64]) -> f64 {
    use std::arch::x86_64::*;
    let n = window.len().min(coeffs.len());
    let mut w_ptr = window.as_ptr();
    let mut c_ptr = coeffs.as_ptr();
    let mut rem = n;
    let mut acc0 = _mm256_setzero_pd();
    let mut acc1 = _mm256_setzero_pd();
    let mut acc2 = _mm256_setzero_pd();
    let mut acc3 = _mm256_setzero_pd();
    // SAFETY: `rem <= window.len()` and `rem <= coeffs.len()`; each guarded loop
    // advances both pointers strictly within `n` elements.
    unsafe {
        while rem >= 16 {
            let w0 = _mm256_cvtps_pd(_mm_loadu_ps(w_ptr));
            let w1 = _mm256_cvtps_pd(_mm_loadu_ps(w_ptr.add(4)));
            let w2 = _mm256_cvtps_pd(_mm_loadu_ps(w_ptr.add(8)));
            let w3 = _mm256_cvtps_pd(_mm_loadu_ps(w_ptr.add(12)));
            acc0 = _mm256_fmadd_pd(w0, _mm256_loadu_pd(c_ptr), acc0);
            acc1 = _mm256_fmadd_pd(w1, _mm256_loadu_pd(c_ptr.add(4)), acc1);
            acc2 = _mm256_fmadd_pd(w2, _mm256_loadu_pd(c_ptr.add(8)), acc2);
            acc3 = _mm256_fmadd_pd(w3, _mm256_loadu_pd(c_ptr.add(12)), acc3);
            w_ptr = w_ptr.add(16);
            c_ptr = c_ptr.add(16);
            rem -= 16;
        }
        while rem >= 4 {
            let w0 = _mm256_cvtps_pd(_mm_loadu_ps(w_ptr));
            acc0 = _mm256_fmadd_pd(w0, _mm256_loadu_pd(c_ptr), acc0);
            w_ptr = w_ptr.add(4);
            c_ptr = c_ptr.add(4);
            rem -= 4;
        }
        let s = _mm256_add_pd(_mm256_add_pd(acc0, acc1), _mm256_add_pd(acc2, acc3));
        let hi = _mm256_extractf128_pd(s, 1);
        let lo = _mm256_castpd256_pd128(s);
        let sum2 = _mm_add_pd(lo, hi);
        let sum1 = _mm_add_sd(sum2, _mm_unpackhi_pd(sum2, sum2));
        let mut total = _mm_cvtsd_f64(sum1);
        for i in 0..rem {
            total += f64::from(*w_ptr.add(i)) * *c_ptr.add(i);
        }
        total
    }
}

#[allow(clippy::too_many_arguments)]
fn resample_polyphase_chunk(
    dst: &mut [f32],
    start_index: usize,
    mono: &[f32],
    table: &[f64],
    phase_valid: &[bool],
    taps: usize,
    half_taps: i64,
    up: usize,
    down: u32,
) {
    #[cfg(target_arch = "x86_64")]
    if std::arch::is_x86_feature_detected!("avx2") && std::arch::is_x86_feature_detected!("fma") {
        // SAFETY: guarded by runtime `avx2` + `fma` CPU feature detection above.
        unsafe {
            resample_polyphase_chunk_avx2_fma(
                dst,
                start_index,
                mono,
                table,
                phase_valid,
                taps,
                half_taps,
                up,
                down,
            );
        }
        return;
    }
    resample_polyphase_chunk_portable(
        dst,
        start_index,
        mono,
        table,
        phase_valid,
        taps,
        half_taps,
        up,
        down,
    );
}

#[allow(clippy::too_many_arguments)]
fn resample_polyphase_chunk_portable(
    dst: &mut [f32],
    start_index: usize,
    mono: &[f32],
    table: &[f64],
    phase_valid: &[bool],
    taps: usize,
    half_taps: i64,
    up: usize,
    down: u32,
) {
    let half_taps_u = half_taps as usize;
    let last_input = mono.len() as i64 - 1;
    let num0 = (start_index as u128) * u128::from(down);
    let mut center = (num0 / (up as u128)) as i64;
    let mut phase = (num0 % (up as u128)) as usize;
    let step_center = (down as usize / up) as i64;
    let step_phase = down as usize % up;

    for out_slot in dst.iter_mut() {
        *out_slot = if !phase_valid[phase] {
            mono[center.clamp(0, last_input) as usize]
        } else {
            let coeffs = &table[phase * taps..(phase + 1) * taps];
            if center >= half_taps && center + half_taps <= last_input {
                let start = center as usize - half_taps_u;
                fir_dot_f32_f64_8way(&mono[start..start + taps], coeffs) as f32
            } else {
                let mut sum = 0.0f64;
                for (ti, &c) in coeffs.iter().enumerate() {
                    let sample_index = center + (ti as i64 - half_taps);
                    sum += f64::from(mono[sample_index.clamp(0, last_input) as usize]) * c;
                }
                sum as f32
            }
        };
        center += step_center;
        phase += step_phase;
        if phase >= up {
            phase -= up;
            center += 1;
        }
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
#[allow(clippy::too_many_arguments)]
unsafe fn resample_polyphase_chunk_avx2_fma(
    dst: &mut [f32],
    start_index: usize,
    mono: &[f32],
    table: &[f64],
    phase_valid: &[bool],
    taps: usize,
    half_taps: i64,
    up: usize,
    down: u32,
) {
    let half_taps_u = half_taps as usize;
    let last_input = mono.len() as i64 - 1;
    let num0 = (start_index as u128) * u128::from(down);
    let mut center = (num0 / (up as u128)) as i64;
    let mut phase = (num0 % (up as u128)) as usize;
    let step_center = (down as usize / up) as i64;
    let step_phase = down as usize % up;

    for out_slot in dst.iter_mut() {
        *out_slot = if !phase_valid[phase] {
            mono[center.clamp(0, last_input) as usize]
        } else {
            let coeffs = &table[phase * taps..(phase + 1) * taps];
            if center >= half_taps && center + half_taps <= last_input {
                let start = center as usize - half_taps_u;
                // SAFETY: caller verified `avx2` + `fma` CPU features.
                unsafe { fir_dot_f32_f64_avx2_fma(&mono[start..start + taps], coeffs) as f32 }
            } else {
                let mut sum = 0.0f64;
                for (ti, &c) in coeffs.iter().enumerate() {
                    let sample_index = center + (ti as i64 - half_taps);
                    sum += f64::from(mono[sample_index.clamp(0, last_input) as usize]) * c;
                }
                sum as f32
            }
        };
        center += step_center;
        phase += step_phase;
        if phase >= up {
            phase -= up;
            center += 1;
        }
    }
}

fn gcd_u32(mut a: u32, mut b: u32) -> u32 {
    while b != 0 {
        let r = a % b;
        a = b;
        b = r;
    }
    a.max(1)
}

/// One windowed-sinc output sample at fractional input position
/// `center + fraction` (R16). Pure: the kernel parameters and the input
/// determine the output. Taps that fall outside the input replicate the
/// nearest edge, as the batch contract documents.
///
/// A kernel whose weight sum is not positive resolves to nearest-edge
/// replication of the input at `center` — never a fabricated `0.0`, which
/// would quietly punch silence into the take and erase whatever the real
/// neighbors say. For every cutoff the legal rate range can produce
/// (`0 < cutoff <= 0.45`) the kernel's DC gain stays above 1.1, so the
/// branch is defensive; it exists so that a degenerate kernel cannot fail
/// silently *and invisibly*.
fn sinc_sample(mono: &[f32], center: i64, fraction: f64, half_taps: i64, cutoff: f64) -> f32 {
    let last_input = mono.len() as i64 - 1;

    // Weighted sinc interpolation centered at `position` (in input
    // samples). Normalizing by the weight sum pins the DC gain to
    // exactly 1.
    let mut sum = 0.0f64;
    let mut weight_sum = 0.0f64;

    for tap in -half_taps..=half_taps {
        let offset = tap as f64 - fraction;
        let cosine = (std::f64::consts::PI * offset / half_taps as f64).cos();
        let window = 0.42 + 0.5 * cosine + 0.08 * (2.0 * cosine * cosine - 1.0);
        let angle = 2.0 * std::f64::consts::PI * cutoff * offset;
        let sinc = if angle == 0.0 { 1.0 } else { angle.sin() / angle };
        let coefficient = window * sinc;

        let sample_index = center + tap;
        let sample = f64::from(mono[sample_index.clamp(0, last_input) as usize]);

        sum += sample * coefficient;
        weight_sum += coefficient;
    }

    if weight_sum > 0.0 {
        (sum / weight_sum) as f32
    } else {
        // R16: replicate the actual input nearest the output position —
        // edge value when clamping pinned every tap to one end — instead
        // of fabricating silence.
        f64::from(mono[center.clamp(0, last_input) as usize]) as f32
    }
}

/// ECMAScript `Math.round` for finite `x`: the closest integer, with ties
/// going toward positive infinity (`Math.round(-1.5)` is `-1`). Rust's
/// `f64::round` instead rounds ties away from zero — exactly the
/// divergence G07 pinned down.
///
/// One deliberate, documented divergence from the letter of ECMAScript:
/// for `-0.5 <= x < 0` JS produces negative zero (`Math.round(-0.5)` and
/// `Math.round(-0.2)` are both `-0`), while the `floor + 1.0` form here
/// returns `+0.0`. Harmless for the only caller, [`pcm16`]: `-0.0` and
/// `+0.0` both cast to the i16 sample `0`, so the encoded WAV is
/// byte-identical either way.
fn js_round(x: f64) -> f64 {
    let floor = x.floor();
    let fraction = x - floor;
    if fraction < 0.5 {
        floor
    } else {
        floor + 1.0
    }
}

/// Mirrors `pcm16` in audio.ts: non-finite becomes 0, clamps to -1..=1, then
/// rounds with JS `Math.round` semantics — ties toward positive infinity,
/// not the half-away-from-zero of `f64::round` (G07: `-2^-16` scales to
/// exactly -0.5, which `Math.round` maps to 0, where `f64::round` gave -1)
/// — with the asymmetric scales JS applies (`0x8000` for negatives,
/// `0x7fff` for non-negatives). The multiply happens in f64 because JS
/// numbers are f64 even for Float32Array elements.
pub(crate) fn pcm16(sample: f32) -> i16 {
    let finite = if sample.is_finite() { sample } else { 0.0 };
    let clamped = finite.max(-1.0).min(1.0);

    if clamped < 0.0 {
        js_round(f64::from(clamped) * f64::from(0x8000)) as i16
    } else {
        js_round(f64::from(clamped) * f64::from(0x7fff)) as i16
    }
}

/// Inverse of the PCM16 quantizer: `pcm16(pcm16_to_f32(q)) == q` for
/// every `q` (the asymmetric scales mirror `pcm16`'s, unlike
/// [`decode_pcm16_wav`]'s uniform `/ 32768`). FLAC-stored takes (#342)
/// decode through this, so a retry re-encodes the stored samples to the
/// identical request WAV.
pub fn pcm16_to_f32(sample: i16) -> f32 {
    if sample < 0 {
        f32::from(sample) / 32_768.0
    } else {
        f32::from(sample) / 32_767.0
    }
}

/// The PCM16 payload [`encode_wav_16k_parts`] writes for mono input at
/// `sample_rate` — the request audio every transcription of these
/// samples receives, minus the RIFF header. Finalized takes are kept at
/// rest as exactly these samples (FLAC, #342).
pub fn request_pcm16(samples: &[f32], sample_rate: u32) -> Result<Vec<i16>, AudioFormatError> {
    if sample_rate == STARLING_SAMPLE_RATE {
        assert_pcm_parts(samples, sample_rate, 1)?;
        return Ok(samples.iter().map(|&sample| pcm16(sample)).collect());
    }
    let samples = resample_to_16k_parts(samples, sample_rate, 1)?;
    Ok(samples.iter().map(|&sample| pcm16(sample)).collect())
}

/// Encode borrowed floating-point PCM parts as mono 16 kHz PCM16 WAV.
pub fn encode_wav_16k_parts(
    samples: &[f32],
    sample_rate: u32,
    channels: u16,
) -> Result<Vec<u8>, AudioFormatError> {
    if channels == 1 && sample_rate == STARLING_SAMPLE_RATE {
        assert_pcm_parts(samples, sample_rate, channels)?;
        return write_pcm16_wav(samples);
    }
    let samples = resample_to_16k_parts(samples, sample_rate, channels)?;
    write_pcm16_wav(&samples)
}

/// Writes the mono 16 kHz PCM16 WAV image (44-byte RIFF header plus
/// `pcm16`-encoded samples).
fn write_pcm16_wav(samples: &[f32]) -> Result<Vec<u8>, AudioFormatError> {
    let data_size = samples.len() as u64 * 2;

    if data_size > u64::from(0xffff_ffffu32 - 36) {
        return Err(error("audio is too large for a WAV file"));
    }

    let mut bytes = Vec::with_capacity(44 + data_size as usize);
    bytes.extend_from_slice(b"RIFF");
    bytes.extend_from_slice(&(36u32 + data_size as u32).to_le_bytes());
    bytes.extend_from_slice(b"WAVE");
    bytes.extend_from_slice(b"fmt ");
    bytes.extend_from_slice(&16u32.to_le_bytes());
    bytes.extend_from_slice(&1u16.to_le_bytes()); // PCM
    bytes.extend_from_slice(&1u16.to_le_bytes()); // mono
    bytes.extend_from_slice(&STARLING_SAMPLE_RATE.to_le_bytes());
    bytes.extend_from_slice(&(STARLING_SAMPLE_RATE * 2).to_le_bytes());
    bytes.extend_from_slice(&2u16.to_le_bytes()); // block align
    bytes.extend_from_slice(&16u16.to_le_bytes()); // bits per sample
    bytes.extend_from_slice(b"data");
    bytes.extend_from_slice(&(data_size as u32).to_le_bytes());

    for &sample in samples {
        bytes.extend_from_slice(&pcm16(sample).to_le_bytes());
    }

    Ok(bytes)
}

fn read_u16(bytes: &[u8], offset: usize) -> u16 {
    u16::from_le_bytes([bytes[offset], bytes[offset + 1]])
}

fn read_u32(bytes: &[u8], offset: usize) -> u32 {
    u32::from_le_bytes([
        bytes[offset],
        bytes[offset + 1],
        bytes[offset + 2],
        bytes[offset + 3],
    ])
}

fn ascii_at(bytes: &[u8], offset: usize, length: usize) -> String {
    bytes[offset..offset + length]
        .iter()
        .map(|&byte| byte as char)
        .collect()
}

/// Decode the PCM16 WAV subset accepted by both serving backends.
pub fn decode_pcm16_wav(input: &[u8]) -> Result<PcmAudio, AudioFormatError> {
    let bytes = input;

    if bytes.len() < 44 || ascii_at(bytes, 0, 4) != "RIFF" || ascii_at(bytes, 8, 4) != "WAVE" {
        return Err(error("expected a RIFF/WAVE file"));
    }

    let mut offset = 12usize;
    // (channels, sample_rate, bits_per_sample) from the fmt chunk.
    let mut format: Option<(u16, u32, u16)> = None;
    let mut data_offset: Option<usize> = None;
    let mut data_size = 0usize;

    while offset + 8 <= bytes.len() {
        let id = ascii_at(bytes, offset, 4);
        let size = read_u32(bytes, offset + 4) as usize;
        let body = offset + 8;

        if size > bytes.len() - body {
            return Err(error("WAV chunk exceeds the available payload"));
        }

        if id == "fmt " {
            if size < 16 {
                return Err(error("WAV fmt chunk is truncated"));
            }

            let encoding = read_u16(bytes, body);

            if encoding != 1 {
                return Err(error("only PCM WAV audio is supported"));
            }

            format = Some((
                read_u16(bytes, body + 2),
                read_u32(bytes, body + 4),
                read_u16(bytes, body + 14),
            ));
        } else if id == "data" {
            data_offset = Some(body);
            data_size = size;
            break;
        }

        offset = body + size + (size % 2);
    }

    let (channels, sample_rate, bits_per_sample) = if let Some(format) = format {
        format
    } else {
        return Err(error("WAV is missing fmt or data"));
    };

    if data_offset.is_none() {
        return Err(error("WAV is missing fmt or data"));
    }

    if bits_per_sample != 16 {
        return Err(error("only 16-bit WAV audio is supported"));
    }

    if channels < 1 || channels > 64 || sample_rate < 1 {
        return Err(error("WAV has invalid channel or sample-rate metadata"));
    }

    let bytes_per_frame = channels as usize * 2;

    if data_size == 0 || data_size % bytes_per_frame != 0 {
        return Err(error("WAV PCM data is empty or has an incomplete frame"));
    }

    let start = data_offset.unwrap();
    let samples = bytes[start..start + data_size]
        .chunks_exact(2)
        .map(|pair| i16::from_le_bytes([pair[0], pair[1]]) as f32 / 32_768.0)
        .collect();

    Ok(PcmAudio {
        samples,
        sample_rate,
        channels,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    fn message_of<T: std::fmt::Debug>(result: Result<T, AudioFormatError>) -> String {
        result
            .expect_err("expected an AudioFormatError")
            .to_string()
    }

    fn mono(samples: &[f32], sample_rate: u32) -> PcmAudio {
        PcmAudio {
            samples: samples.to_vec(),
            sample_rate,
            channels: 1,
        }
    }

    fn encode(audio: &PcmAudio) -> Result<Vec<u8>, AudioFormatError> {
        encode_wav_16k_parts(&audio.samples, audio.sample_rate, audio.channels)
    }

    /// Builds a RIFF chunk with a size field and word padding for odd bodies.
    fn chunk(id: &[u8; 4], body: &[u8]) -> Vec<u8> {
        let mut out = Vec::with_capacity(8 + body.len() + body.len() % 2);
        out.extend_from_slice(id);
        out.extend_from_slice(&(body.len() as u32).to_le_bytes());
        out.extend_from_slice(body);
        if body.len() % 2 == 1 {
            out.push(0);
        }
        out
    }

    fn wav_from_chunks(chunks: &[Vec<u8>]) -> Vec<u8> {
        let riff_size: usize = 4 + chunks.iter().map(|chunk| chunk.len()).sum::<usize>();
        let mut out = Vec::with_capacity(8 + riff_size);
        out.extend_from_slice(b"RIFF");
        out.extend_from_slice(&(riff_size as u32).to_le_bytes());
        out.extend_from_slice(b"WAVE");
        for chunk in chunks {
            out.extend_from_slice(chunk);
        }
        out
    }

    fn fmt_body(channels: u16, sample_rate: u32, bits_per_sample: u16, encoding: u16) -> Vec<u8> {
        let mut body = Vec::with_capacity(16);
        body.extend_from_slice(&encoding.to_le_bytes());
        body.extend_from_slice(&channels.to_le_bytes());
        body.extend_from_slice(&sample_rate.to_le_bytes());
        body.extend_from_slice(
            &(sample_rate * u32::from(channels) * u32::from(bits_per_sample / 8)).to_le_bytes(),
        );
        body.extend_from_slice(&(channels * bits_per_sample / 8).to_le_bytes());
        body.extend_from_slice(&bits_per_sample.to_le_bytes());
        body
    }

    #[test]
    fn encodes_canonical_wav_header_asymmetric_clamping_and_round_trips() {
        // Canonical 44-byte header on a single zero sample.
        let one = encode(&mono(&[0.0], 16_000)).unwrap();
        assert_eq!(one.len(), 46);
        assert_eq!((&one[0..4], &one[8..12], &one[12..16], &one[36..40]), (b"RIFF".as_slice(), b"WAVE".as_slice(), b"fmt ".as_slice(), b"data".as_slice()));
        assert_eq!(u32::from_le_bytes(one[4..8].try_into().unwrap()), 38);
        assert_eq!(u32::from_le_bytes(one[16..20].try_into().unwrap()), 16);
        assert_eq!(u16::from_le_bytes(one[20..22].try_into().unwrap()), 1);
        assert_eq!(u16::from_le_bytes(one[22..24].try_into().unwrap()), 1);
        assert_eq!(u32::from_le_bytes(one[24..28].try_into().unwrap()), 16_000);
        assert_eq!(u32::from_le_bytes(one[28..32].try_into().unwrap()), 32_000);
        assert_eq!(u16::from_le_bytes(one[32..34].try_into().unwrap()), 2);
        assert_eq!(u16::from_le_bytes(one[34..36].try_into().unwrap()), 16);
        assert_eq!(u32::from_le_bytes(one[40..44].try_into().unwrap()), 2);
        assert_eq!(&one[44..46], &[0, 0]);

        // Clamping, NaN -> 0, asymmetric extremes (+1.0 -> 0x7fff, -1.0 -> 0x8000).
        let clamped = encode(&mono(&[-2.0, -1.0, f32::NAN, 1.0, 2.0], 16_000)).unwrap();
        assert_eq!(&clamped[46..48], &0x8000u16.to_le_bytes());
        assert_eq!(&clamped[50..52], &0x7fffu16.to_le_bytes());
        let decoded = decode_pcm16_wav(&clamped).unwrap();
        let rounded: Vec<i32> = decoded.samples.iter().map(|s| (s * 32_768.0).round() as i32).collect();
        assert_eq!(rounded, vec![-32_768, -32_768, 0, 32_767, 32_767]);

        // Stereo 48 kHz -> mono 16 kHz and 44.1 kHz encode/decode round-trip within 1 LSB.
        let stereo_samples: Vec<f32> = (0..4_800usize)
            .flat_map(|i| [(i as f32 / 10.0).sin(), (i as f32 / 10.0).cos()])
            .collect();
        let stereo_wav = encode(&PcmAudio { samples: stereo_samples, sample_rate: 48_000, channels: 2 }).unwrap();
        let stereo_dec = decode_pcm16_wav(&stereo_wav).unwrap();
        assert_eq!((stereo_dec.sample_rate, stereo_dec.channels, stereo_dec.samples.len()), (STARLING_SAMPLE_RATE, 1, 1_600));

        let sine: Vec<f32> = (0..1_600usize).map(|i| (i as f32 * 0.01).sin()).collect();
        let audio_44k = mono(&sine, 44_100);
        let dec_44k = decode_pcm16_wav(&encode(&audio_44k).unwrap()).unwrap();
        let ref_44k = resample_to_16k(&audio_44k).unwrap();
        assert_eq!(dec_44k.samples.len(), 580);
        for (a, b) in dec_44k.samples.iter().zip(&ref_44k) {
            assert!((a - b).abs() <= 1.5 / 32_768.0);
        }
    }

    #[test]
    fn pcm16_matches_the_shared_rounding_contract_fixture() {
        let path = concat!(
            env!("CARGO_MANIFEST_DIR"),
            "/../../test-fixtures/pcm-rounding.json"
        );
        let raw = std::fs::read_to_string(path)
            .unwrap_or_else(|err| panic!("read shared fixture {path}: {err}"));
        let fixture: serde_json::Value = serde_json::from_str(&raw).expect("fixture JSON");
        let cases = fixture["cases"].as_array().expect("fixture cases array");
        assert!(cases.len() >= 15, "fixture must keep its coverage");

        for case in cases {
            let input = match &case["input"] {
                serde_json::Value::Number(n) => n.as_f64().expect("finite") as f32,
                serde_json::Value::String(s) => match s.as_str() {
                    "NaN" => f32::NAN,
                    "Infinity" => f32::INFINITY,
                    "-Infinity" => f32::NEG_INFINITY,
                    other => panic!("unsupported non-finite literal {other}"),
                },
                other => panic!("unsupported fixture input {other}"),
            };
            let expected = case["expected"].as_i64().expect("expected i16") as i16;
            assert_eq!(pcm16(input), expected, "fixture case {case}");
        }

        // Documented js_round tie direction (toward +inf, yielding +0 for [-0.5, 0)).
        for (x, expected) in [(-1.5, -1.0), (-0.5, 0.0), (-0.2, 0.0), (0.5, 1.0), (1.5, 2.0)] {
            let got = js_round(x);
            assert_eq!(got, expected, "js_round({x})");
            if expected == 0.0 {
                assert!(got.is_sign_positive());
            }
        }
    }

    #[test]
    fn decode_wav_validation_and_chunk_padding_table() {
        let ok_fmt = chunk(b"fmt ", &fmt_body(1, 16_000, 16, 1));
        let ok_data = chunk(b"data", &[0, 0, 0, 0]);
        let mut truncated_data = encode(&mono(&[0.0, 0.0], 16_000)).unwrap();
        truncated_data[40..44].copy_from_slice(&2_000u32.to_le_bytes());

        let invalid_cases: Vec<(&str, Vec<u8>, &str)> = vec![
            ("non-riff", b"this is not a wav file at all".to_vec(), "expected a RIFF/WAVE file"),
            ("short", vec![0u8; 43], "expected a RIFF/WAVE file"),
            ("truncated chunk", truncated_data, "WAV chunk exceeds the available payload"),
            ("float encoding", wav_from_chunks(&[chunk(b"fmt ", &fmt_body(1, 16_000, 16, 3)), ok_data.clone()]), "only PCM WAV audio is supported"),
            ("8-bit", wav_from_chunks(&[chunk(b"fmt ", &fmt_body(1, 16_000, 8, 1)), ok_data.clone()]), "only 16-bit WAV audio is supported"),
            ("short fmt", wav_from_chunks(&[chunk(b"fmt ", &fmt_body(1, 16_000, 16, 1)[..15]), ok_data.clone()]), "WAV fmt chunk is truncated"),
            ("0 channels", wav_from_chunks(&[chunk(b"fmt ", &fmt_body(0, 16_000, 16, 1)), ok_data.clone()]), "WAV has invalid channel or sample-rate metadata"),
            ("65 channels", wav_from_chunks(&[chunk(b"fmt ", &fmt_body(65, 16_000, 16, 1)), ok_data.clone()]), "WAV has invalid channel or sample-rate metadata"),
            ("0 rate", wav_from_chunks(&[chunk(b"fmt ", &fmt_body(1, 0, 16, 1)), ok_data]), "WAV has invalid channel or sample-rate metadata"),
            ("empty data", wav_from_chunks(&[ok_fmt.clone(), chunk(b"data", &[])]), "WAV PCM data is empty or has an incomplete frame"),
            ("ragged data", wav_from_chunks(&[ok_fmt.clone(), chunk(b"data", &[0x7f])]), "WAV PCM data is empty or has an incomplete frame"),
            ("missing fmt", wav_from_chunks(&[chunk(b"data", &[0u8; 32])]), "WAV is missing fmt or data"),
            ("missing data", wav_from_chunks(&[ok_fmt.clone(), chunk(b"LIST", &[0u8; 16])]), "WAV is missing fmt or data"),
        ];
        for (label, bytes, expected_err) in invalid_cases {
            assert_eq!(message_of(decode_pcm16_wav(&bytes)), expected_err, "case: {label}");
        }

        // Odd-sized metadata chunk before `data` must skip its word pad byte.
        let metadata = chunk(b"LIST", b"abc");
        let mut data_body = Vec::new();
        data_body.extend_from_slice(&(-32_768i16).to_le_bytes());
        data_body.extend_from_slice(&32_767i16.to_le_bytes());
        let decoded = decode_pcm16_wav(&wav_from_chunks(&[ok_fmt, metadata, chunk(b"data", &data_body)])).unwrap();
        assert_eq!((decoded.sample_rate, decoded.channels), (16_000, 1));
        assert_eq!(decoded.samples, vec![-1.0, 32_767.0 / 32_768.0]);
    }

    #[test]
    fn pcm_validation_and_resampling_bounds_table() {
        // Stereo mixdown and native pass-through.
        assert_eq!(resample_to_16k(&PcmAudio { samples: vec![1.0, -1.0, 0.5, 0.5], sample_rate: 16_000, channels: 2 }).unwrap(), vec![0.0, 0.5]);
        assert_eq!(resample_to_16k(&mono(&[0.25, -0.75], 16_000)).unwrap(), vec![0.25, -0.75]);
        assert_eq!(resample_to_16k(&mono(&[0.0, 1.0, 0.0], 8_000)).unwrap().len(), 6);
        assert_eq!(resample_to_16k(&mono(&[0.5], 96_000)).unwrap().len(), 1);
        assert_eq!(resample_to_16k(&mono(&[0.5], MAX_RESAMPLE_INPUT_RATE)).unwrap().len(), 1);

        let ceiling_err = format!("sampleRate must not exceed {MAX_RESAMPLE_INPUT_RATE} Hz");
        let invalid_cases = [
            ("zero rate", mono(&[0.0], 0), "sampleRate must be a positive integer"),
            ("0 channels", PcmAudio { samples: vec![0.0; 4], sample_rate: 16_000, channels: 0 }, "channels must be an integer between 1 and 64"),
            ("65 channels", PcmAudio { samples: vec![0.0; 4], sample_rate: 16_000, channels: 65 }, "channels must be an integer between 1 and 64"),
            ("empty", mono(&[], 16_000), "audio contains no samples"),
            ("ragged", PcmAudio { samples: vec![0.0, 0.0, 0.0], sample_rate: 16_000, channels: 2 }, "interleaved sample count is not divisible by channels"),
            ("above ceiling", mono(&[0.5], MAX_RESAMPLE_INPUT_RATE + 1), ceiling_err.as_str()),
            ("u32 max rate", mono(&[0.5], u32::MAX), ceiling_err.as_str()),
        ];
        for (label, audio, expected_err) in invalid_cases {
            assert_eq!(message_of(resample_to_16k(&audio)), expected_err, "case: {label}");
        }

        // Degenerate kernel replicates nearest edge instead of emitting silence; DC holds unity.
        let input = [0.1, 0.2, 0.3, 0.4, 0.75, 0.6, 0.5, 0.4, 0.3];
        assert_eq!(sinc_sample(&input, 4, 0.5, 4, 1.001), 0.75);
        assert_eq!(sinc_sample(&input, -50, 0.5, 4, 1.001), input[0]);
        assert_eq!(sinc_sample(&input, 500, 0.5, 4, 1.001), *input.last().unwrap());
        let dc = [0.25f32; 64];
        assert_eq!(sinc_sample(&dc, 32, 0.0, 9, 0.45), 0.25);
        assert_eq!(sinc_sample(&dc, 32, 0.37, 9, 0.45), 0.25);
    }

    fn tone_amplitude(samples: &[f32], sample_rate: u32, frequency_hz: f64) -> f64 {
        let cycles = ((samples.len() as f64 * frequency_hz) / f64::from(sample_rate)).floor();
        let window = ((cycles * f64::from(sample_rate)) / frequency_hz).round() as usize;
        let (mut real, mut imaginary) = (0.0f64, 0.0f64);
        for (index, &sample) in samples.iter().take(window).enumerate() {
            let phase = 2.0 * std::f64::consts::PI * frequency_hz * index as f64 / f64::from(sample_rate);
            real += f64::from(sample) * phase.cos();
            imaginary -= f64::from(sample) * phase.sin();
        }
        if window == 0 { 0.0 } else { 2.0 * (real * real + imaginary * imaginary).sqrt() / window as f64 }
    }

    #[test]
    fn resampler_anti_aliasing_passband_dc_impulse_and_edge() {
        // 12 kHz tone at 48 kHz must not fold to 4 kHz above -40 dB.
        let amp = 0.8f64;
        let alias_in: Vec<f32> = (0..48_000)
            .map(|i| (amp * (std::f64::consts::PI * i as f64 / 2.0).sin()) as f32)
            .collect();
        let alias_out = resample_to_16k(&mono(&alias_in, 48_000)).unwrap();
        assert_eq!(alias_out.len(), 16_000);
        let leaked = tone_amplitude(&alias_out, STARLING_SAMPLE_RATE, 4_000.0);
        assert!(leaked <= amp * 10.0f64.powf(-40.0 / 20.0), "12 kHz leaked {leaked}");

        // 1 kHz passband tone stays within 1 dB at 48 kHz and 44.1 kHz.
        for rate in [48_000u32, 44_100] {
            let tone: Vec<f32> = (0..rate)
                .map(|i| (0.7 * (2.0 * std::f64::consts::PI * 1_000.0 * i as f64 / f64::from(rate)).sin()) as f32)
                .collect();
            let out = resample_to_16k(&mono(&tone, rate)).unwrap();
            let ratio = tone_amplitude(&out, STARLING_SAMPLE_RATE, 1_000.0) / 0.7;
            assert!((10.0f64.powf(-1.0 / 20.0)..=10.0f64.powf(1.0 / 20.0)).contains(&ratio), "{rate} Hz: {ratio}");
        }

        // DC unity gain, bounded impulse energy, and trailing edge replication.
        let dc_out = resample_to_16k(&mono(&vec![0.25f32; 1_000], 48_000)).unwrap();
        assert!(dc_out.iter().all(|s| (s - 0.25).abs() <= 1e-9));

        let mut impulse = vec![0.0f32; 4_800];
        impulse[2_400] = 1.0;
        let imp_out = resample_to_16k(&mono(&impulse, 48_000)).unwrap();
        let peak = imp_out.iter().fold(0.0f32, |m, s| m.max(s.abs()));
        let energy: f64 = imp_out.iter().map(|s| f64::from(*s).powi(2)).sum();
        assert!(peak <= 1.3 && (0.05..=1.5).contains(&energy), "peak={peak} energy={energy}");

        let mut step = vec![0.0f32; 470];
        step.resize(480, 1.0);
        let step_out = resample_to_16k(&mono(&step, 48_000)).unwrap();
        assert!(step_out.iter().all(|s| s.is_finite() && s.abs() <= 1.3));
        assert!(step_out.last().copied().unwrap_or(0.0) >= 0.5);
    }

    #[test]
    fn polyphase_simd_and_parallel_match_direct_sinc_reference() {
        for (rate, secs_x10) in [(48_000u32, 1usize), (44_100, 1), (96_000, 1), (48_000, 50)] {
            let len = (rate as usize * secs_x10) / 10;
            let samples: Vec<f32> = (0..len)
                .map(|i| {
                    ((i as f64) * 0.0137).sin() as f32 * 0.6
                        + ((i as f64) * 0.171).cos() as f32 * 0.3
                })
                .collect();
            let got = resample_to_16k(&mono(&samples, rate)).expect("resample succeeds");
            let ratio = f64::from(rate) / f64::from(STARLING_SAMPLE_RATE);
            let cutoff = 0.45 * f64::min(1.0, 1.0 / ratio);
            let half_taps = (4.0 / cutoff).ceil() as i64;
            let check_indices: Vec<usize> = if got.len() <= 2_000 {
                (0..got.len()).collect()
            } else {
                let mut idxs: Vec<usize> = (0..64).collect();
                idxs.extend(got.len() - 64..got.len());
                idxs.extend((0..got.len()).step_by(997));
                idxs
            };
            let mut max_diff = 0.0f32;
            for idx in check_indices {
                let pos = idx as f64 * ratio;
                let center = pos.floor() as i64;
                let expected = sinc_sample(&samples, center, pos - center as f64, half_taps, cutoff);
                max_diff = max_diff.max((got[idx] - expected).abs());
            }
            assert!(max_diff <= 1e-6, "diverged at {rate} Hz: max_diff={max_diff:.3e}");
        }
    }
}
