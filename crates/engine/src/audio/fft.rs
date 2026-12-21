//! Pure-Rust radix-2 Cooley-Tukey FFT in `f64` matching `cpp/parakeet/fft.hpp`.

use std::f64::consts::PI;

/// Complex number `(re, im)` for FFT scratch buffers.
#[derive(Debug, Clone, Copy, Default)]
pub struct C64 {
    pub re: f64,
    pub im: f64,
}

impl C64 {
    #[inline]
    pub const fn new(re: f64, im: f64) -> Self {
        Self { re, im }
    }
}

/// Reusable radix-2 FFT plan with precomputed bit-reversal and twiddle factors.
#[derive(Debug, Clone)]
pub struct FftPlan {
    n: usize,
    bit_rev: Vec<usize>,
    twiddles: Vec<(f64, f64)>,
}

impl FftPlan {
    /// Builds an FFT plan for a power-of-two length `n`.
    pub fn new(n: usize) -> Self {
        assert!(
            n.is_power_of_two() && n >= 2,
            "FFT size must be power of two >= 2"
        );
        let log_n = n.trailing_zeros() as usize;
        let mut bit_rev = vec![0usize; n];
        for (i, slot) in bit_rev.iter_mut().enumerate() {
            let mut x = i;
            let mut r = 0usize;
            for _ in 0..log_n {
                r = (r << 1) | (x & 1);
                x >>= 1;
            }
            *slot = r;
        }
        // Store twiddles per butterfly stage (total n - 1 entries).
        let mut twiddles = Vec::with_capacity(n);
        let mut len = 2usize;
        while len <= n {
            let half = len / 2;
            let ang = -2.0 * PI / (len as f64);
            for k in 0..half {
                let theta = ang * (k as f64);
                twiddles.push((theta.cos(), theta.sin()));
            }
            len <<= 1;
        }
        Self {
            n,
            bit_rev,
            twiddles,
        }
    }

    pub fn len(&self) -> usize {
        self.n
    }

    pub fn is_empty(&self) -> bool {
        self.n == 0
    }

    /// Computes in-place forward complex FFT on `buf` (length must equal `self.n`).
    pub fn forward(&self, buf: &mut [C64]) {
        let n = self.n;
        debug_assert_eq!(buf.len(), n);
        for i in 0..n {
            let j = self.bit_rev[i];
            if i < j {
                buf.swap(i, j);
            }
        }
        let mut len = 2usize;
        let mut tw_off = 0usize;
        while len <= n {
            let half = len / 2;
            let tw = &self.twiddles[tw_off..tw_off + half];
            tw_off += half;
            for base in (0..n).step_by(len) {
                for k in 0..half {
                    let (wr, wi) = tw[k];
                    let u = buf[base + k];
                    let v = buf[base + k + half];
                    let tr = wr * v.re - wi * v.im;
                    let ti = wr * v.im + wi * v.re;
                    buf[base + k] = C64::new(u.re + tr, u.im + ti);
                    buf[base + k + half] = C64::new(u.re - tr, u.im - ti);
                }
            }
            len <<= 1;
        }
    }
}
