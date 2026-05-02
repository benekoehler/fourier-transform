//! # Fast Fourier Transform (FFT)
//!
//! The Fast Fourier Transform is an efficient algorithm for computing the Discrete Fourier Transform.
//! It reduces complexity from O(N²) to O(N log N), making frequency analysis practical for large signals.
//!
//! ## Why FFT?
//!
//! The DFT requires N² complex multiplications, which becomes prohibitively slow for large signals:
//! - N=1024: DFT ~1 million operations, FFT ~10 thousand (100x faster)
//! - N=4096: DFT ~16 million operations, FFT ~49 thousand (327x faster)
//! - N=1 million: DFT impossible, FFT runs in milliseconds
//!
//! ## Algorithm Overview
//!
//! The most common FFT algorithm is the **Cooley-Tukey** radix-2 decimation-in-time:
//!
//! **Core Idea:**
//! 1. Divide the DFT of length N into two DFTs of length N/2 (even and odd samples)
//! 2. Recursively apply the same splitting until reaching length 1
//! 3. Combine results using "butterfly" operations
//!
//! **Mathematical Decomposition:**
//! ```text
//! X[k] = Σ(n=0 to N-1) x[n] · e^(-i·2π·k·n/N)
//!
//! Split into even and odd indices:
//! X[k] = Σ(even) x[2m]·e^(-i·2π·k·2m/N) + Σ(odd) x[2m+1]·e^(-i·2π·k·(2m+1)/N)
//!      = DFT_even[k] + e^(-i·2π·k/N) · DFT_odd[k]
//! ```
//!
//! **Requirements:**
//! - Input length must be a power of 2 (N = 2^m)
//! - If not, zero-pad to next power of 2
//! - Alternative: Bluestein's algorithm for arbitrary lengths
//!
//! ## Complexity Analysis
//!
//! ```text
//! T(N) = 2·T(N/2) + O(N)
//!      = O(N log₂ N)
//! ```
//!
//! - **Multiplications:** N/2 · log₂(N)
//! - **Additions:** N · log₂(N)
//! - **Memory:** O(N) for in-place, O(N log N) for recursive
//!
//! ## Algorithms
//!
//! **Cooley-Tukey (Radix-2):**
//! - Most common implementation
//! - Requires N = 2^m
//! - Can be decimation-in-time (DIT) or decimation-in-frequency (DIF)
//!
//! **Split-Radix:**
//! - Fewer operations than radix-2
//! - More complex implementation
//!
//! **Bluestein's Algorithm:**
//! - Works for any length N
//! - Converts FFT to convolution
//! - Slower but more flexible
//!
//! **Mixed-Radix:**
//! - For N = p₁^a₁ · p₂^a₂ · ... (composite numbers)
//! - Factorize and combine smaller FFTs
//!
//! ## Applications
//!
//! **Audio Processing:**
//! - Real-time equalization
//! - Spectral analysis
//! - Pitch detection
//! - Audio compression (MP3, AAC)
//!
//! **Image Processing:**
//! - JPEG compression (uses DCT, similar to FFT)
//! - Image filtering
//! - Pattern matching
//!
//! **Communications:**
//! - OFDM modulation (WiFi, LTE, 5G)
//! - Channel estimation
//! - Radar signal processing
//!
//! **Scientific Computing:**
//! - Solving partial differential equations
//! - Polynomial multiplication (O(N log N) vs O(N²))
//! - Convolution (via frequency domain)
//!
//! ## Usage Guidelines
//!
//! **When to use FFT vs DFT:**
//! - N < 32: DFT may be faster (less overhead)
//! - N ≥ 32: Always use FFT
//! - N = power of 2: FFT is optimal
//! - N = prime number: Consider zero-padding or Bluestein
//!
//! **Zero-Padding Strategy:**
//! ```rust
//! let signal = Sequence::new(vec![/* 100 samples */]);
//! let padded = signal.zero_pad(128); // Next power of 2
//! let spectrum = fft(padded);
//! ```
//!
//! ## Example Usage
//!
//! ```rust
//! use fourier_transforms::core::sequence::Sequence;
//! use fourier_transforms::core::fft::fft;
//!
//! // Create a signal (length should be power of 2)
//! let signal = Sequence::new_sinusoidal(1024, 50.0, 1000.0);
//!
//! // Compute FFT - much faster than DFT!
//! let spectrum = fft(signal);
//!
//! // Process frequency content...
//! ```
//!
//! ## See Also
//!
//! - [`dft`](crate::core::dft) - Naive O(N²) implementation for comparison
//! - External crates: `rustfft`, `fftw3` for production use

use crate::core::{
    complex::Complex,
    sequence::{ComplexSequence, Sequence},
};

/// Computes the Fast Fourier Transform of a real-valued signal.

/// # Example
/// ```rust,no_run
/// let signal = Sequence::new_sinusoidal(1024, 10.0, 1024.0);
/// let spectrum = fft(signal); // TODO: Not yet implemented
/// ```
pub fn fft(signal: Sequence) -> ComplexSequence {
    // TODO: Implement Cooley-Tukey FFT algorithm

    let n = signal.len();

    if n == 0 {
        return ComplexSequence::new(vec![]);
    }

    if n == 1 {
        return signal.into();
    }

    // Check if n is a power of 2: powers of 2 have only one bit set,
    // so n & (n-1) equals 0 (e.g., 8=1000, 7=0111, 8&7=0000)
    if n & (n - 1) != 0 {
        panic!("Input length must be a power of 2 for FFT");
    }

    let (even_vec, odd_vec) =
        signal
            .into_iter()
            .enumerate()
            .fold((vec![], vec![]), |(mut even, mut odd), (i, value)| {
                if i % 2 == 0 {
                    even.push(value);
                } else {
                    odd.push(value);
                }

                (even, odd)
            });

    let even = Sequence::new(even_vec);
    let odd = Sequence::new(odd_vec);
    let fft_even = fft(even);
    let fft_odd = fft(odd);

    let mut result = vec![Complex::new(0.0, 0.0); n];

    for k in 0..n / 2 {
        let angle = -2.0 * std::f64::consts::PI * (k as f64) / (n as f64);
        let twiddle = Complex::from_polar(1.0, angle);

        let even_val = *fft_even.get(k).unwrap();
        let t = twiddle * *fft_odd.get(k).unwrap();

        result[k] = even_val + t; // First half: X[k]
        result[k + n / 2] = even_val - t; // Second half: X[k + N/2]
    }

    ComplexSequence::new(result)
}

pub fn ifft(signal: ComplexSequence) -> ComplexSequence {
    // TODO: Implement Cooley-Tukey iFFT algorithm
    // For now, this is a stub
    ComplexSequence::new(vec![])
}

#[cfg(test)]
mod test {
    use super::*;
    use crate::core::dft::dft;
    use crate::core::{complex::Complex, sequence::Sequence};
    use std::time::Instant;

    #[test]
    fn dft_vs_fft() {
        let signal = Sequence::new_sinusoidal(8, 1.0, 8.0);

        let spectrum_fft = fft(signal.clone());
        let spectrum_dft = dft(signal);

        assert!(
            spectrum_dft
                .into_iter()
                .zip(spectrum_fft.into_iter())
                .all(|(x, y)| {
                    println!("DFT: {x:?}, FFT: {y:?}");

                    x - y < Complex::new(1e-10, 1e-10)
                })
        )
    }

    #[test]
    fn performance_comparison() {
        // Test with different sizes to see the O(N²) vs O(N log N) difference
        let sizes = vec![64, 128, 256, 512, 1024];

        // println!("\n{'='*60}");
        println!("FFT vs DFT Performance Comparison");
        // println!("{'='*60}");
        println!(
            "{:<10} {:<15} {:<15} {:<10}",
            "Size", "DFT (ms)", "FFT (ms)", "Speedup"
        );
        // println!("{'-'*60}");

        for &size in &sizes {
            let signal = Sequence::new_random(size);

            // Time DFT
            let start = Instant::now();
            let _dft_result = dft(signal.clone());
            let dft_time = start.elapsed();

            // Time FFT
            let start = Instant::now();
            let _fft_result = fft(signal.clone());
            let fft_time = start.elapsed();

            let speedup = dft_time.as_secs_f64() / fft_time.as_secs_f64();

            println!(
                "{:<10} {:<15.4} {:<15.4} {:<10.2}x",
                size,
                dft_time.as_secs_f64() * 1000.0,
                fft_time.as_secs_f64() * 1000.0,
                speedup
            );

            // Verify correctness
            let dft_result = dft(signal.clone());
            let fft_result = fft(signal);

            assert!(
                dft_result
                    .into_iter()
                    .zip(fft_result.into_iter())
                    .all(|(x, y)| (x - y).magnitude() < 1e-8),
                "FFT and DFT results don't match for size {}",
                size
            );
        }

        // println!("{'='*60}\n");
    }
}
