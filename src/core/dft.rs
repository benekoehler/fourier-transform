//! # Discrete Fourier Transform (DFT)
//!
//! The Discrete Fourier Transform is a fundamental algorithm in digital signal processing
//! that converts discrete time-domain signals into their frequency-domain representation.
//!
//! ## What is the DFT?
//!
//! The DFT decomposes a sequence of values into components of different frequencies.
//! Think of it as finding the "recipe" of frequencies that make up a signal:
//! - A musical note is a mixture of a fundamental frequency and harmonics
//! - An image can be represented as a sum of spatial frequencies
//! - Any periodic signal can be broken down into sine and cosine waves
//!
//! ## Mathematical Foundation
//!
//! **Forward Transform (DFT):**
//! ```text
//! X\[k\] = Σ(n=0 to N-1) x\[n\] · e^(-i·2π·k·n/N)
//! ```
//!
//! **Inverse Transform (IDFT):**
//! ```text
//! x\[n\] = (1/N) · Σ(k=0 to N-1) X\[k\] · e^(i·2π·k·n/N)
//! ```
//!
//! Where:
//! - `x\[n\]` is the input signal in the **time domain** (n = 0, 1, ..., N-1)
//! - `X\[k\]` is the output in the **frequency domain** (k = 0, 1, ..., N-1)
//! - `k` is the **frequency bin index** (which frequency we're measuring)
//! - `N` is the **number of samples**
//! - `e^(-i·2π·k·n/N)` is a **complex sinusoid** at frequency k
//!
//! ## Key Properties
//!
//! **1. Linearity:**
//! ```text
//! DFT(a·x + b·y) = a·DFT(x) + b·DFT(y)
//! ```
//! The DFT of a sum is the sum of DFTs. Superposition applies!
//!
//! **2. Parseval's Theorem (Energy Conservation):**
//! ```text
//! Σ|x\[n\]|² = (1/N)·Σ|X\[k\]|²
//! ```
//! Total energy is preserved between time and frequency domains.
//!
//! **3. Conjugate Symmetry (for real signals):**
//! ```text
//! X\[N-k\] = conjugate(X\[k\])
//! ```
//! The frequency spectrum of real signals is symmetric. Only need to store half!
//!
//! **4. Convolution Theorem:**
//! ```text
//! DFT(x ⊛ h) = DFT(x) · DFT(h)
//! ```
//! Convolution in time domain = multiplication in frequency domain.
//! This is why FFT-based convolution is fast!
//!
//! **5. Circular vs Linear Convolution:**
//! - DFT assumes signals are **periodic** (they repeat)
//! - To get linear convolution via DFT, zero-pad to length N+M-1
//!
//! ## Understanding the Output
//!
//! For a real signal of length N, the DFT produces N complex numbers:
//! - `X\[0\]`: **DC component** (average value, zero frequency)
//! - `X\[1\]` to `X\[N/2\]`: **Positive frequencies** (actual frequency content)
//! - `X\[N/2+1\]` to `X\[N-1\]`: **Negative frequencies** (mirror of positive, due to symmetry)
//!
//! The frequency of bin k is: `f_k = k · (sample_rate / N)` Hz
//!
//! ## Complexity
//!
//! - **This implementation**: O(N²) - naive algorithm, good for learning
//! - **FFT (Fast Fourier Transform)**: O(N log N) - production use
//!
//! For N=1024:
//! - DFT: ~1 million operations
//! - FFT: ~10 thousand operations (100x faster!)
//!
//! ## Applications
//!
//! - **Audio processing**: Equalization, pitch detection, compression (MP3)
//! - **Image processing**: JPEG compression, filtering, pattern recognition
//! - **Communications**: Modulation (OFDM in WiFi/LTE), channel analysis
//! - **Scientific computing**: Solving PDEs, spectral analysis
//! - **Data compression**: Transform coding, feature extraction
//!
//! ## Example Usage
//!
//! ```rust
//! use fourier_transforms::core::sequence::Sequence;
//! use fourier_transforms::core::dft::{dft, idft};
//!
//! // Create a signal with two frequency components
//! let sample_rate = 100.0; // Hz
//! let signal = Sequence::new_sinusoidal(100, 5.0, sample_rate); // 5 Hz sine wave
//!
//! // Transform to frequency domain
//! let spectrum = dft(signal.clone());
//!
//! // The spectrum now shows energy at bin 5 (and bin 95 due to symmetry)
//! // Because: bin_5 = 5 Hz = 5 * (100 Hz / 100 samples)
//!
//! // Transform back to time domain
//! let reconstructed = idft(spectrum);
//! // reconstructed ≈ signal (within numerical precision)
//! ```
//!
//! ## See Also
//!
//! - **FFT**: Much faster O(N log N) algorithm (Cooley-Tukey, split-radix)
//! - **STFT**: Short-Time Fourier Transform (for time-varying signals)
//! - **Wavelets**: Alternative time-frequency representation
//! - **DCT**: Discrete Cosine Transform (used in JPEG)

use crate::core::{
    complex::Complex,
    sequence::{ComplexSequence, Sequence},
};

/// Computes the Discrete Fourier Transform (DFT) of a real-valued signal.
///
/// The DFT converts a time-domain signal into its frequency-domain representation,
/// revealing which frequencies are present in the signal and their amplitudes.
///
/// # Formula
/// X\[k\] = Σ(n=0 to N-1) x\[n\] * e^(-i*2π*k*n/N)
///
/// where:
/// - x\[n\] is the input signal (time domain)
/// - X\[k\] is the output (frequency domain)
/// - k is the frequency bin index (0 to N-1)
/// - N is the signal length
///
/// # Complexity
/// O(N²) - This is the naive implementation. Use FFT for O(N log N) performance.
///
/// # Example
/// ```
/// let signal = Sequence::new(vec![1.0, 2.0, 3.0, 4.0]);
/// let spectrum = dft(signal);
/// ```
pub fn dft(signal: Sequence) -> ComplexSequence {
    let N = signal.len() as f64;
    let X = (0..signal.len())
        .map(|k| {
            let sum = signal
                .clone()
                .into_iter()
                .enumerate()
                .map(|(n, x_n)| {
                    let angle = -2.0 * std::f64::consts::PI * (k as f64) * (n as f64) / N;
                    let twiddle = Complex::from_polar(1.0, angle);
                    twiddle * x_n
                })
                .fold(Complex::new(0.0, 0.0), |acc, val| acc + val);

            sum
        })
        .collect::<Vec<Complex>>();

    ComplexSequence::new(X)
}

/// Computes the Inverse Discrete Fourier Transform (IDFT).
///
/// The IDFT converts a frequency-domain representation back into the time domain,
/// reconstructing the original signal from its frequency components.
///
/// # Formula
/// x\[n\] = (1/N) * Σ(k=0 to N-1) X\[k\] * e^(i*2π*k*n/N)
///
/// where:
/// - X\[k\] is the input (frequency domain)
/// - x\[n\] is the output (time domain)
/// - k is the frequency bin index
/// - N is the signal length
///
/// # Scaling Convention
/// This implementation divides by N in the inverse transform only.
/// This ensures that `idft(dft(signal))` reconstructs the original signal.
///
/// # Example
/// ```
/// let spectrum = dft(signal);
/// let reconstructed = idft(spectrum);
/// ```
pub fn idft(signal: ComplexSequence) -> ComplexSequence {
    let N = signal.len() as f64;

    let x = (0..signal.len())
        .map(|k| {
            let sum = signal
                .clone()
                .into_iter()
                .enumerate()
                .map(|(n, x_n)| {
                    let angle = 2.0 * std::f64::consts::PI * (k as f64) * (n as f64) / N;
                    let twiddle = Complex::from_polar(1.0, angle);
                    twiddle * x_n
                })
                .fold(Complex::new(0.0, 0.0), |acc, val| acc + val);

            sum / N
        })
        .collect::<Vec<Complex>>();

    ComplexSequence::new(x)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn dft_idft_roundtrip() {
        let signal = Sequence::new(vec![1.0, 2.0, 3.0, 4.0]);
        let transformed = dft(signal.clone());
        let reconstructed = idft(transformed);

        let original: ComplexSequence = signal.into();

        for i in 0..original.len() {
            let recovered = *reconstructed.get(i).unwrap();
            assert!((original.get(i).unwrap().real - recovered.real).abs() < 1e-10);
            assert!((original.get(i).unwrap().imaginary - recovered.imaginary).abs() < 1e-10);
        }
    }

    #[test]
    fn dft_linearity() {
        let x = Sequence::new(vec![1.0, 2.0, 3.0, 4.0]);
        let y = Sequence::new(vec![2.0, 1.0, 4.0, 3.0]);

        let a = 2.0;
        let b = 3.0;

        // DFT(a*x + b*y)
        let left = dft(a * x.clone() + b * y.clone());

        // a*DFT(x) + b*DFT(y)
        let right = a * dft(x) + b * dft(y);

        assert!(
            left.into_iter()
                .zip(right.into_iter())
                .all(|(x, y)| { x - y < Complex::new(1e-10, 1e-10) })
        )
    }

    #[test]
    fn parsevals_theorem() {
        // Total energy in time domain equals total energy in frequency domain:
        // Σ|x[n]|² = (1/N)·Σ|X[k]|²
        let signal = Sequence::new(vec![1.0, 2.0, 3.0, 4.0]);
        let transformed = dft(signal.clone());

        let time_domain_energy: f64 = signal.clone().into_iter().map(|x| x.powi(2)).sum();

        let frequency_domain_energy: f64 = transformed
            .into_iter()
            .map(|X_k| X_k.magnitude().powi(2) / (signal.len() as f64))
            .sum();

        assert!((time_domain_energy - frequency_domain_energy).abs() < 1e-10);
    }

    #[test]
    fn conjugate_symmetry() {
        // For real-valued signals, DFT exhibits conjugate symmetry:
        // X[N-k] = conjugate(X[k])
        let signal = Sequence::new(vec![1.0, 2.0, 3.0, 4.0]);
        let transformed = dft(signal);

        let N = transformed.len();
        for k in 1..N / 2 {
            let X_k = transformed.get(k).unwrap();
            let X_Nk = transformed.get(N - k).unwrap();

            assert!((X_k.real - X_Nk.real).abs() < 1e-10);
            assert!((X_k.imaginary + X_Nk.imaginary).abs() < 1e-10);
        }
    }

    #[test]
    fn convolution_theorem() {
        // DFT of convolution equals pointwise multiplication in frequency domain
        // Both sequences must be zero-padded to length N+M-1 for the theorem to hold
        let x = Sequence::new(vec![1.0, 2.0, 3.0]);
        let y = Sequence::new(vec![0.0, 1.0, 0.5]);

        // Calculate required padding length for linear convolution
        let padded_len = x.len() + y.len() - 1; // = 5

        // Zero-pad both sequences to the same length
        let x_padded = x.zero_pad(padded_len);
        let y_padded = y.zero_pad(padded_len);

        // Convolution in time domain
        let conv_time = Sequence::convolve(&x, &y);
        let dft_conv_time = dft(conv_time);

        // Pointwise multiplication in frequency domain (with padded sequences)
        let dft_x = dft(x_padded);
        let dft_y = dft(y_padded);
        let dft_pointwise = dft_x * dft_y;

        // Now both should have the same length and match
        assert_eq!(dft_conv_time.len(), dft_pointwise.len());

        for i in 0..dft_conv_time.len() {
            let left = dft_conv_time.get(i).unwrap();
            let right = dft_pointwise.get(i).unwrap();
            assert!(
                (left.real - right.real).abs() < 1e-10,
                "Real part mismatch at index {}: {} vs {}",
                i,
                left.real,
                right.real
            );
            assert!(
                (left.imaginary - right.imaginary).abs() < 1e-10,
                "Imaginary part mismatch at index {}: {} vs {}",
                i,
                left.imaginary,
                right.imaginary
            );
        }
    }

    #[test]
    fn dc_component() {
        // The DC component (k=0) of the DFT should equal the sum of the time-domain signal
        let signal = Sequence::new(vec![1.0, 2.0, 3.0, 4.0]);
        let transformed = dft(signal.clone());

        let dc_component = transformed.get(0).unwrap();
        let expected_dc = signal.into_iter().sum::<f64>();

        assert!((dc_component.real - expected_dc).abs() < 1e-10);
        assert!(dc_component.imaginary.abs() < 1e-10);

        let sine_wave = Sequence::new_sinusoidal(8, 1.0, 8.0);
        let dft_sine_wave = dft(sine_wave.clone());
        let dc_component_sine = dft_sine_wave.get(0).unwrap();
        assert!(
            dc_component_sine < &Complex::new(1e-10, 1e-10),
            "DC Component of sine wave is not zero"
        );
        let expected_dc_2 = sine_wave.into_iter().sum::<f64>();
        assert!((dc_component_sine.real - expected_dc_2).abs() < 1e-10);
        assert!(dc_component_sine.imaginary.abs() < 1e-10);
    }
}
