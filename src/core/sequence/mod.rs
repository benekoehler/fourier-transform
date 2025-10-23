//! # Sequences - Discrete-Time Signals
//!
//! This module provides types and operations for working with discrete-time signals,
//! the fundamental building blocks of digital signal processing.
//!
//! ## What is a Sequence?
//!
//! A sequence is an ordered collection of samples taken at discrete time intervals.
//! In digital signal processing, we work with sequences instead of continuous signals
//! because computers can only store and process discrete values.
//!
//! **Real Sequences (`Sequence`):**
//! - Represent real-valued signals: x\[n\] ∈ ℝ
//! - Examples: audio samples, sensor readings, stock prices
//! - Common in time-domain analysis
//!
//! **Complex Sequences (`ComplexSequence`):**
//! - Represent complex-valued signals: x\[n\] ∈ ℂ
//! - Examples: DFT output, quadrature signals, frequency-domain data
//! - Essential for frequency analysis
//!
//! ## Sampling and Discrete Time
//!
//! When we sample a continuous signal at regular intervals:
//! ```text
//! x\[n\] = x_continuous(n · T)
//! ```
//! where:
//! - `n` is the sample index (0, 1, 2, ...)
//! - `T` is the sampling period (seconds between samples)
//! - `f_s = 1/T` is the sampling rate (samples per second, Hz)
//!
//! **Nyquist Theorem:** To avoid aliasing, sample at least twice the highest frequency:
//! ```text
//! f_s ≥ 2 · f_max
//! ```
//!
//! ## Signal Types
//!
//! **Impulse (Delta Function):**
//! ```text
//! δ\[n\] = { 1 if n=0, 0 otherwise }
//! ```
//! The identity element for convolution.
//!
//! **Sinusoid:**
//! ```text
//! x\[n\] = A · sin(2π · f · n/f_s + φ)
//! ```
//! - A: amplitude
//! - f: frequency (Hz)
//! - φ: phase offset
//!
//! **Complex Exponential:**
//! ```text
//! x\[n\] = A · e^(i·2π·f·n/f_s) = A · (cos(2π·f·n/f_s) + i·sin(2π·f·n/f_s))
//! ```
//! Fundamental in Fourier analysis - represents a pure frequency.
//!
//! ## Operations
//!
//! **Pointwise Operations:**
//! - Addition: `(x + y)\[n\] = x\[n\] + y\[n\]`
//! - Multiplication: `(x · y)\[n\] = x\[n\] · y\[n\]` (elementwise, not dot product!)
//! - Scalar: `(a · x)\[n\] = a · x\[n\]`
//!
//! **Convolution:**
//! ```text
//! (x ⊛ h)\[n\] = Σ_k x\[k\] · h\[n-k\]
//! ```
//! - Models systems: output = input ⊛ impulse_response
//! - Filtering, blurring, echo effects
//! - Output length: N + M - 1
//!
//! **Zero-Padding:**
//! - Extends sequence with zeros
//! - Useful for:
//!   - FFT (prefer power-of-2 lengths)
//!   - Linear convolution via DFT
//!   - Frequency interpolation
//!
//! ## Example Usage
//!
//! ```rust
//! use fourier_transforms::core::sequence::Sequence;
//!
//! // Create a 440 Hz tone (musical note A4) sampled at 44.1 kHz
//! let sample_rate = 44100.0;
//! let duration_samples = 44100; // 1 second
//! let signal = Sequence::new_sinusoidal(duration_samples, 440.0, sample_rate);
//!
//! // Apply a simple averaging filter (smoothing)
//! let filter = Sequence::new(vec![0.25, 0.5, 0.25]);
//! let smoothed = signal.convolve(&filter);
//!
//! // Combine signals (mixing)
//! let signal2 = Sequence::new_sinusoidal(duration_samples, 880.0, sample_rate);
//! let mixed = signal + signal2;
//!
//! // Scale amplitude
//! let quieter = mixed * 0.5;
//! ```
//!
//! ## Conversions
//!
//! - `Sequence → ComplexSequence`: Real part = original, imaginary part = 0
//! - `ComplexSequence → Sequence`: Extracts real part only (discards imaginary)
//!
//! This is useful for:
//! - Preparing real signals for DFT
//! - Extracting magnitude/phase after IDFT
//!
//! ## Performance Considerations
//!
//! - All operations use `Vec<f64>` or `Vec<Complex>` internally
//! - Cloning is explicit (no implicit copies)
//! - Iterators provided for efficient traversal
//! - Convolution is O(N·M) - use FFT-based for large signals

use crate::core::complex::Complex;

mod arithmetic;
mod conversion;

/// A sequence of real-valued samples.
///
/// This represents discrete-time signals with real number values,
/// commonly used in digital signal processing before transformation
/// to the frequency domain.
#[derive(Debug, Clone, PartialEq, PartialOrd)]
pub struct Sequence {
    data: Vec<f64>,
}

/// A sequence of complex-valued samples.
///
/// This represents discrete-time signals with complex number values,
/// often used to represent signals in the frequency domain after
/// Fourier transformation, or complex exponentials in the time domain.
#[derive(Debug, Clone)]
pub struct ComplexSequence {
    data: Vec<Complex>,
}

impl ComplexSequence {
    /// Creates a new complex sequence from a vector of complex numbers.
    ///
    /// # Arguments
    ///
    /// * `data` - A vector of complex values representing the sequence samples
    ///
    /// # Example
    ///
    /// ```
    /// let data = vec![Complex::new(1.0, 0.0), Complex::new(0.0, 1.0)];
    /// let seq = ComplexSequence::new(data);
    /// ```
    pub fn new(data: Vec<Complex>) -> Self {
        ComplexSequence { data }
    }

    /// Creates a complex sequence with random values.
    ///
    /// Both real and imaginary parts are generated randomly in the range [0.0, 1.0).
    /// Useful for testing and generating noise signals.
    ///
    /// # Arguments
    ///
    /// * `len` - The number of samples in the sequence
    ///
    /// # Example
    ///
    /// ```
    /// let random_seq = ComplexSequence::new_random(100);
    /// ```
    pub fn new_random(len: i64) -> Self {
        let data: Vec<Complex> = (0..len)
            .map(|_| Complex::new(rand::random::<f64>(), rand::random::<f64>()))
            .collect();
        ComplexSequence { data }
    }

    /// Creates a complex sinusoid (complex exponential): e^(i·2π·f·t)
    ///
    /// Generates a pure frequency component where:
    /// - Real part: cos(2π·f·t)
    /// - Imaginary part: sin(2π·f·t)
    ///
    /// Complex sinusoids are fundamental in signal processing as they represent
    /// a single positive frequency, unlike real sinusoids which contain both
    /// positive and negative frequency components.
    ///
    /// # Arguments
    ///
    /// * `len` - Number of samples to generate
    /// * `frequency` - Frequency in Hz of the sinusoid
    /// * `sample_rate` - Sampling rate in Hz (samples per second)
    ///
    /// # Example
    ///
    /// ```
    /// // Generate a 5 Hz complex sinusoid sampled at 100 Hz
    /// let signal = ComplexSequence::new_sinusoidal(100, 5.0, 100.0);
    /// // The signal traces a circle in the complex plane
    /// ```
    ///
    /// # Note
    ///
    /// The frequency should be less than the Nyquist frequency (sample_rate / 2)
    /// to avoid aliasing.
    pub fn new_sinusoidal(len: usize, frequency: f64, sample_rate: f64) -> Self {
        let data: Vec<Complex> = (0..len)
            .map(|n| {
                let t = n as f64 / sample_rate;
                let angle = 2.0 * std::f64::consts::PI * frequency * t;
                Complex::new(angle.cos(), angle.sin())
            })
            .collect();
        ComplexSequence { data }
    }

    pub fn len(&self) -> usize {
        self.data.len()
    }

    pub fn get(&self, index: usize) -> Option<&Complex> {
        self.data.get(index)
    }

    pub fn is_empty(&self) -> bool {
        self.data.is_empty()
    }
}

impl Sequence {
    /// Creates a new real-valued sequence from a vector of floats.
    ///
    /// # Arguments
    ///
    /// * `data` - A vector of real values representing the sequence samples
    ///
    /// # Example
    ///
    /// ```
    /// let data = vec![1.0, 2.0, 3.0, 4.0];
    /// let seq = Sequence::new(data);
    /// ```
    pub fn new(data: Vec<f64>) -> Self {
        Sequence { data }
    }

    /// Creates a real-valued sequence with random values.
    ///
    /// Values are uniformly distributed in the range [0.0, 1.0).
    /// Useful for testing, generating noise, or Monte Carlo simulations.
    ///
    /// # Arguments
    ///
    /// * `len` - The number of samples in the sequence
    ///
    /// # Example
    ///
    /// ```
    /// let random_seq = Sequence::new_random(1000);
    /// ```
    pub fn new_random(len: i64) -> Self {
        let data: Vec<f64> = (0..len).map(|_| rand::random::<f64>()).collect();
        Sequence { data }
    }

    /// Creates a real sinusoidal signal: sin(2π·f·t)
    ///
    /// Generates a pure sine wave at the specified frequency. This is a
    /// real-valued signal that, in the frequency domain, will have energy
    /// at both positive and negative frequencies (±f).
    ///
    /// # Arguments
    ///
    /// * `len` - Number of samples to generate
    /// * `frequency` - Frequency in Hz of the sine wave
    /// * `sample_rate` - Sampling rate in Hz (samples per second)
    ///
    /// # Example
    ///
    /// ```
    /// // Generate a 440 Hz sine wave (A4 musical note) sampled at 44.1 kHz
    /// let signal = Sequence::new_sinusoidal(44100, 440.0, 44100.0);
    /// // This creates one second of audio data
    /// ```
    ///
    /// # Note
    ///
    /// The frequency should be less than the Nyquist frequency (sample_rate / 2)
    /// to avoid aliasing. The signal starts at phase 0 (sin(0) = 0).

    pub fn new_sinusoidal(len: usize, frequency: f64, sample_rate: f64) -> Self {
        let data: Vec<f64> = (0..len)
            .map(|n| {
                let t = n as f64 / sample_rate;
                (2.0 * std::f64::consts::PI * frequency * t).sin()
            })
            .collect();
        Sequence { data }
    }

    pub fn len(&self) -> usize {
        self.data.len()
    }

    pub fn get(&self, index: usize) -> Option<&f64> {
        self.data.get(index)
    }

    pub fn is_empty(&self) -> bool {
        self.data.is_empty()
    }

    /// Zero-pads the sequence to a specified length.
    ///
    /// If the target length is less than or equal to the current length,
    /// returns a clone of the sequence. Otherwise, appends zeros to reach
    /// the target length.
    ///
    /// # Arguments
    ///
    /// * `target_len` - The desired length after padding
    ///
    /// # Example
    ///
    /// ```
    /// let seq = Sequence::new(vec![1.0, 2.0, 3.0]);
    /// let padded = seq.zero_pad(5);
    /// // padded is [1.0, 2.0, 3.0, 0.0, 0.0]
    /// ```
    pub fn zero_pad(&self, target_len: usize) -> Self {
        if target_len <= self.len() {
            return self.clone();
        }

        let mut padded_data = self.data.clone();
        padded_data.resize(target_len, 0.0);
        Sequence::new(padded_data)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    // ===== Sequence (Real) Tests =====

    #[test]
    fn sequence_new_creates_correct_length() {
        let data = vec![1.0, 2.0, 3.0, 4.0, 5.0];
        let sequence = Sequence::new(data.clone());
        assert_eq!(sequence.len(), 5);
        assert_eq!(sequence.get(0), Some(&1.0));
        assert_eq!(sequence.get(4), Some(&5.0));
    }

    #[test]
    fn random_sequence() {
        let sequence = Sequence::new_random(10);
        assert_eq!(sequence.len(), 10);

        // Check all values are in range [0.0, 1.0)
        for i in 0..sequence.len() {
            let val = sequence.get(i).unwrap();
            assert!(
                *val >= 0.0 && *val < 1.0,
                "Value {} not in range [0, 1)",
                val
            );
        }
    }

    #[test]
    fn random_sequence_produces_different_values() {
        let seq1 = Sequence::new_random(100);
        let seq2 = Sequence::new_random(100);

        // Statistically, they should differ (probability of being identical is ~0)
        let mut differs = false;
        for i in 0..100 {
            if seq1.get(i) != seq2.get(i) {
                differs = true;
                break;
            }
        }
        assert!(differs, "Two random sequences should be different");
    }

    #[test]
    fn sinusoidal_sequence() {
        // Test standard sine function at key points
        // 1 Hz signal, 8 samples/second = one complete cycle in 8 samples
        let sequence = Sequence::new_sinusoidal(8, 1.0, 8.0);
        assert_eq!(sequence.len(), 8);

        // t=0: sin(0) = 0
        assert!(sequence.get(0).unwrap().abs() < 1e-10);
        // t=0.25s: sin(π/2) = 1
        assert!((sequence.get(2).unwrap() - 1.0).abs() < 1e-10);
        // t=0.5s: sin(π) = 0
        assert!(sequence.get(4).unwrap().abs() < 1e-10);
        // t=0.75s: sin(3π/2) = -1
        assert!((sequence.get(6).unwrap() + 1.0).abs() < 1e-10);
    }

    #[test]
    fn sinusoidal_sequence_amplitude() {
        // Check that all values are within [-1, 1]
        let sequence = Sequence::new_sinusoidal(100, 5.0, 100.0);

        for i in 0..sequence.len() {
            let val = sequence.get(i).unwrap();
            assert!(
                *val >= -1.0 && *val <= 1.0,
                "Sine value {} out of range",
                val
            );
        }
    }

    #[test]
    fn sinusoidal_sequence_zero_frequency() {
        // Zero frequency should produce constant zero
        let sequence = Sequence::new_sinusoidal(10, 0.0, 10.0);

        for i in 0..sequence.len() {
            assert!(sequence.get(i).unwrap().abs() < 1e-10);
        }
    }

    // ===== ComplexSequence Tests =====

    #[test]
    fn complex_sequence_new_creates_correct_length() {
        let data = vec![
            Complex::new(1.0, 0.0),
            Complex::new(0.0, 1.0),
            Complex::new(-1.0, 0.0),
        ];
        let sequence = ComplexSequence::new(data);
        assert_eq!(sequence.len(), 3);
    }

    #[test]
    fn complex_random_sequence() {
        let sequence = ComplexSequence::new_random(10);
        assert_eq!(sequence.len(), 10);

        // Check all values have real and imaginary parts in [0.0, 1.0)
        for i in 0..sequence.len() {
            let val = sequence.get(i).unwrap();
            assert!(val.imaginary >= 0.0 && val.imaginary < 1.0);
        }
    }

    #[test]
    fn complex_sinusoidal_unit_circle() {
        // Complex exponential should trace a unit circle (magnitude = 1)
        let sequence = ComplexSequence::new_sinusoidal(100, 5.0, 100.0);

        for i in 0..sequence.len() {
            let val = sequence.get(i).unwrap();
            let magnitude = (val.real * val.real + val.imaginary * val.imaginary).sqrt();
            assert!(
                (magnitude - 1.0).abs() < 1e-10,
                "Magnitude {} should be 1.0 at sample {}",
                magnitude,
                i
            );
        }
    }

    #[test]
    fn complex_sinusoidal_key_points() {
        // Test e^(i*2π*f*t) at key angles
        // 1 Hz signal, 4 samples/second = one cycle in 4 samples
        let sequence = ComplexSequence::new_sinusoidal(4, 1.0, 4.0);

        // t=0: e^(i*0) = 1 + 0i
        let v0 = sequence.get(0).unwrap();
        assert!((v0.real - 1.0).abs() < 1e-10);
        assert!(v0.imaginary.abs() < 1e-10);

        // t=0.25s: e^(i*π/2) = 0 + 1i
        let v1 = sequence.get(1).unwrap();
        assert!(v1.real.abs() < 1e-10);
        assert!((v1.imaginary - 1.0).abs() < 1e-10);

        // t=0.5s: e^(i*π) = -1 + 0i
        let v2 = sequence.get(2).unwrap();
        assert!((v2.real + 1.0).abs() < 1e-10);
        assert!(v2.imaginary.abs() < 1e-10);

        // t=0.75s: e^(i*3π/2) = 0 - 1i
        let v3 = sequence.get(3).unwrap();
        assert!(v3.real.abs() < 1e-10);
        assert!((v3.imaginary + 1.0).abs() < 1e-10);
    }

    #[test]
    fn complex_sinusoidal_euler_formula() {
        // Verify that real part is cosine and imaginary part is sine
        let sequence = ComplexSequence::new_sinusoidal(16, 2.0, 16.0);

        for i in 0..sequence.len() {
            let val = sequence.get(i).unwrap();
            let t = i as f64 / 16.0;
            let angle = 2.0 * std::f64::consts::PI * 2.0 * t;

            let expected_real = angle.cos();
            let expected_imag = angle.sin();

            assert!(
                (val.real - expected_real).abs() < 1e-10,
                "Real part mismatch at sample {}",
                i
            );
            assert!(
                (val.imaginary - expected_imag).abs() < 1e-10,
                "Imaginary part mismatch at sample {}",
                i
            );
        }
    }

    #[test]
    fn zero_pad_extends_sequence() {
        let seq = Sequence::new(vec![1.0, 2.0, 3.0]);
        let padded = seq.zero_pad(5);

        assert_eq!(padded.len(), 5);
        assert_eq!(padded.get(0), Some(&1.0));
        assert_eq!(padded.get(1), Some(&2.0));
        assert_eq!(padded.get(2), Some(&3.0));
        assert_eq!(padded.get(3), Some(&0.0));
        assert_eq!(padded.get(4), Some(&0.0));
    }

    #[test]
    fn zero_pad_no_change_when_already_long_enough() {
        let seq = Sequence::new(vec![1.0, 2.0, 3.0]);
        let padded = seq.zero_pad(2);

        assert_eq!(padded.len(), 3);
        assert_eq!(padded.get(0), Some(&1.0));
        assert_eq!(padded.get(1), Some(&2.0));
        assert_eq!(padded.get(2), Some(&3.0));
    }

    #[test]
    fn zero_pad_exact_length() {
        let seq = Sequence::new(vec![1.0, 2.0, 3.0]);
        let padded = seq.zero_pad(3);

        assert_eq!(padded.len(), 3);
        assert_eq!(padded.get(0), Some(&1.0));
        assert_eq!(padded.get(1), Some(&2.0));
        assert_eq!(padded.get(2), Some(&3.0));
    }
}
