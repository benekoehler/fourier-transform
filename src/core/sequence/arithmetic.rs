//! # Sequence Arithmetic and Convolution
//!
//! This module implements arithmetic operations and convolution for sequences,
//! enabling fundamental signal processing operations.
//!
//! ## Arithmetic Operations
//!
//! All operations are **elementwise** (pointwise), not matrix operations:
//!
//! **Addition:**
//! ```text
//! (x + y)\[n\] = x\[n\] + y\[n\]
//! ```
//! Combines signals, mixes audio, or adds noise.
//!
//! **Multiplication:**
//! ```text
//! (x · y)\[n\] = x\[n\] · y\[n\]
//! ```
//! **Warning:** This is elementwise multiplication, NOT dot product!
//! - Used for: windowing, modulation, masking
//! - Different from convolution or matrix multiplication
//!
//! **Scalar Operations:**
//! ```text
//! (a + x)\[n\] = a + x\[n\]  (DC offset)
//! (a · x)\[n\] = a · x\[n\]  (amplitude scaling)
//! ```
//!
//! ## Convolution
//!
//! Convolution is one of the most important operations in signal processing.
//!
//! **Definition:**
//! ```text
//! (x ⊛ h)\[n\] = Σ(k=0 to M-1) x\[n-k\] · h\[k\]
//! ```
//!
//! **What it does:**
//! - Models linear time-invariant (LTI) systems
//! - Output of system = input ⊛ impulse response
//! - "Slides" one sequence over another, multiplying and summing
//!
//! **Properties:**
//! - **Commutative:** x ⊛ h = h ⊛ x
//! - **Associative:** (x ⊛ h₁) ⊛ h₂ = x ⊛ (h₁ ⊛ h₂)
//! - **Distributive:** x ⊛ (h₁ + h₂) = x ⊛ h₁ + x ⊛ h₂
//! - **Identity:** x ⊛ δ = x (where δ is the impulse)
//! - **Output length:** N + M - 1 (full convolution)
//!
//! **Applications:**
//!
//! 1. **Filtering:**
//!    - Low-pass: smoothing, noise reduction
//!    - High-pass: edge detection, sharpening
//!    - Band-pass: isolate frequency ranges
//!
//! 2. **Audio Effects:**
//!    - Reverb: convolve with room impulse response
//!    - Echo: convolve with delayed impulse
//!
//! 3. **Image Processing:**
//!    - Blur, sharpen, edge detection
//!    - 2D convolution uses the same principle
//!
//! 4. **System Analysis:**
//!    - Given input and output, find system response
//!    - Deconvolution (inverse problem)
//!
//! **Complexity:**
//! - Direct convolution: O(N·M)
//! - FFT-based: O(N log N) for large signals
//! - Use FFT when min(N,M) > ~100
//!
//! ## Example Usage
//!
//! ```rust
//! use fourier_transforms::core::sequence::Sequence;
//!
//! // Create a noisy signal
//! let signal = Sequence::new(vec![1.0, 5.0, 2.0, 8.0, 3.0]);
//!
//! // 3-point moving average filter (smoothing)
//! let filter = Sequence::new(vec![1.0/3.0, 1.0/3.0, 1.0/3.0]);
//! let smoothed = signal.convolve(&filter);
//!
//! // Elementwise operations
//! let scaled = signal.clone() * 2.0;        // Amplify
//! let shifted = signal.clone() + 1.0;       // Add DC offset
//! let combined = signal.clone() + smoothed; // Mix signals (different lengths!)
//!
//! // Complex sequences (for frequency domain)
//! let freq_data1 = ComplexSequence::new_sinusoidal(100, 10.0, 100.0);
//! let freq_data2 = ComplexSequence::new_sinusoidal(100, 20.0, 100.0);
//! let product = freq_data1 * freq_data2; // Elementwise complex multiplication
//! ```
//!
//! ## Implementation Notes
//!
//! - All operators consume their arguments (move semantics)
//! - Use `.clone()` if you need to keep the original
//! - No bounds checking in operations - sequences must have same length
//! - Complex operations use the `Complex` type's arithmetic
//!
//! ## See Also
//!
//! - FFT-based convolution for large sequences
//! - Cross-correlation (similar to convolution)
//! - Deconvolution (inverse operation)

use crate::core::complex::Complex;
use crate::core::sequence::{ComplexSequence, Sequence};
use std::ops::{Add, Mul};

impl Sequence {
    /// Performs 1D discrete convolution between two sequences.
    ///
    /// The discrete convolution is defined as:
    /// (x * h)\[n\] = Σ x\[k\] · h\[n - k\]
    ///
    /// The output length is `self.len() + other.len() - 1`.
    /// This is known as the "full" convolution mode.
    ///
    /// # Arguments
    ///
    /// * `kernel` - The kernel/filter sequence to convolve with
    ///
    /// # Example
    ///
    /// ```
    /// let signal = Sequence::new(vec![1.0, 2.0, 3.0]);
    /// let kernel = Sequence::new(vec![0.5, 0.5]);
    /// let result = signal.convolve(&kernel);
    /// // result is approximately [0.5, 1.5, 2.5, 1.5]
    /// ```
    pub fn convolve(&self, kernel: &Sequence) -> Self {
        let n = self.len();
        let m = kernel.len();

        if n == 0 || m == 0 {
            return Sequence::new(vec![]);
        }

        let output_len = n + m - 1;
        // Standard convolution algorithm using iterators
        let result = (0..output_len)
            .map(|i| {
                (0..m)
                    .filter(|&j| i >= j && i - j < n)
                    .map(|j| self.get(i - j).unwrap() * kernel.get(j).unwrap())
                    .sum::<f64>()
            })
            .collect::<Vec<f64>>();

        Sequence::new(result)
    }
}

// ===== Real Sequence Arithmetic =====

impl Add<Sequence> for Sequence {
    type Output = Self;
    fn add(self, other: Sequence) -> Sequence {
        let added_vec = self
            .into_iter()
            .zip(other.into_iter())
            .map(|(a, b)| a + b)
            .collect();

        Sequence::new(added_vec)
    }
}

impl Add<f64> for Sequence {
    type Output = Sequence;
    fn add(self, other: f64) -> Sequence {
        let added_vec = self.into_iter().map(|a| a + other).collect();

        Sequence::new(added_vec)
    }
}

impl Add<Sequence> for f64 {
    type Output = Sequence;
    fn add(self, other: Sequence) -> Sequence {
        let added_vec = other.into_iter().map(|a| a + self).collect();

        Sequence::new(added_vec)
    }
}

// ===== Complex Sequence Arithmetic =====

impl Add<ComplexSequence> for ComplexSequence {
    type Output = Self;
    fn add(self, other: ComplexSequence) -> ComplexSequence {
        let added_vec = self
            .into_iter()
            .zip(other.into_iter())
            .map(|(a, b)| a + b)
            .collect();

        ComplexSequence::new(added_vec)
    }
}

impl Add<f64> for ComplexSequence {
    type Output = ComplexSequence;
    fn add(self, other: f64) -> ComplexSequence {
        let other_complex = Complex::new(other, 0.0);
        let added_vec = self.into_iter().map(|a| a + other_complex).collect();

        ComplexSequence::new(added_vec)
    }
}

impl Add<ComplexSequence> for f64 {
    type Output = ComplexSequence;
    fn add(self, other: ComplexSequence) -> ComplexSequence {
        let self_complex = Complex::new(self, 0.0);
        let added_vec = other.into_iter().map(|a| a + self_complex).collect();

        ComplexSequence::new(added_vec)
    }
}

impl Add<Complex> for ComplexSequence {
    type Output = ComplexSequence;
    fn add(self, other: Complex) -> ComplexSequence {
        let added_vec = self.into_iter().map(|a| a + other).collect();

        ComplexSequence::new(added_vec)
    }
}

impl Add<ComplexSequence> for Complex {
    type Output = ComplexSequence;
    fn add(self, other: ComplexSequence) -> ComplexSequence {
        let added_vec = other.into_iter().map(|a| a + self).collect();

        ComplexSequence::new(added_vec)
    }
}

// ===== Real Sequence Multiplication (Elementwise) =====

impl Mul<Sequence> for Sequence {
    type Output = Self;
    fn mul(self, other: Sequence) -> Sequence {
        let multiplied_vec = self
            .into_iter()
            .zip(other.into_iter())
            .map(|(a, b)| a * b)
            .collect();

        Sequence::new(multiplied_vec)
    }
}

impl Mul<f64> for Sequence {
    type Output = Sequence;
    fn mul(self, other: f64) -> Sequence {
        let multiplied_vec = self.into_iter().map(|a| a * other).collect();

        Sequence::new(multiplied_vec)
    }
}

impl Mul<Sequence> for f64 {
    type Output = Sequence;
    fn mul(self, other: Sequence) -> Sequence {
        let multiplied_vec = other.into_iter().map(|a| a * self).collect();

        Sequence::new(multiplied_vec)
    }
}

// ===== Complex Sequence Multiplication (Elementwise) =====

impl Mul<ComplexSequence> for ComplexSequence {
    type Output = Self;
    fn mul(self, other: ComplexSequence) -> ComplexSequence {
        let multiplied_vec = self
            .into_iter()
            .zip(other.into_iter())
            .map(|(a, b)| a * b)
            .collect();

        ComplexSequence::new(multiplied_vec)
    }
}

impl Mul<f64> for ComplexSequence {
    type Output = ComplexSequence;
    fn mul(self, other: f64) -> ComplexSequence {
        let other_complex = Complex::new(other, 0.0);
        let multiplied_vec = self.into_iter().map(|a| a * other_complex).collect();

        ComplexSequence::new(multiplied_vec)
    }
}

impl Mul<ComplexSequence> for f64 {
    type Output = ComplexSequence;
    fn mul(self, other: ComplexSequence) -> ComplexSequence {
        let self_complex = Complex::new(self, 0.0);
        let multiplied_vec = other.into_iter().map(|a| a * self_complex).collect();

        ComplexSequence::new(multiplied_vec)
    }
}

impl Mul<Complex> for ComplexSequence {
    type Output = ComplexSequence;
    fn mul(self, other: Complex) -> ComplexSequence {
        let multiplied_vec = self.into_iter().map(|a| a * other).collect();

        ComplexSequence::new(multiplied_vec)
    }
}

impl Mul<ComplexSequence> for Complex {
    type Output = ComplexSequence;
    fn mul(self, other: ComplexSequence) -> ComplexSequence {
        let multiplied_vec = other.into_iter().map(|a| a * self).collect();

        ComplexSequence::new(multiplied_vec)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    // ===== Real Sequence Arithmetic Tests =====

    #[test]
    fn add_sequences() {
        let seq1 = Sequence::new(vec![1.0, 2.0, 3.0]);
        let seq2 = Sequence::new(vec![4.0, 5.0, 6.0]);
        let result = seq1 + seq2;
        assert_eq!(result.get(0), Some(&5.0));
        assert_eq!(result.get(1), Some(&7.0));
        assert_eq!(result.get(2), Some(&9.0));
    }

    #[test]
    fn add_scalar_to_sequence() {
        let seq = Sequence::new(vec![1.0, 2.0, 3.0]);
        let result = seq + 2.0;
        assert_eq!(result.get(0), Some(&3.0));
        assert_eq!(result.get(1), Some(&4.0));
        assert_eq!(result.get(2), Some(&5.0));
    }

    #[test]
    fn add_sequence_to_scalar() {
        let seq = Sequence::new(vec![1.0, 2.0, 3.0]);
        let result = 2.0 + seq;
        assert_eq!(result.get(0), Some(&3.0));
        assert_eq!(result.get(1), Some(&4.0));
        assert_eq!(result.get(2), Some(&5.0));
    }

    // ===== Complex Sequence Arithmetic Tests =====

    #[test]
    fn add_complex_sequences() {
        let seq1 = ComplexSequence::new(vec![
            Complex::new(1.0, 0.0),
            Complex::new(2.0, 1.0),
            Complex::new(3.0, 4.0),
        ]);
        let seq2 = ComplexSequence::new(vec![
            Complex::new(4.0, 5.0),
            Complex::new(5.0, 6.0),
            Complex::new(6.0, 7.0),
        ]);
        let result = seq1 + seq2;

        assert_eq!(result.get(0).unwrap().real, 5.0);
        assert_eq!(result.get(0).unwrap().imaginary, 5.0);
        assert_eq!(result.get(1).unwrap().real, 7.0);
        assert_eq!(result.get(1).unwrap().imaginary, 7.0);
        assert_eq!(result.get(2).unwrap().real, 9.0);
        assert_eq!(result.get(2).unwrap().imaginary, 11.0);
    }

    #[test]
    fn add_real_scalar_to_complex_sequence() {
        let seq = ComplexSequence::new(vec![
            Complex::new(1.0, 0.0),
            Complex::new(2.0, 1.0),
            Complex::new(3.0, 4.0),
        ]);
        let result = seq + 2.0;

        assert_eq!(result.get(0).unwrap().real, 3.0);
        assert_eq!(result.get(0).unwrap().imaginary, 0.0);
        assert_eq!(result.get(1).unwrap().real, 4.0);
        assert_eq!(result.get(1).unwrap().imaginary, 1.0);
        assert_eq!(result.get(2).unwrap().real, 5.0);
        assert_eq!(result.get(2).unwrap().imaginary, 4.0);
    }

    #[test]
    fn add_complex_sequence_to_real_scalar() {
        let seq = ComplexSequence::new(vec![
            Complex::new(1.0, 0.0),
            Complex::new(2.0, 1.0),
            Complex::new(3.0, 4.0),
        ]);
        let result = 2.0 + seq;

        assert_eq!(result.get(0).unwrap().real, 3.0);
        assert_eq!(result.get(0).unwrap().imaginary, 0.0);
        assert_eq!(result.get(1).unwrap().real, 4.0);
        assert_eq!(result.get(1).unwrap().imaginary, 1.0);
        assert_eq!(result.get(2).unwrap().real, 5.0);
        assert_eq!(result.get(2).unwrap().imaginary, 4.0);
    }

    #[test]
    fn add_complex_scalar_to_sequence() {
        let seq = ComplexSequence::new(vec![
            Complex::new(1.0, 0.0),
            Complex::new(2.0, 1.0),
            Complex::new(3.0, 4.0),
        ]);
        let result = seq + Complex::new(2.0, 0.0);

        assert_eq!(result.get(0).unwrap().real, 3.0);
        assert_eq!(result.get(0).unwrap().imaginary, 0.0);
        assert_eq!(result.get(1).unwrap().real, 4.0);
        assert_eq!(result.get(1).unwrap().imaginary, 1.0);
        assert_eq!(result.get(2).unwrap().real, 5.0);
        assert_eq!(result.get(2).unwrap().imaginary, 4.0);
    }

    #[test]
    fn add_sequence_to_complex_scalar() {
        let seq = ComplexSequence::new(vec![
            Complex::new(1.0, 0.0),
            Complex::new(2.0, 1.0),
            Complex::new(3.0, 4.0),
        ]);
        let result = Complex::new(2.0, 2.0) + seq;

        assert_eq!(result.get(0).unwrap().real, 3.0);
        assert_eq!(result.get(0).unwrap().imaginary, 2.0);
        assert_eq!(result.get(1).unwrap().real, 4.0);
        assert_eq!(result.get(1).unwrap().imaginary, 3.0);
        assert_eq!(result.get(2).unwrap().real, 5.0);
        assert_eq!(result.get(2).unwrap().imaginary, 6.0);
    }

    // ===== Real Sequence Multiplication Tests =====

    #[test]
    fn multiply_sequences() {
        let seq1 = Sequence::new(vec![2.0, 3.0, 4.0]);
        let seq2 = Sequence::new(vec![5.0, 6.0, 7.0]);
        let result = seq1 * seq2;
        assert_eq!(result.get(0), Some(&10.0));
        assert_eq!(result.get(1), Some(&18.0));
        assert_eq!(result.get(2), Some(&28.0));
    }

    #[test]
    fn multiply_sequence_by_scalar() {
        let seq = Sequence::new(vec![1.0, 2.0, 3.0]);
        let result = seq * 2.0;
        assert_eq!(result.get(0), Some(&2.0));
        assert_eq!(result.get(1), Some(&4.0));
        assert_eq!(result.get(2), Some(&6.0));
    }

    #[test]
    fn multiply_scalar_by_sequence() {
        let seq = Sequence::new(vec![1.0, 2.0, 3.0]);
        let result = 3.0 * seq;
        assert_eq!(result.get(0), Some(&3.0));
        assert_eq!(result.get(1), Some(&6.0));
        assert_eq!(result.get(2), Some(&9.0));
    }

    #[test]
    fn multiply_sequences_elementwise() {
        // Verify this is elementwise multiplication, not dot product
        let seq1 = Sequence::new(vec![1.0, 2.0, 3.0]);
        let seq2 = Sequence::new(vec![4.0, 5.0, 6.0]);
        let result = seq1 * seq2;

        // Result should be [4.0, 10.0, 18.0], not 32.0 (dot product)
        assert_eq!(result.len(), 3);
        assert_eq!(result.get(0), Some(&4.0));
        assert_eq!(result.get(1), Some(&10.0));
        assert_eq!(result.get(2), Some(&18.0));
    }

    #[test]
    fn multiply_by_zero_sequences() {
        let seq = Sequence::new(vec![1.0, 2.0, 3.0]);
        let zero = Sequence::new(vec![0.0, 0.0, 0.0]);
        let result = seq * zero;
        assert_eq!(result.get(0), Some(&0.0));
        assert_eq!(result.get(1), Some(&0.0));
        assert_eq!(result.get(2), Some(&0.0));
    }

    // ===== Complex Sequence Multiplication Tests =====

    #[test]
    fn multiply_complex_sequences() {
        let seq1 = ComplexSequence::new(vec![Complex::new(1.0, 2.0), Complex::new(3.0, 4.0)]);
        let seq2 = ComplexSequence::new(vec![Complex::new(5.0, 6.0), Complex::new(7.0, 8.0)]);
        let result = seq1 * seq2;

        // (1+2i) * (5+6i) = 5 + 6i + 10i + 12i² = 5 + 16i - 12 = -7 + 16i
        assert_eq!(result.get(0).unwrap().real, -7.0);
        assert_eq!(result.get(0).unwrap().imaginary, 16.0);

        // (3+4i) * (7+8i) = 21 + 24i + 28i + 32i² = 21 + 52i - 32 = -11 + 52i
        assert_eq!(result.get(1).unwrap().real, -11.0);
        assert_eq!(result.get(1).unwrap().imaginary, 52.0);
    }

    #[test]
    fn multiply_complex_sequence_by_real_scalar() {
        let seq = ComplexSequence::new(vec![Complex::new(1.0, 2.0), Complex::new(3.0, 4.0)]);
        let result = seq * 2.0;

        assert_eq!(result.get(0).unwrap().real, 2.0);
        assert_eq!(result.get(0).unwrap().imaginary, 4.0);
        assert_eq!(result.get(1).unwrap().real, 6.0);
        assert_eq!(result.get(1).unwrap().imaginary, 8.0);
    }

    #[test]
    fn multiply_real_scalar_by_complex_sequence() {
        let seq = ComplexSequence::new(vec![Complex::new(1.0, 2.0), Complex::new(3.0, 4.0)]);
        let result = 3.0 * seq;

        assert_eq!(result.get(0).unwrap().real, 3.0);
        assert_eq!(result.get(0).unwrap().imaginary, 6.0);
        assert_eq!(result.get(1).unwrap().real, 9.0);
        assert_eq!(result.get(1).unwrap().imaginary, 12.0);
    }

    #[test]
    fn multiply_complex_sequence_by_complex_scalar() {
        let seq = ComplexSequence::new(vec![Complex::new(1.0, 0.0), Complex::new(0.0, 1.0)]);
        let i = Complex::new(0.0, 1.0); // imaginary unit
        let result = seq * i;

        // 1 * i = i
        assert_eq!(result.get(0).unwrap().real, 0.0);
        assert_eq!(result.get(0).unwrap().imaginary, 1.0);

        // i * i = -1
        assert_eq!(result.get(1).unwrap().real, -1.0);
        assert_eq!(result.get(1).unwrap().imaginary, 0.0);
    }

    #[test]
    fn multiply_complex_scalar_by_sequence() {
        let seq = ComplexSequence::new(vec![Complex::new(2.0, 0.0), Complex::new(0.0, 2.0)]);
        let factor = Complex::new(1.0, 1.0);
        let result = factor * seq;

        // (1+i) * 2 = 2 + 2i
        assert_eq!(result.get(0).unwrap().real, 2.0);
        assert_eq!(result.get(0).unwrap().imaginary, 2.0);

        // (1+i) * 2i = 2i + 2i² = 2i - 2 = -2 + 2i
        assert_eq!(result.get(1).unwrap().real, -2.0);
        assert_eq!(result.get(1).unwrap().imaginary, 2.0);
    }

    // ===== Convolution Tests =====

    #[test]
    fn convolve_simple() {
        let x = Sequence::new(vec![1.0, 2.0, 3.0]);
        let h = Sequence::new(vec![0.0, 1.0, 0.5]);
        let result = x.convolve(&h);

        // Manual calculation:
        // result[0] = x[0]*h[0] = 1*0 = 0
        // result[1] = x[0]*h[1] + x[1]*h[0] = 1*1 + 2*0 = 1
        // result[2] = x[0]*h[2] + x[1]*h[1] + x[2]*h[0] = 1*0.5 + 2*1 + 3*0 = 2.5
        // result[3] = x[1]*h[2] + x[2]*h[1] = 2*0.5 + 3*1 = 4
        // result[4] = x[2]*h[2] = 3*0.5 = 1.5

        assert_eq!(result.len(), 5);
        assert!((result.get(0).unwrap() - 0.0).abs() < 1e-10);
        assert!((result.get(1).unwrap() - 1.0).abs() < 1e-10);
        assert!((result.get(2).unwrap() - 2.5).abs() < 1e-10);
        assert!((result.get(3).unwrap() - 4.0).abs() < 1e-10);
        assert!((result.get(4).unwrap() - 1.5).abs() < 1e-10);
    }

    #[test]
    fn convolve_with_impulse() {
        // Convolving with an impulse (delta function) should return the original signal
        let signal = Sequence::new(vec![1.0, 2.0, 3.0, 4.0]);
        let impulse = Sequence::new(vec![1.0]);
        let result = signal.convolve(&impulse);

        assert_eq!(result.len(), 4);
        assert_eq!(result.get(0).unwrap(), &1.0);
        assert_eq!(result.get(1).unwrap(), &2.0);
        assert_eq!(result.get(2).unwrap(), &3.0);
        assert_eq!(result.get(3).unwrap(), &4.0);
    }

    #[test]
    fn convolve_with_averaging_filter() {
        // Simple 2-point averaging filter
        let signal = Sequence::new(vec![1.0, 2.0, 3.0, 4.0]);
        let avg_filter = Sequence::new(vec![0.5, 0.5]);
        let result = signal.convolve(&avg_filter);

        // result[0] = 1*0.5 = 0.5
        // result[1] = 1*0.5 + 2*0.5 = 1.5
        // result[2] = 2*0.5 + 3*0.5 = 2.5
        // result[3] = 3*0.5 + 4*0.5 = 3.5
        // result[4] = 4*0.5 = 2.0

        assert_eq!(result.len(), 5);
        assert_eq!(result.get(0).unwrap(), &0.5);
        assert_eq!(result.get(1).unwrap(), &1.5);
        assert_eq!(result.get(2).unwrap(), &2.5);
        assert_eq!(result.get(3).unwrap(), &3.5);
        assert_eq!(result.get(4).unwrap(), &2.0);
    }

    #[test]
    fn convolve_empty_sequences() {
        let empty = Sequence::new(vec![]);
        let signal = Sequence::new(vec![1.0, 2.0, 3.0]);

        let result1 = signal.convolve(&empty);
        assert_eq!(result1.len(), 0);

        let result2 = empty.convolve(&signal);
        assert_eq!(result2.len(), 0);
    }

    #[test]
    fn convolve_commutative() {
        // Convolution should be commutative: x * h = h * x
        let x = Sequence::new(vec![1.0, 2.0, 3.0]);
        let h = Sequence::new(vec![4.0, 5.0]);

        let result1 = x.convolve(&h);
        let result2 = h.convolve(&x);

        assert_eq!(result1.len(), result2.len());
        assert!(
            result1
                .into_iter()
                .zip(result2.into_iter())
                .all(|(x, y)| (x - y).abs() < 1e-10)
        );
    }

    #[test]
    fn convolve_output_length() {
        // Output length should be n + m - 1
        let x = Sequence::new(vec![1.0; 10]);
        let h = Sequence::new(vec![1.0; 5]);
        let result = x.convolve(&h);

        assert_eq!(result.len(), 10 + 5 - 1);
        assert_eq!(result.len(), 14);
    }
}
