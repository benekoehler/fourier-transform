//! # Sequence Type Conversions and Iterators
//!
//! This module provides conversions between real and complex sequences,
//! as well as iterator implementations for efficient traversal.
//!
//! ## Type Conversions
//!
//! Digital signal processing often requires converting between real and complex representations:
//!
//! **Real → Complex (`Sequence` → `ComplexSequence`):**
//! ```text
//! x\[n\] ∈ ℝ  →  z\[n\] = x\[n\] + 0i
//! ```
//! - Sets real part to the original value
//! - Sets imaginary part to zero
//! - No information is lost
//! - **Use case:** Preparing real signals for DFT/FFT
//!
//! **Complex → Real (`ComplexSequence` → `Sequence`):**
//! ```text
//! z\[n\] = a + bi  →  x\[n\] = a
//! ```
//! - Extracts only the real part
//! - **Discards imaginary part** (information loss!)
//! - **Use case:** Extracting magnitude after IDFT of real signals
//!
//! ## When to Use Conversions
//!
//! **Real to Complex:**
//! - Before applying DFT/FFT to real signals
//! - When combining real and complex data
//! - For analytical signal construction
//!
//! **Complex to Real:**
//! - After IDFT when you know result should be real
//! - Extracting in-phase component of modulated signals
//! - When only magnitude matters (combine with `.magnitude()`)
//!
//! ## Iterators
//!
//! Both sequence types implement `IntoIterator`, allowing:
//! - Efficient element access without indexing
//! - Functional programming with `.map()`, `.filter()`, etc.
//! - For-loop iteration
//!
//! **Note:** Iterators consume the sequence (move semantics).
//! Use `.clone()` if you need to keep the original.
//!
//! ## Example Usage
//!
//! ```rust
//! use fourier_transforms::core::sequence::{Sequence, ComplexSequence};
//! use fourier_transforms::core::complex::Complex;
//!
//! // Real to complex conversion (lossless)
//! let real_signal = Sequence::new(vec![1.0, 2.0, 3.0]);
//! let complex_signal: ComplexSequence = real_signal.clone().into();
//!
//! // All imaginary parts are zero
//! assert_eq!(complex_signal.get(0).unwrap().imaginary, 0.0);
//!
//! // Complex to real conversion (lossy - drops imaginary part)
//! let complex_data = ComplexSequence::new(vec![
//!     Complex::new(1.0, 2.0),
//!     Complex::new(3.0, 4.0),
//! ]);
//! let real_part: Sequence = complex_data.into();
//! // real_part = [1.0, 3.0] - imaginary parts [2.0, 4.0] are discarded!
//!
//! // Using iterators
//! let seq = Sequence::new(vec![1.0, 2.0, 3.0]);
//! let sum: f64 = seq.into_iter().sum(); // Consumes seq
//!
//! // Roundtrip preserves real part
//! let original = Sequence::new(vec![1.5, 2.5, 3.5]);
//! let complex: ComplexSequence = original.clone().into();
//! let back: Sequence = complex.into();
//! // original == back (real parts match)
//! ```
//!
//! ## Implementation Details
//!
//! - Conversions use `.into()` (consumes source)
//! - Backed by `Vec::IntoIter` for efficient iteration
//! - No additional allocations beyond the new vector
//! - Conversion is O(N) time, O(N) space
//!
//! ## Common Patterns
//!
//! **DFT of real signal:**
//! ```rust
//! let real_signal = Sequence::new_sinusoidal(100, 10.0, 100.0);
//! let spectrum = dft(real_signal); // Auto-converts to ComplexSequence
//! ```
//!
//! **Extract real part after IDFT:**
//! ```rust
//! let time_signal = idft(spectrum);
//! let real_only: Sequence = time_signal.into();
//! ```
//!
//! **Process with iterator:**
//! ```rust
//! let seq = Sequence::new(vec![1.0, 2.0, 3.0]);
//! let scaled: Vec<f64> = seq.into_iter()
//!     .map(|x| x * 2.0)
//!     .collect();
//! ```

use crate::core::complex::Complex;
use crate::core::sequence::{ComplexSequence, Sequence};

// ===== Iterator Implementations =====

impl IntoIterator for Sequence {
    type Item = f64;
    type IntoIter = std::vec::IntoIter<f64>;

    fn into_iter(self) -> Self::IntoIter {
        self.data.into_iter()
    }
}

impl IntoIterator for ComplexSequence {
    type Item = Complex;
    type IntoIter = std::vec::IntoIter<Complex>;

    fn into_iter(self) -> Self::IntoIter {
        self.data.into_iter()
    }
}

// ===== Type Conversions =====

impl From<Sequence> for ComplexSequence {
    fn from(seq: Sequence) -> Self {
        let data = seq.data.iter().map(|&x| Complex::new(x, 0.0)).collect();
        ComplexSequence { data }
    }
}

impl From<ComplexSequence> for Sequence {
    fn from(seq: ComplexSequence) -> Self {
        let data = seq.data.iter().map(|&x| x.real).collect();
        Sequence { data }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    // ===== Conversion Tests =====

    #[test]
    fn real_to_complex_conversion() {
        let real_seq = Sequence::new(vec![1.0, 2.0, 3.0]);
        let complex_seq: ComplexSequence = real_seq.into();

        assert_eq!(complex_seq.len(), 3);
        assert_eq!(complex_seq.get(0).unwrap().real, 1.0);
        assert_eq!(complex_seq.get(0).unwrap().imaginary, 0.0);
        assert_eq!(complex_seq.get(2).unwrap().real, 3.0);
        assert_eq!(complex_seq.get(2).unwrap().imaginary, 0.0);
    }

    #[test]
    fn complex_to_real_conversion() {
        let complex_seq =
            ComplexSequence::new(vec![Complex::new(1.0, 2.0), Complex::new(3.0, 4.0)]);
        let real_seq: Sequence = complex_seq.into();

        assert_eq!(real_seq.len(), 2);
        assert_eq!(*real_seq.get(0).unwrap(), 1.0);
        assert_eq!(*real_seq.get(1).unwrap(), 3.0);
        // Imaginary parts are dropped
    }

    #[test]
    fn conversion_roundtrip_preserves_real_part() {
        let original = Sequence::new(vec![1.5, 2.5, 3.5, 4.5]);
        let complex: ComplexSequence = original.clone().into();
        let back: Sequence = complex.into();

        for i in 0..4 {
            assert_eq!(original.get(i), back.get(i));
        }
    }

    #[test]
    fn sinusoidal_real_to_complex_has_zero_imaginary() {
        let real_sine = Sequence::new_sinusoidal(10, 1.0, 10.0);
        let complex_seq: ComplexSequence = real_sine.into();

        for i in 0..complex_seq.len() {
            let val = complex_seq.get(i).unwrap();
            assert!(val.imaginary.abs() < 1e-10, "Imaginary part should be zero");
        }
    }
}
