//! # Core Signal Processing Modules
//!
//! This is the core library for Fourier transform operations and digital signal processing.
//!
//! ## Module Organization
//!
//! **[`complex`]** - Complex number arithmetic
//! - Foundation for frequency-domain operations
//! - Implements complex addition, multiplication, polar form
//! - Essential for understanding how DFT/FFT work
//!
//! **[`sequence`]** - Discrete-time signals
//! - Real and complex-valued sequences
//! - Signal generation (sinusoids, random, impulse)
//! - Arithmetic operations (add, multiply, convolve)
//! - The primary data structure for all transforms
//!
//! **[`dft`]** - Discrete Fourier Transform
//! - O(N²) naive implementation
//! - Good for learning and small signals
//! - Forward transform: time → frequency
//! - Inverse transform: frequency → time
//!
//! **[`fft`]** - Fast Fourier Transform (if implemented)
//! - O(N log N) optimized algorithm
//! - Production-ready for large signals
//! - Same mathematical result as DFT
//!
//! ## Typical Workflow
//!
//! ```rust
//! use fourier_transforms::core::sequence::Sequence;
//! use fourier_transforms::core::dft::{dft, idft};
//!
//! // 1. Create or load a signal
//! let signal = Sequence::new_sinusoidal(128, 10.0, 128.0);
//!
//! // 2. Transform to frequency domain
//! let spectrum = dft(signal.clone());
//!
//! // 3. Analyze or modify frequency content
//! // (e.g., apply filters, find dominant frequencies)
//!
//! // 4. Transform back to time domain
//! let reconstructed = idft(spectrum);
//! ```
//!
//! ## Key Concepts
//!
//! - **Time Domain**: Signal as it varies over time (sequence of samples)
//! - **Frequency Domain**: Signal decomposed into frequency components
//! - **Sampling Rate**: How many samples per second (affects frequency resolution)
//! - **Nyquist Frequency**: Maximum frequency = sample_rate / 2
//! - **DFT vs FFT**: Same result, FFT is just faster
//!
//! ## See Also
//!
//! - Each module has detailed documentation with examples
//! - Start with [`sequence`] to understand data structures
//! - Then [`complex`] for the mathematical foundation
//! - Finally [`dft`] for the transforms

pub mod complex;

pub mod dft;
pub mod fft;
pub mod sequence;
