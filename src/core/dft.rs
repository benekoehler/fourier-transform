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
/// X[k] = Σ(n=0 to N-1) x[n] * e^(-i*2π*k*n/N)
///
/// where:
/// - x[n] is the input signal (time domain)
/// - X[k] is the output (frequency domain)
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
    let mut X = vec![Complex::new(0.0, 0.0); signal.len()];

    for k in 0..signal.len() {
        let mut sum = Complex::new(0.0, 0.0);

        for n in 0..signal.len() {
            let angle = -2.0 * std::f64::consts::PI * (k as f64) * (n as f64) / N;

            let twiddle = Complex::new(angle.cos(), angle.sin());

            sum = sum + twiddle * (*signal.get(n).unwrap());
        }

        X[k] = sum;
    }

    ComplexSequence::new(X)
}

/// Computes the Inverse Discrete Fourier Transform (IDFT).
///
/// The IDFT converts a frequency-domain representation back into the time domain,
/// reconstructing the original signal from its frequency components.
///
/// # Formula
/// x[n] = (1/N) * Σ(k=0 to N-1) X[k] * e^(i*2π*k*n/N)
///
/// where:
/// - X[k] is the input (frequency domain)
/// - x[n] is the output (time domain)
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
    let mut x = vec![Complex::new(0.0, 0.0); signal.len()];

    for k in 0..signal.len() {
        let mut sum = Complex::new(0.0, 0.0);

        for n in 0..signal.len() {
            let angle = 2.0 * std::f64::consts::PI * (k as f64) * (n as f64) / N;

            let twiddle = Complex::new(angle.cos(), angle.sin());

            sum = sum + twiddle * (*signal.get(n).unwrap());
        }

        x[k] = sum / N;
    }

    ComplexSequence::new(x)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_dft_idft() {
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
}
