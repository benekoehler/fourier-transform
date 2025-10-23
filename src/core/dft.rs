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
    let X = (0..signal.len())
        .map(|k| {
            let sum = signal
                .clone()
                .into_iter()
                .enumerate()
                .map(|(n, x_n)| {
                    let angle = -2.0 * std::f64::consts::PI * (k as f64) * (n as f64) / N;
                    let twiddle = Complex::new(angle.cos(), angle.sin());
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
