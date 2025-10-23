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
