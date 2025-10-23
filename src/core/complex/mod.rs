//! # Complex Numbers
//!
//! Complex numbers extend the real number system by introducing an imaginary unit `i`
//! where **i² = -1**. This seemingly simple definition unlocks powerful mathematical tools,
//! especially for signal processing and Fourier transforms.
//!
//! ## Mathematical Foundation
//!
//! A complex number has the form: **z = a + bi**
//! - `a` is the **real part**
//! - `b` is the **imaginary part**
//! - `i` is the **imaginary unit** where i² = -1
//!
//! ### Key Properties
//!
//! **Basic Arithmetic:**
//! - Addition: (a+bi) + (c+di) = (a+c) + (b+d)i
//! - Subtraction: (a+bi) - (c+di) = (a-c) + (b-d)i
//! - Multiplication: (a+bi)(c+di) = (ac-bd) + (ad+bc)i
//!   - Remember: i² = -1, so bi·di = bdi² = -bd
//!
//! **Polar Form:**
//!
//! Complex numbers can also be represented in polar coordinates:
//! - z = r·e^(iθ) = r(cos θ + i·sin θ)
//! - `r` is the **magnitude** (distance from origin): r = √(a² + b²)
//! - `θ` is the **phase/argument** (angle from positive real axis): θ = atan2(b, a)
//!
//! **Euler's Formula** (the heart of FFT):
//! - e^(iθ) = cos(θ) + i·sin(θ)
//! - This connects exponentials with trigonometry
//! - Special case: e^(iπ) = -1 (Euler's identity)
//!
//! ## Why Complex Numbers for FFT?
//!
//! The Discrete Fourier Transform decomposes signals into rotating phasors (spinning vectors).
//! Complex numbers naturally represent rotation:
//! - Multiplying by e^(iθ) rotates a point by angle θ
//! - The magnitude scales by r
//! - This makes FFT calculations elegant and efficient
//!
//! ## Examples
//!
//! ```rust
//! use fourier_transforms::complex::Complex;
//!
//! // Rectangular form
//! let z1 = Complex::new(3.0, 4.0);  // 3 + 4i
//!
//! // Polar form - useful for rotations
//! let z2 = Complex::from_polar(1.0, std::f64::consts::PI); // e^(iπ) = -1
//!
//! // Arithmetic
//! let sum = z1 + z2;
//! let product = z1 * z2;
//!
//! // Imaginary unit
//! let i = Complex::new(0.0, 1.0);
//! let i_squared = i * i;  // Should equal -1 + 0i
//! ```

mod arithmetic;

#[derive(Debug, Clone, Copy, PartialEq, PartialOrd)]
pub struct Complex {
    pub real: f64,
    pub imaginary: f64,
}

impl Complex {
    pub fn new(real: f64, imaginary: f64) -> Self {
        Complex { real, imaginary }
    }

    // Essential for FFT: e^(iθ) = cos(θ) + i*sin(θ)
    pub fn from_polar(r: f64, theta: f64) -> Self {
        Complex {
            real: r * theta.cos(),
            imaginary: r * theta.sin(),
        }
    }

    pub fn magnitude(&self) -> f64 {
        (self.real.powi(2) + self.imaginary.powi(2)).sqrt()
    }
}
