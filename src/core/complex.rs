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

#[derive(Debug, Clone, Copy)]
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
}

// Addition: (a+bi) + (c+di) = (a+c) + (b+d)i
impl std::ops::Add for Complex {
    type Output = Self;
    fn add(self, other: Self) -> Self {
        Complex::new(self.real + other.real, self.imaginary + other.imaginary)
    }
}

// Subtraction: (a+bi) - (c+di) = (a-c) + (b-d)i
impl std::ops::Sub for Complex {
    type Output = Self;
    fn sub(self, other: Self) -> Self {
        Complex::new(self.real - other.real, self.imaginary - other.imaginary)
    }
}

// Multiplication: (a+bi)(c+di) = (ac-bd) + (ad+bc)i
impl std::ops::Mul for Complex {
    type Output = Self;
    fn mul(self, other: Self) -> Self {
        Complex::new(
            self.real * other.real - self.imaginary * other.imaginary,
            self.real * other.imaginary + self.imaginary * other.real,
        )
    }
}

// Scalar multiplication
impl std::ops::Mul<f64> for Complex {
    type Output = Self;
    fn mul(self, scalar: f64) -> Self {
        Complex::new(self.real * scalar, self.imaginary * scalar)
    }
}

// Scalar multiplication
impl std::ops::Div<f64> for Complex {
    type Output = Self;
    fn div(self, scalar: f64) -> Self {
        Complex::new(self.real / scalar, self.imaginary / scalar)
    }
}

#[cfg(test)]
mod test {
    use super::Complex;

    // ============================================================================
    // BASIC OPERATIONS
    // ============================================================================

    #[test]
    fn simple_addition() {
        let a = Complex::new(1.0, 2.0);
        let b = Complex::new(3.0, 4.0);
        let c = a + b;
        assert_eq!(c.real, 4.0);
        assert_eq!(c.imaginary, 6.0);
    }

    #[test]
    fn simple_subtraction() {
        let a = Complex::new(5.0, 8.0);
        let b = Complex::new(2.0, 3.0);
        let c = a - b;
        assert_eq!(c.real, 3.0);
        assert_eq!(c.imaginary, 5.0);

        let d = b - a;
        assert_eq!(d.real, -3.0);
        assert_eq!(d.imaginary, -5.0);
    }

    #[test]
    fn complex_multiplication() {
        // (a+bi) * (c+di)=ac-bd+(ad+bc)i
        // (1+2i)(3+4i) = 1*3 - 2*4 + (1*4 + 2*3)i
        // (1+2i)(3+4i) = 3 + 4i + 6i + 8i² = 3 + 10i - 8 = -5 + 10i
        let a = Complex::new(1.0, 2.0);
        let b = Complex::new(3.0, 4.0);
        let c = a * b;
        assert_eq!(c.real, -5.0);
        assert_eq!(c.imaginary, 10.0);
    }

    #[test]
    fn scalar_multiplication() {
        let a = Complex::new(2.0, 3.0);
        let b = a * 4.0;
        assert_eq!(b.real, 8.0);
        assert_eq!(b.imaginary, 12.0);
    }

    // ============================================================================
    // EDGE CASES
    // These test boundary conditions and special values that might cause bugs
    // ============================================================================

    #[test]
    fn zero_complex_number() {
        // Edge case: The zero element (0+0i) should behave as expected
        let zero = Complex::new(0.0, 0.0);
        let a = Complex::new(3.0, 4.0);

        let sum = a + zero;
        assert_eq!(sum.real, 3.0);
        assert_eq!(sum.imaginary, 4.0);

        let product = a * zero;
        assert_eq!(product.real, 0.0);
        assert_eq!(product.imaginary, 0.0);
    }

    #[test]
    fn pure_real_number() {
        // Edge case: Numbers with no imaginary part (b=0)
        // Should behave like regular real numbers
        let a = Complex::new(5.0, 0.0);
        let b = Complex::new(3.0, 0.0);

        let sum = a + b;
        assert_eq!(sum.real, 8.0);
        assert_eq!(sum.imaginary, 0.0);

        let product = a * b;
        assert_eq!(product.real, 15.0);
        assert_eq!(product.imaginary, 0.0);
    }

    #[test]
    fn pure_imaginary_number() {
        // Edge case: Numbers with no real part (a=0)
        // i * i = -1, so (2i)(3i) = 6i² = -6
        let a = Complex::new(0.0, 2.0);
        let b = Complex::new(0.0, 3.0);

        let product = a * b;
        assert_eq!(product.real, -6.0);
        assert_eq!(product.imaginary, 0.0);
    }

    #[test]
    fn negative_components() {
        // Edge case: Negative real and imaginary parts
        let a = Complex::new(-2.0, -3.0);
        let b = Complex::new(-1.0, 2.0);

        let sum = a + b;
        assert_eq!(sum.real, -3.0);
        assert_eq!(sum.imaginary, -1.0);

        // (-2-3i)(-1+2i) = 2 - 4i + 3i - 6i² = 2 - i + 6 = 8 - i
        let product = a * b;
        assert_eq!(product.real, 8.0);
        assert_eq!(product.imaginary, -1.0);
    }

    #[test]
    fn polar_with_zero_radius() {
        // Edge case: r=0 should give (0+0i) regardless of angle
        let c = Complex::from_polar(0.0, std::f64::consts::PI / 4.0);
        println!("{:?}", c);
        assert!((c.real - 0.0).abs() < 1e-10);
        assert!((c.imaginary - 0.0).abs() < 1e-10);
    }

    #[test]
    fn polar_at_zero_angle() {
        // Edge case: θ=0 means pointing along positive real axis
        // cos(0)=1, sin(0)=0, so should be (r+0i)
        let c = Complex::from_polar(5.0, 0.0);
        assert!((c.real - 5.0).abs() < 1e-10);
        assert!((c.imaginary - 0.0).abs() < 1e-10);
    }

    #[test]
    fn polar_at_pi() {
        // Edge case: θ=π means pointing along negative real axis
        // cos(π)=-1, sin(π)=0, so should be (-r+0i)
        let c = Complex::from_polar(3.0, std::f64::consts::PI);
        assert!((c.real - (-3.0)).abs() < 1e-10);
        assert!((c.imaginary - 0.0).abs() < 1e-10);
    }

    #[test]
    fn polar_at_two_pi() {
        // Edge case: θ=2π is same as θ=0 (full rotation)
        let c = Complex::from_polar(4.0, 2.0 * std::f64::consts::PI);
        assert!((c.real - 4.0).abs() < 1e-10);
        assert!((c.imaginary - 0.0).abs() < 1e-10);
    }

    #[test]
    fn from_polar() {
        // θ=π/2 means pointing along positive imaginary axis
        // cos(π/2)=0, sin(π/2)=1, so should be (0+ri)
        let c = Complex::from_polar(1.0, std::f64::consts::FRAC_PI_2);
        assert!((c.real - 0.0).abs() < 1e-10);
        assert!((c.imaginary - 1.0).abs() < 1e-10);
    }

    // ============================================================================
    // MATHEMATICAL PROPERTIES
    // These verify that complex arithmetic follows fundamental algebraic laws
    // ============================================================================

    #[test]
    fn addition_commutative() {
        // COMMUTATIVE PROPERTY: a + b = b + a
        // Order of addition doesn't matter
        let a = Complex::new(2.0, 3.0);
        let b = Complex::new(5.0, 7.0);

        let left = a + b;
        let right = b + a;

        assert_eq!(left.real, right.real);
        assert_eq!(left.imaginary, right.imaginary);
    }

    #[test]
    fn addition_associative() {
        // ASSOCIATIVE PROPERTY: (a + b) + c = a + (b + c)
        // Grouping of addition doesn't matter
        let a = Complex::new(1.0, 2.0);
        let b = Complex::new(3.0, 4.0);
        let c = Complex::new(5.0, 6.0);

        let left = (a + b) + c;
        let right = a + (b + c);

        assert_eq!(left.real, right.real);
        assert_eq!(left.imaginary, right.imaginary);
    }

    #[test]
    fn multiplication_commutative() {
        // COMMUTATIVE PROPERTY: a * b = b * a
        // Order of multiplication doesn't matter
        let a = Complex::new(2.0, 3.0);
        let b = Complex::new(4.0, 5.0);

        let left = a * b;
        let right = b * a;

        assert!((left.real - right.real).abs() < 1e-10);
        assert!((left.imaginary - right.imaginary).abs() < 1e-10);
    }

    #[test]
    fn multiplication_associative() {
        // ASSOCIATIVE PROPERTY: (a * b) * c = a * (b * c)
        // Grouping of multiplication doesn't matter
        let a = Complex::new(1.0, 1.0);
        let b = Complex::new(2.0, 1.0);
        let c = Complex::new(1.0, 2.0);

        let left = (a * b) * c;
        let right = a * (b * c);

        assert!((left.real - right.real).abs() < 1e-10);
        assert!((left.imaginary - right.imaginary).abs() < 1e-10);
    }

    #[test]
    fn distributive_property() {
        // DISTRIBUTIVE PROPERTY: a * (b + c) = a*b + a*c
        // Multiplication distributes over addition
        let a = Complex::new(2.0, 3.0);
        let b = Complex::new(1.0, 2.0);
        let c = Complex::new(4.0, 1.0);

        let left = a * (b + c);
        let right = a * b + a * c;

        assert!((left.real - right.real).abs() < 1e-10);
        assert!((left.imaginary - right.imaginary).abs() < 1e-10);
    }

    #[test]
    fn additive_identity() {
        // IDENTITY ELEMENT for addition: a + 0 = a
        // Adding zero doesn't change the value
        let a = Complex::new(3.0, 4.0);
        let zero = Complex::new(0.0, 0.0);

        let result = a + zero;

        assert_eq!(result.real, a.real);
        assert_eq!(result.imaginary, a.imaginary);
    }

    #[test]
    fn multiplicative_identity() {
        // IDENTITY ELEMENT for multiplication: a * 1 = a
        // Multiplying by one doesn't change the value
        let a = Complex::new(3.0, 4.0);
        let one = Complex::new(1.0, 0.0);

        let result = a * one;

        assert!((result.real - a.real).abs() < 1e-10);
        assert!((result.imaginary - a.imaginary).abs() < 1e-10);
    }

    // ============================================================================
    // COMPLEX-SPECIFIC PROPERTIES
    // These test properties unique to complex numbers and essential for FFT
    // ============================================================================

    #[test]
    fn euler_formula_verification() {
        // EULER'S FORMULA: e^(iπ) = -1
        // More generally: e^(iθ) = cos(θ) + i*sin(θ)
        // This is the foundation of FFT - rotating in the complex plane

        // e^(iπ) should equal -1 + 0i
        let c = Complex::from_polar(1.0, std::f64::consts::PI);
        assert!((c.real - (-1.0)).abs() < 1e-10);
        assert!((c.imaginary - 0.0).abs() < 1e-10);

        // e^(i*π/4) should equal (√2/2) + i(√2/2)
        let c2 = Complex::from_polar(1.0, std::f64::consts::FRAC_PI_4);
        let sqrt2_over_2 = 1.0 / 2.0_f64.sqrt();
        assert!((c2.real - sqrt2_over_2).abs() < 1e-10);
        assert!((c2.imaginary - sqrt2_over_2).abs() < 1e-10);
    }

    #[test]
    fn multiplication_affects_magnitude_and_phase() {
        // POLAR MULTIPLICATION: When multiplying complex numbers,
        // magnitudes multiply and phases add
        // If z1 = r1*e^(iθ1) and z2 = r2*e^(iθ2)
        // then z1*z2 = (r1*r2)*e^(i(θ1+θ2))

        // Create two unit complex numbers at 45° and 30°
        let z1 = Complex::from_polar(2.0, std::f64::consts::FRAC_PI_4); // 2 at 45°
        let z2 = Complex::from_polar(3.0, std::f64::consts::FRAC_PI_6); // 3 at 30°

        // Product should be 6 at 75° (45° + 30°)
        let product = z1 * z2;
        let expected = Complex::from_polar(
            6.0,
            std::f64::consts::FRAC_PI_4 + std::f64::consts::FRAC_PI_6,
        );

        assert!((product.real - expected.real).abs() < 1e-10);
        assert!((product.imaginary - expected.imaginary).abs() < 1e-10);
    }

    #[test]
    fn imaginary_unit_squared() {
        // FUNDAMENTAL PROPERTY: i² = -1
        // This is the defining property of the imaginary unit
        let i = Complex::new(0.0, 1.0);
        let i_squared = i * i;

        assert!((i_squared.real - (-1.0)).abs() < 1e-10);
        assert!((i_squared.imaginary - 0.0).abs() < 1e-10);
    }

    // ============================================================================
    // COMBINED OPERATIONS
    // Real-world usage often involves chaining multiple operations
    // ============================================================================

    #[test]
    fn chained_operations() {
        let a = Complex::new(1.0, 2.0);
        let b = Complex::new(2.0, 1.0);
        let c = Complex::new(1.0, 1.0);

        // (a + b) * c - a
        let result = (a + b) * c - a;

        // Manual calculation:
        // a + b = (3, 3)
        // (3, 3) * (1, 1) = (3*1 - 3*1, 3*1 + 3*1) = (0, 6)
        // (0, 6) - (1, 2) = (-1, 4)
        assert_eq!(result.real, -1.0);
        assert_eq!(result.imaginary, 4.0);
    }

    #[test]
    fn mixed_scalar_and_complex_ops() {
        let a = Complex::new(2.0, 3.0);
        let b = Complex::new(1.0, 1.0);

        // (a * 2.0) + b
        let result = a * 2.0 + b;

        assert_eq!(result.real, 5.0);
        assert_eq!(result.imaginary, 7.0);
    }
}
