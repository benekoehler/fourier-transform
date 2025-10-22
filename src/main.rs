mod core;

use core::complex::Complex;
use core::sequence::Sequence;

fn main() {
    let sequence = Sequence::new_random(10);
    println!("random Sequence: {:?}", sequence);

    println!("Hello, world!");
}
