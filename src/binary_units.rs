//! Exact signed sums of finite inputs for grouped fits and paired metrics.
use libm::{frexp, scalbn};
use num_bigint::{BigInt, Sign};

// Each finite input is an integer times a power of two. Discard trailing
// zeros so ordinary small integers need only small accumulators.
fn parts(x: f64) -> (i64, i32) {
    let (fraction, exponent) = frexp(x);
    let m = (fraction * (1_u64 << 53) as f64) as i64;
    let zeros = m.trailing_zeros().min(53);
    (m >> zeros, exponent - 53 + zeros as i32)
}

/// Smallest binary unit needed to express both the data and f64::MAX.
pub(super) fn common_unit(values: impl IntoIterator<Item = f64>) -> Option<i32> {
    let mut unit = 971; // MAX = (2^53 - 1) * 2^971
    for x in values {
        if !x.is_finite() {
            return None;
        }
        if x != 0. {
            unit = unit.min(parts(x).1);
        }
    }
    Some(unit)
}

pub(super) fn integer(x: f64, unit: i32) -> BigInt {
    let (m, e) = parts(x);
    BigInt::from(m) << (e - unit).max(0) as usize
}

// Scale only the high bits for conversion to f64. The integer itself may
// be far outside the floating-point range, even for an ordinary mean.
pub(super) fn scaled(x: &BigInt, exponent: i32) -> f64 {
    let shift = x.bits().saturating_sub(63) as usize;
    let high = u64::try_from(x.magnitude() >> shift).unwrap();
    let value = scalbn(high as f64, exponent + shift as i32);
    if x.sign() == Sign::Minus {
        -value
    } else {
        value
    }
}

pub(super) fn mean(total: &BigInt, unit: i32, count: usize) -> f64 {
    let bits = total.bits() as i32;
    scalbn(scaled(total, -bits) / count as f64, unit + bits)
}
