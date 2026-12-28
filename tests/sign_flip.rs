use sklearn_rust::{Matrix, array, metrics::SignFlipReport};

const THREE: [[f64; 3]; 8] = [
    [1., -1., 1.],
    [1., -1., 1.],
    [1., 1., -1.],
    [1., 1., -1.],
    [1., 1., -1.],
    [1., 1., 1.],
    [1., 1., 1.],
    [-1., 1., 1.],
];

#[test]
fn shared_signs_match_hamming_balls_including_the_boundary() {
    let r = SignFlipReport::from_rows(&THREE).unwrap();
    assert_eq!(r.observed, array![0.75, 0.5, 0.25]);
    assert_eq!(r.individual, [9, 37, 93]);
    assert_eq!(r.maximum, [27, 99, 193]);
    assert_eq!((r.global, r.assignments), (27, 256));
    // Column signs differ at h, ab and cde. A match allows at most as
    // many mismatches as the column originally had negatives.
    let negative = [0b10000000_u8, 0b00000011, 0b00011100];
    for (j, pattern) in negative.iter().enumerate() {
        let mut one = 0;
        let mut any = 0;
        for mask in 0..=u8::MAX {
            let distances = negative.map(|bits| (bits ^ mask).count_ones());
            one += usize::from(distances[j] <= pattern.count_ones());
            any += usize::from(distances.iter().min().unwrap() <= &pattern.count_ones());
        }
        assert_eq!((r.individual[j], r.maximum[j]), (one, any));
    }
    let shuffled = Matrix::from_shape_fn((8, 3), |(i, j)| THREE[7 - i][(j + 1) % 3]);
    let p = SignFlipReport::exact(&shuffled).unwrap();
    assert_eq!(p.observed, array![0.5, 0.25, 0.75]);
    assert_eq!(p.individual, [37, 93, 9]);
    assert_eq!(p.maximum, [99, 193, 27]);
    assert_eq!(p.global, r.global);
    let repeated = SignFlipReport::from_rows(&THREE.map(|[a, b, c]| [a, a, b, c])).unwrap();
    assert_eq!(repeated.maximum, [27, 27, 99, 193]);
    let copies = SignFlipReport::from_rows(&THREE.map(|[a, _, _]| [a; 3])).unwrap();
    assert_eq!(copies.maximum, [9; 3]);
    assert_eq!(copies.global, 9);
}

#[test]
fn direct_enumeration_agrees_for_unequal_changes_and_ties() {
    // Recompute every column from scratch using signed integer eighths.
    for n in 1..=9 {
        for k in 1..=6 {
            let value = |i: usize, j: usize| ((i * 47 + j * 31 + i * j * 7) % 53) as i32 - 26;
            let changes = Matrix::from_shape_fn((n, k), |(i, j)| f64::from(value(i, j)) / 8.);
            let report = SignFlipReport::exact(&changes).unwrap();
            let sum = |mask: usize, j| {
                (0..n)
                    .map(|i| {
                        if mask & (1 << i) == 0 {
                            value(i, j)
                        } else {
                            -value(i, j)
                        }
                    })
                    .sum::<i32>()
            };
            let observed: Vec<_> = (0..k).map(|j| sum(0, j)).collect();
            let mut one = vec![0; k];
            let mut many = vec![0; k];
            let mut global = 0;
            for mask in 0..1 << n {
                let best = (0..k).map(|j| sum(mask, j)).max().unwrap();
                for j in 0..k {
                    one[j] += usize::from(sum(mask, j) >= observed[j]);
                    many[j] += usize::from(best >= observed[j]);
                }
                global += usize::from(best >= *observed.iter().max().unwrap());
            }
            assert_eq!(report.individual, one);
            assert_eq!(report.maximum, many);
            assert_eq!(report.global, global);
            for (j, &s) in observed.iter().enumerate() {
                assert_eq!(report.observed[j], f64::from(s) / (8 * n) as f64);
            }
        }
    }
}

#[test]
fn all_negative_zero_and_mixed_scale_changes_keep_inclusive_counts() {
    let zero = SignFlipReport::exact(&Matrix::zeros((16, 2))).unwrap();
    assert_eq!(zero.individual, [65536; 2]);
    assert_eq!(zero.maximum, [65536; 2]);
    assert_eq!((zero.global, zero.assignments), (65536, 65536));
    let negative = SignFlipReport::from_rows(&[[-2., -3.], [1., 1.], [0., -0.]]).unwrap();
    assert_eq!(negative.individual, [6, 6]);
    assert_eq!(negative.maximum, [6, 6]);
    assert_eq!(negative.global, 6);
    // Unequal exact sums can round to the same f64. Even cancellation
    // across the three items must retain a one-subnormal difference.
    let tiny = f64::from_bits(1);
    let huge = 2.0_f64.powi(1000);
    let small = SignFlipReport::from_rows(&[[huge], [tiny], [-huge]]).unwrap();
    assert_eq!(small.individual, [4]);
    assert_eq!(small.observed[0], 0.);
    let two = SignFlipReport::from_rows(&[[huge, huge], [tiny, 0.]]).unwrap();
    assert_eq!(two.observed[0], two.observed[1]);
    assert_eq!(two.individual, [1, 2]);
    assert_eq!(two.maximum, [1, 2]);
    assert_eq!(two.global, 1);
    assert_eq!(
        SignFlipReport::from_rows(&[[f64::MAX]]).unwrap().observed[0],
        f64::MAX
    );
}

#[test]
fn reject_oversize_before_reading_rows_and_check_every_signed_sum() {
    struct Unreadable;
    impl AsRef<[f64]> for Unreadable {
        fn as_ref(&self) -> &[f64] {
            panic!("oversized input must fail first")
        }
    }
    assert!(SignFlipReport::from_rows(&[const { Unreadable }; 17]).is_err());
    for shape in [(0, 2), (2, 0), (17, 1), (usize::BITS as usize, 1)] {
        assert!(SignFlipReport::exact(&Matrix::zeros(shape)).is_err());
    }
    assert!(SignFlipReport::from_rows::<Vec<f64>>(&[]).is_err());
    assert!(SignFlipReport::from_rows(&[vec![1., 0.], vec![2.]]).is_err());
    for x in [f64::INFINITY, f64::NEG_INFINITY, f64::NAN] {
        assert!(SignFlipReport::from_rows(&[[0., 1.], [0., x]]).is_err());
    }
    // The observed sum is zero, but one of the other assignments overflows.
    for b in [f64::MAX, -f64::MAX, f64::from_bits(1)] {
        assert!(SignFlipReport::from_rows(&[[f64::MAX], [b]]).is_err());
    }
}
