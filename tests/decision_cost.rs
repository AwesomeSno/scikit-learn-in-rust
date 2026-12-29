use ndarray::s;
use sklearn_rust::{
    Matrix, Result, Vector, array,
    metrics::{DecisionCostReport, DecisionScoreOrder, ranked_decision_costs},
};

fn high(cost: &Matrix, scores: &Matrix, cuts: &[usize]) -> Result<DecisionCostReport> {
    ranked_decision_costs(cost, scores, cuts, DecisionScoreOrder::HigherFirst, None)
}

fn low(cost: &Matrix, scores: &Matrix, cuts: &[usize]) -> Result<DecisionCostReport> {
    ranked_decision_costs(cost, scores, cuts, DecisionScoreOrder::LowerFirst, None)
}

fn bad(cost: &Matrix, scores: &Matrix, cuts: &[usize], weights: Option<&Vector>) {
    assert!(
        ranked_decision_costs(cost, scores, cuts, DecisionScoreOrder::HigherFirst, weights)
            .is_err()
    );
}

#[test]
fn the_five_job_example_distinguishes_accuracy_from_cost() -> Result<()> {
    let cost = array![
        [10., 11., 17.],
        [6., 5., 12.],
        [8., 9., 3.],
        [4., 4., 8.],
        [20., 100., 19.]
    ];
    let ranked = array![
        [3., 1., 2.],
        [1., 3., 2.],
        [1., 2., 3.],
        [2., 2., 1.],
        [1., 3., 2.]
    ];
    let fixed = Matrix::from_shape_fn((5, 3), |(_, j)| [3., 2., 1.][j]);
    let a = high(&cost, &fixed, &[1, 2, 3])?;
    let b = high(&cost, &ranked, &[1, 2, 3])?;
    assert_eq!(a.oracle_costs, [10., 5., 3., 4., 19.]);
    assert_eq!(a.total_weight, 5.);
    for (actual, expected) in a
        .cutoffs
        .iter()
        .zip([(48., 7., 2), (47., 6., 3), (41., 0., 5)])
    {
        assert_eq!(
            (
                actual.realized_cost,
                actual.excess_cost,
                actual.optimal_rows
            ),
            expected
        );
        assert_eq!(actual.oracle_cost, 41.);
    }
    for (actual, expected) in b
        .cutoffs
        .iter()
        .zip([(122., 81., 4), (41., 0., 5), (41., 0., 5)])
    {
        assert_eq!(
            (
                actual.realized_cost,
                actual.excess_cost,
                actual.optimal_rows
            ),
            expected
        );
        assert_eq!(actual.oracle_cost, 41.);
        assert_eq!(actual.evaluated_actions, 5 * actual.cutoff);
        assert_eq!(actual.weighted_mean_excess, actual.excess_cost / 5.);
    }
    assert_eq!(b.cutoffs[0].row_excesses, [0., 0., 0., 0., 81.]);
    assert_eq!(b.cutoffs[0].chosen_costs, [10., 5., 3., 4., 100.]);
    assert_eq!(b.cutoffs[0].chosen_actions, [0, 1, 2, 1, 1]);
    Ok(())
}

#[test]
fn ties_use_higher_columns_and_both_ranking_directions() -> Result<()> {
    let cost = array![[0., 2., 7.], [5., 5., 9.]];
    let scores = array![[-0., 0., 0.], [1., 3., 2.]];
    let higher = high(&cost, &scores, &[3, 1, 2, 1])?;
    assert_eq!(
        higher.cutoffs.iter().map(|v| v.cutoff).collect::<Vec<_>>(),
        [3, 1, 2, 1]
    );
    assert_eq!(higher.cutoffs[1].chosen_actions, [2, 1]);
    assert_eq!(higher.cutoffs[1].row_excesses, [7., 0.]);
    assert_eq!(higher.cutoffs[2].chosen_actions, [1, 1]);
    assert_eq!(higher.cutoffs[0].row_excesses, [0., 0.]);
    assert_eq!(higher.cutoffs[1], higher.cutoffs[3]);
    let lower = low(&cost, &scores, &[1, 2, 3])?;
    assert_eq!(lower.cutoffs[0].chosen_actions, [2, 0]);
    assert_eq!(lower.cutoffs[1].chosen_actions, [1, 0]);
    assert_eq!(lower.cutoffs[2].row_excesses, [0., 0.]);
    Ok(())
}

#[test]
fn weighted_summaries_keep_zero_weight_rows_in_the_report() -> Result<()> {
    let cost = array![[0., 10.], [2., 5.], [1., 1.]];
    let scores = array![[0., 1.], [0., 1.], [1., 0.]];
    let weights = array![0., 2., 3.];
    let report = ranked_decision_costs(
        &cost,
        &scores,
        &[1, 2],
        DecisionScoreOrder::HigherFirst,
        Some(&weights),
    )?;
    let top = &report.cutoffs[0];
    assert_eq!(report.total_weight, 5.);
    assert_eq!(top.chosen_costs, [10., 5., 1.]);
    assert_eq!(top.row_excesses, [10., 3., 0.]);
    assert_eq!(
        (top.realized_cost, top.oracle_cost, top.excess_cost),
        (13., 7., 6.)
    );
    assert_eq!((top.optimal_rows, top.weighted_optimal_rows), (1, 3.));
    assert_eq!((top.weighted_mean_excess, top.evaluated_actions), (1.2, 3));
    assert_eq!(report.cutoffs[1].row_excesses, [0., 0., 0.]);
    assert_eq!(report.cutoffs[1].evaluated_actions, 6);
    Ok(())
}

#[test]
fn finite_dynamic_ranges_keep_cancellation_and_small_means() -> Result<()> {
    let cost = array![[1e16], [1.], [-1e16]];
    let scores = array![[0.], [0.], [0.]];
    let report = high(&cost, &scores, &[1])?;
    assert_eq!(
        (
            report.cutoffs[0].realized_cost,
            report.cutoffs[0].oracle_cost
        ),
        (1., 1.)
    );
    assert_eq!(report.cutoffs[0].excess_cost, 0.);
    let tiny = ranked_decision_costs(
        &array![[0., 1e-200]],
        &array![[0., 1.]],
        &[1],
        DecisionScoreOrder::HigherFirst,
        Some(&array![1e-200]),
    )?;
    assert_eq!(tiny.cutoffs[0].excess_cost, 0.); // The weighted sum underflows f64.
    assert_eq!(tiny.cutoffs[0].weighted_mean_excess, 1e-200);
    Ok(())
}

#[test]
fn noncontiguous_inputs_and_weights_match_owned_contiguous_values() -> Result<()> {
    let cost =
        array![[10., 4., 5., 8.], [0., -2., 3., 1.], [3., 6., 2., 8.]].slice_move(s![..;-1, ..;2]);
    let scores =
        array![[2., 0., 1., 4.], [1., 3., 0., 2.], [2., 1., 2., 3.]].slice_move(s![..;-1, ..;2]);
    let weights = array![1., 2., 0.].slice_move(s![..;-1]);
    let compact_cost = Matrix::from_shape_fn(cost.dim(), |index| cost[index]);
    let compact_scores = Matrix::from_shape_fn(scores.dim(), |index| scores[index]);
    let compact_weights = Vector::from_iter(weights.iter().copied());
    for direction in [
        DecisionScoreOrder::HigherFirst,
        DecisionScoreOrder::LowerFirst,
    ] {
        let expected = ranked_decision_costs(
            &compact_cost,
            &compact_scores,
            &[2, 1],
            direction,
            Some(&compact_weights),
        )?;
        let actual = ranked_decision_costs(&cost, &scores, &[2, 1], direction, Some(&weights))?;
        assert_eq!(actual, expected);
    }
    assert_eq!(cost, compact_cost);
    assert_eq!(scores, compact_scores);
    assert_eq!(weights, compact_weights);
    Ok(())
}

#[test]
fn exact_aggregate_boundary_handles_cancellation_and_hidden_overflow() -> Result<()> {
    let tiny = f64::from_bits(1);
    let scores = array![[0.], [0.], [0.]];
    let cancellation = high(&array![[f64::MAX], [f64::MAX], [-f64::MAX]], &scores, &[1])?;
    assert_eq!(cancellation.cutoffs[0].realized_cost, f64::MAX);
    let boundary = high(&array![[f64::MAX], [tiny], [-tiny]], &scores, &[1])?;
    assert_eq!(boundary.cutoffs[0].realized_cost, f64::MAX);
    let cancelling_products = ranked_decision_costs(
        &array![[f64::MAX], [-f64::MAX]],
        &array![[0.], [0.]],
        &[1],
        DecisionScoreOrder::HigherFirst,
        Some(&array![2., 2.]),
    )?;
    assert_eq!(cancelling_products.cutoffs[0].realized_cost, 0.);
    // Ordinary f64 addition rounds MAX + tiny back to MAX; the exact total
    // is nevertheless outside the finite range.
    bad(&array![[f64::MAX], [tiny]], &array![[0.], [0.]], &[1], None);
    bad(
        &array![[0.], [0.]],
        &array![[0.], [0.]],
        &[1],
        Some(&array![f64::MAX, tiny]),
    );
    Ok(())
}

#[test]
fn invalid_inputs_and_unrepresentable_results_are_rejected() {
    let cost = array![[1., 2.], [3., 4.]];
    let scores = array![[0., 1.], [1., 0.]];
    for cutoffs in [&[][..], &[0][..], &[3][..]] {
        bad(&cost, &scores, cutoffs, None);
    }
    for weight in [
        array![0., 0.],
        array![1., -1.],
        array![1., f64::NAN],
        array![1.],
    ] {
        bad(&cost, &scores, &[1], Some(&weight));
    }
    bad(&cost, &array![[0., 1.]], &[1], None);
    bad(&array![[0., f64::INFINITY]], &array![[0., 1.]], &[1], None);
    bad(&array![[0., 1.]], &array![[0., f64::NAN]], &[1], None);
    bad(&Matrix::zeros((0, 2)), &Matrix::zeros((0, 2)), &[1], None);
    bad(&Matrix::zeros((2, 0)), &Matrix::zeros((2, 0)), &[1], None);
    bad(
        &array![[-f64::MAX, f64::MAX]],
        &array![[0., 1.]],
        &[1],
        None,
    );
    bad(
        &array![[f64::MAX], [f64::MAX]],
        &array![[0.], [0.]],
        &[1],
        None,
    );
    bad(&cost, &scores, &[1], Some(&array![f64::MAX, f64::MAX]));
}
