use sklearn_rust::{
    Result, Vector,
    metrics::{CrossedPairedRegressionBootstrap, RegressionChange},
};

type Row = (usize, usize, f64, f64, f64);

fn plan(rows: &[Row]) -> Result<CrossedPairedRegressionBootstrap> {
    CrossedPairedRegressionBootstrap::new(
        &Vector::from_iter(rows.iter().map(|r| r.2)),
        &Vector::from_iter(rows.iter().map(|r| r.3)),
        &Vector::from_iter(rows.iter().map(|r| r.4)),
        &rows.iter().map(|r| r.0).collect::<Vec<_>>(),
        &rows.iter().map(|r| r.1).collect::<Vec<_>>(),
    )
}

// Independent row filtering and ordinary arithmetic for small invented data.
fn direct(rows: &[Row]) -> Option<RegressionChange> {
    if rows.is_empty() {
        return None;
    }
    let n = rows.len() as f64;
    let mae = rows
        .iter()
        .map(|r| (r.3 - r.2).abs() - (r.4 - r.2).abs())
        .sum::<f64>()
        / n;
    let a = (rows.iter().map(|r| (r.3 - r.2).powi(2)).sum::<f64>() / n).sqrt();
    let b = (rows.iter().map(|r| (r.4 - r.2).powi(2)).sum::<f64>() / n).sqrt();
    Some(RegressionChange { mae, rmse: a - b })
}

fn close(actual: Option<RegressionChange>, expected: Option<RegressionChange>) {
    match (actual, expected) {
        (None, None) => {}
        (Some(a), Some(b)) => {
            assert!((a.mae - b.mae).abs() <= 3e-14, "{a:?} vs {b:?}");
            assert!((a.rmse - b.rmse).abs() <= 3e-14, "{a:?} vs {b:?}");
        }
        other => panic!("definedness mismatch: {other:?}"),
    }
}

fn compare_all(rows: &[Row]) -> Result<()> {
    let model = plan(rows)?;
    let cells = model
        .leave_one_intersection_out()
        .collect::<Result<Vec<_>>>()?;
    assert_eq!(cells.len(), model.observed_intersections());
    assert!(
        cells
            .windows(2)
            .all(|w| { (w[0].left_key, w[0].right_key) < (w[1].left_key, w[1].right_key) })
    );
    for entry in cells {
        let retained: Vec<_> = rows
            .iter()
            .copied()
            .filter(|r| (r.0, r.1) != (entry.left_key, entry.right_key))
            .collect();
        assert_eq!(entry.retained_rows, retained.len());
        assert_eq!(entry.omitted_rows + entry.retained_rows, rows.len());
        close(entry.change, direct(&retained));
    }
    for entry in model.leave_one_left_out() {
        let entry = entry?;
        let retained: Vec<_> = rows.iter().copied().filter(|r| r.0 != entry.key).collect();
        assert_eq!(entry.retained_rows, retained.len());
        assert_eq!(entry.omitted_rows + entry.retained_rows, rows.len());
        close(entry.change, direct(&retained));
    }
    for entry in model.leave_one_right_out() {
        let entry = entry?;
        let retained: Vec<_> = rows.iter().copied().filter(|r| r.1 != entry.key).collect();
        assert_eq!(entry.retained_rows, retained.len());
        assert_eq!(entry.omitted_rows + entry.retained_rows, rows.len());
        close(entry.change, direct(&retained));
    }
    Ok(())
}

#[test]
fn one_intersection_reverses_while_both_axis_sweeps_stay_positive() -> Result<()> {
    let rows = [
        (0, 0, 30., 37., 32.),
        (0, 1, 30., 32., 36.),
        (1, 0, 30., 32., 36.),
        (1, 1, 30., 37., 32.),
        (1, 2, 30., 32., 32.),
        (2, 1, 30., 32., 32.),
        (0, 0, 30., 37., 32.),
    ];
    let model = plan(&rows)?;
    assert_eq!(model.observed().mae, 1.);
    close(Some(model.observed()), direct(&rows));
    for omitted in 0..rows.len() {
        let retained: Vec<_> = rows
            .iter()
            .enumerate()
            .filter_map(|(i, &row)| (i != omitted).then_some(row))
            .collect();
        assert!(direct(&retained).unwrap().mae > 0.);
    }
    for entry in model
        .leave_one_left_out()
        .chain(model.leave_one_right_out())
    {
        let change = entry?.change.unwrap();
        assert!(change.mae > 0. && change.rmse > 0.);
    }
    let cells = model
        .leave_one_intersection_out()
        .collect::<Result<Vec<_>>>()?;
    let critical = &cells[0];
    assert_eq!((critical.left_key, critical.right_key), (0, 0));
    assert_eq!((critical.omitted_rows, critical.retained_rows), (2, 5));
    let change = critical.change.unwrap();
    assert!((change.mae + 0.6).abs() < 1e-15 && change.rmse < 0.);
    assert_eq!(
        cells.iter().filter(|c| c.change.unwrap().mae < 0.).count(),
        1
    );
    compare_all(&rows)?;
    Ok(())
}

#[test]
fn swapped_forecasts_shuffled_rows_and_sparse_keys_match_filtering() -> Result<()> {
    let rows = [
        (9, usize::MAX, 2., 5., -1.),
        (70, 7, -1., 2., 0.),
        (9, 7, 3., 2., 4.),
        (usize::MAX, 81, 0., 0., 0.),
        (9, usize::MAX, 2., 5., -1.),
        (70, 81, 1., 1., 3.),
    ];
    compare_all(&rows)?;
    let mut shuffled = rows;
    shuffled.reverse();
    compare_all(&shuffled)?;
    let reversed: Vec<_> = rows
        .iter()
        .map(|&(l, r, y, a, b)| (l, r, y, b, a))
        .collect();
    compare_all(&reversed)?;
    let a = plan(&rows)?;
    let b = plan(&reversed)?;
    let reordered = plan(&shuffled)?;
    assert_eq!(
        a.leave_one_intersection_out().collect::<Result<Vec<_>>>()?,
        reordered
            .leave_one_intersection_out()
            .collect::<Result<Vec<_>>>()?
    );
    assert_eq!(
        a.leave_one_left_out().collect::<Result<Vec<_>>>()?,
        reordered.leave_one_left_out().collect::<Result<Vec<_>>>()?
    );
    assert_eq!(
        a.leave_one_right_out().collect::<Result<Vec<_>>>()?,
        reordered
            .leave_one_right_out()
            .collect::<Result<Vec<_>>>()?
    );
    for (left, right) in a
        .leave_one_intersection_out()
        .zip(b.leave_one_intersection_out())
    {
        let (left, right) = (left?, right?);
        assert_eq!(
            (left.left_key, left.right_key),
            (right.left_key, right.right_key)
        );
        assert_eq!(
            (left.omitted_rows, left.retained_rows),
            (right.omitted_rows, right.retained_rows)
        );
        let (x, y) = (left.change.unwrap(), right.change.unwrap());
        assert_eq!(x.mae, -y.mae);
        assert_eq!(x.rmse, -y.rmse);
    }
    let forward_axes = a.leave_one_left_out().chain(a.leave_one_right_out());
    let reverse_axes = b.leave_one_left_out().chain(b.leave_one_right_out());
    for (forward, reverse) in forward_axes.zip(reverse_axes) {
        let (forward, reverse) = (forward?, reverse?);
        assert_eq!(
            (forward.key, forward.omitted_rows, forward.retained_rows),
            (reverse.key, reverse.omitted_rows, reverse.retained_rows)
        );
        let (x, y) = (forward.change.unwrap(), reverse.change.unwrap());
        assert_eq!(x.mae, -y.mae);
        assert_eq!(x.rmse, -y.rmse);
    }
    Ok(())
}

#[test]
fn single_intersection_is_undefined_and_identical_forecasts_tie() -> Result<()> {
    let single = [(usize::MAX, 9, 0., 4., 4.), (usize::MAX, 9, 3., 1., 1.)];
    let model = plan(&single)?;
    let cell = model.leave_one_intersection_out().next().unwrap()?;
    assert_eq!(
        (cell.omitted_rows, cell.retained_rows, cell.change),
        (2, 0, None)
    );
    let left = model.leave_one_left_out().next().unwrap()?;
    let right = model.leave_one_right_out().next().unwrap()?;
    assert_eq!((left.change, right.change), (None, None));
    let tied = [(1, 3, 0., 1., 1.), (2, 4, 1., 2., 2.)];
    let tied_plan = plan(&tied)?;
    for record in tied_plan.leave_one_intersection_out() {
        let change = record?.change.unwrap();
        assert_eq!((change.mae, change.rmse), (0., 0.));
    }
    Ok(())
}

#[test]
fn exact_subtraction_preserves_a_subnormal_remainder() -> Result<()> {
    let tiny = f64::from_bits(1);
    let rows = [(0, 0, 0., 1e300, 0.), (1, 1, 0., 3. * tiny, tiny)];
    let model = plan(&rows)?;
    let first = model.leave_one_intersection_out().next().unwrap()?;
    let change = first.change.unwrap();
    assert_eq!(change.mae.to_bits(), (2. * tiny).to_bits());
    assert_eq!(change.rmse.to_bits(), (2. * tiny).to_bits());
    Ok(())
}

#[test]
fn overflowing_omissions_are_errors_even_when_the_full_change_is_finite() -> Result<()> {
    let m = f64::MAX;
    let rows = [(1, 3, -m, m, -m), (2, 4, -m, -m, m)];
    let model = plan(&rows)?;
    assert_eq!((model.observed().mae, model.observed().rmse), (0., 0.));
    assert!(
        model
            .leave_one_intersection_out()
            .all(|entry| entry.is_err())
    );
    assert!(model.leave_one_left_out().all(|entry| entry.is_err()));
    assert!(model.leave_one_right_out().all(|entry| entry.is_err()));
    Ok(())
}

#[test]
fn iteration_can_continue_after_an_overflowing_remainder() -> Result<()> {
    let m = f64::MAX;
    let rows = [(2, 2, -m, m, -m), (1, 1, 0., 0., m)];
    let model = plan(&rows)?;
    assert!(model.observed().mae.is_finite() && model.observed().rmse.is_finite());
    let mut omissions = model.leave_one_intersection_out();
    assert!(omissions.next().unwrap().is_err());
    let valid = omissions.next().unwrap()?;
    assert_eq!((valid.left_key, valid.right_key), (2, 2));
    assert_eq!(valid.change.unwrap().mae, -m);
    assert!(omissions.next().is_none());
    Ok(())
}

#[test]
fn sparse_axes_produce_only_observed_records() -> Result<()> {
    let rows: Vec<_> = (0..2_000)
        .map(|i| (i, usize::MAX - i, 0., 1., 0.))
        .collect();
    let model = plan(&rows)?;
    assert_eq!(model.leave_one_intersection_out().len(), rows.len());
    assert_eq!(model.leave_one_left_out().len(), rows.len());
    assert_eq!(model.leave_one_right_out().len(), rows.len());
    for entry in model.leave_one_intersection_out().take(3) {
        let entry = entry?;
        assert_eq!(
            (entry.omitted_rows, entry.retained_rows),
            (1, rows.len() - 1)
        );
        assert_eq!(entry.change.unwrap().mae, 1.);
    }
    Ok(())
}
