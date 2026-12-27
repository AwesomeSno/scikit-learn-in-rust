use sklearn_rust::{
    Labels, Result, Vector, array,
    metrics::roc_auc_score,
    model_selection::{
        GroupCoverageError, stratified_group_k_fold, stratified_group_k_fold_with_coverage,
    },
};

#[test]
fn rare_class_carriers_are_kept_apart() -> Result<()> {
    let groups: Vec<_> = (0..80).map(|i| i / 4).collect();
    for seed in [0, 1, 42, 53] {
        for (rare, common) in [(1, 0), (5, 19)] {
            let y = Labels::from_shape_fn(80, |i| if i < 20 && i % 4 == 0 { rare } else { common });
            let r = stratified_group_k_fold_with_coverage(&y, &groups, 5, seed)?;
            assert_eq!(r.splits, stratified_group_k_fold(&y, &groups, 5, seed)?);
            r.require_all_classes().unwrap();
            let mut seen = [0; 80];
            for (s, c) in r.splits.iter().zip(r.coverage) {
                assert_eq!(
                    (c.train_rows, c.test_rows, c.train_groups, c.test_groups),
                    (64, 16, 16, 4)
                );
                assert_eq!((c.train_counts[&rare], c.test_counts[&rare]), (4, 1));
                assert!(s.test.is_sorted());
                assert_eq!(
                    s.train,
                    (0..80).filter(|i| !s.test.contains(i)).collect::<Vec<_>>()
                );
                for &i in &s.test {
                    assert!(s.train.iter().all(|&j| groups[j] != groups[i]));
                    seen[i] += 1;
                }
                let test = Labels::from_iter(s.test.iter().map(|&i| y[i]));
                assert_eq!(roc_auc_score(&test, &Vector::zeros(16))?, 0.5);
            }
            assert_eq!(seen, [1; 80]);
        }
    }
    let y = Labels::from_shape_fn(80, |i| usize::from(i < 16 && i % 4 == 0));
    let r = stratified_group_k_fold_with_coverage(&y, &groups, 5, 42)?;
    assert_eq!(
        r.require_all_classes(),
        Err(GroupCoverageError::InsufficientGroups {
            label: 1,
            groups: 4,
            folds: 5
        })
    );
    Ok(())
}

#[test]
fn oversized_group_and_incompatible_multiclass_coverage() -> Result<()> {
    let y = array![1, 1, 1, 1, 2, 2, 3, 3, 1];
    // Three groups form a triangle: every label occurs in two groups,
    // but it's impossible to separate every pair into two folds.
    let groups = [7, 7, 7, 7, 7, 8, 8, 9, 9];
    let r = stratified_group_k_fold_with_coverage(&y, &groups, 2, 0)?;
    assert!(matches!(
        r.require_all_classes(),
        Err(GroupCoverageError::MissingClass { .. })
    ));
    assert!(r.splits.iter().any(|s| s.test.len() >= 5));
    for n in [1, 4] {
        assert!(stratified_group_k_fold(&y, &groups, n, 0).is_err());
    }
    assert!(stratified_group_k_fold(&array![], &[], 2, 0).is_err());
    assert!(stratified_group_k_fold(&y, &[0, 1], 2, 0).is_err());
    Ok(())
}

#[cfg(feature = "full")]
#[test]
fn compare_group_isolation_and_class_counts_with_the_optional_backend() -> Result<()> {
    use sklearn_rust::model_selection::StratifiedGroupKFold;
    let y = Labels::from_shape_fn(80, |i| usize::from(i < 20 && i % 4 == 0));
    let groups = Labels::from_shape_fn(80, |i| i / 4);
    let native = stratified_group_k_fold(&y, groups.as_slice().unwrap(), 5, 42)?;
    let other = StratifiedGroupKFold::new(5).split(&y, &groups).unwrap();
    let mut expected = Vec::new();
    for split in native {
        expected.push((
            split.test.len(),
            split.test.iter().map(|&i| y[i]).sum::<usize>(),
        ));
    }
    let mut observed = Vec::new();
    for (train, test) in other {
        for &i in &test {
            assert!(train.iter().all(|&j| groups[j] != groups[i]));
        }
        observed.push((test.len(), test.iter().map(|&i| y[i]).sum::<usize>()));
    }
    expected.sort_unstable();
    observed.sort_unstable();
    assert_eq!(observed, expected);
    Ok(())
}
