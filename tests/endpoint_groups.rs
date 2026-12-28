use sklearn_rust::{
    Labels, Result,
    model_selection::{Split, endpoint_groups, group_k_fold, stratified_group_k_fold},
};
use std::collections::BTreeSet;

// Deliberately independent of disjoint-set operations: repeatedly walk
// every edge until no vertex can be added to the current component.
fn slow_groups(edges: &[(usize, usize)]) -> Vec<usize> {
    edges
        .iter()
        .map(|&(start, _)| {
            let mut reached = BTreeSet::from([start]);
            loop {
                let count = reached.len();
                for &(a, b) in edges {
                    if reached.contains(&a) {
                        reached.insert(b);
                    }
                    if reached.contains(&b) {
                        reached.insert(a);
                    }
                }
                if reached.len() == count {
                    return *reached.first().unwrap();
                }
            }
        })
        .collect()
}

fn check_oracle(edges: &[(usize, usize)]) -> Result<()> {
    let (src, dst): (Vec<_>, Vec<_>) = edges.iter().copied().unzip();
    assert_eq!(endpoint_groups(&src, &dst)?, slow_groups(edges));
    Ok(())
}

fn assert_no_endpoint_leaks(src: &[usize], dst: &[usize], folds: &[Split]) {
    let mut seen = vec![0; src.len()];
    for split in folds {
        let training: BTreeSet<_> = split.train.iter().flat_map(|&i| [src[i], dst[i]]).collect();
        for &i in &split.test {
            assert!(!training.contains(&src[i]));
            assert!(!training.contains(&dst[i]));
            seen[i] += 1;
        }
    }
    assert!(seen.iter().all(|&n| n == 1));
}

#[test]
fn components_compose_with_group_and_stratified_folds() -> Result<()> {
    let src = [10, 20, 30, 50, 60, 80];
    let dst = [20, 30, 40, 60, 70, 90];
    let groups = endpoint_groups(&src, &dst)?;
    assert_eq!(groups, [10, 10, 10, 50, 50, 80]);
    assert!(group_k_fold(&groups, 4, 17).is_err());
    let labels = Labels::from_vec(vec![0, 1, 0, 1, 0, 1]);
    assert!(stratified_group_k_fold(&labels, &groups, 4, 17).is_err());
    for seed in [0, 17, 53] {
        assert_no_endpoint_leaks(&src, &dst, &group_k_fold(&groups, 3, seed)?);
        assert_no_endpoint_leaks(
            &src,
            &dst,
            &stratified_group_k_fold(&labels, &groups, 3, seed)?,
        );
    }

    let bridged = endpoint_groups(&[10, 20, 30, 50, 60, 80, 40], &[20, 30, 40, 60, 70, 90, 50])?;
    assert_eq!(bridged, [10, 10, 10, 10, 10, 80, 10]);
    assert!(group_k_fold(&bridged, 3, 17).is_err());
    Ok(())
}

#[test]
fn all_tiny_graphs_match_independent_traversal_in_both_directions() -> Result<()> {
    let nodes = [2, 17, usize::MAX - 1, usize::MAX];
    let possible: Vec<_> = (0..nodes.len())
        .flat_map(|i| (i..nodes.len()).map(move |j| (nodes[i], nodes[j])))
        .collect();
    for mask in 1usize..(1 << possible.len()) {
        let edges: Vec<_> = possible
            .iter()
            .enumerate()
            .filter_map(|(i, &edge)| ((mask >> i) & 1 == 1).then_some(edge))
            .collect();
        check_oracle(&edges)?;
        let reversed: Vec<_> = edges.iter().rev().copied().collect();
        check_oracle(&reversed)?;
        let swapped: Vec<_> = edges.iter().map(|&(a, b)| (b, a)).collect();
        check_oracle(&swapped)?;
    }
    Ok(())
}

#[test]
fn loops_duplicates_sparse_ids_and_namespaces() -> Result<()> {
    assert_eq!(
        endpoint_groups(&[usize::MAX, 8, 8, 4, 8], &[usize::MAX, 8, 4, 8, 4])?,
        [usize::MAX, 4, 4, 4, 4]
    );
    assert_eq!(endpoint_groups(&[10, 20], &[20, 30])?, [10, 10]);
    // Assign IDs to (role, original ID), not just to original IDs.
    assert_eq!(endpoint_groups(&[0, 1], &[2, 3])?, [0, 1]);
    assert!(endpoint_groups(&[], &[]).is_err());
    assert!(endpoint_groups(&[1], &[]).is_err());
    assert!(endpoint_groups(&[], &[1]).is_err());
    Ok(())
}

#[test]
fn many_extreme_ids_do_not_need_a_dense_id_array() -> Result<()> {
    let src: Vec<_> = (0..20_000).map(|i| usize::MAX - 2 * i).collect();
    let dst: Vec<_> = src.iter().map(|&id| id - 1).collect();
    assert_eq!(endpoint_groups(&src, &dst)?, dst);
    Ok(())
}
