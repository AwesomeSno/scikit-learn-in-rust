use std::collections::BTreeMap;

use crate::Result;

/// Group rows by connected entities that can appear in either endpoint column.
///
/// Endpoints use one shared ID namespace. Each row receives the smallest
/// entity ID in its undirected connected component, including for loops and
/// duplicate edges. IDs are stable under row permutations and edge reversal.
/// Both columns must be nonempty and have the same length.
///
/// Only observed entities are indexed; sparse IDs, including `usize::MAX`,
/// do not allocate space proportional to the largest ID. The returned groups
/// can be passed to [`super::group_k_fold`] or
/// [`super::stratified_group_k_fold`]. A connected network may leave too few
/// groups for the requested number of folds.
///
/// ```
/// use sklearn_rust::model_selection::{endpoint_groups, group_k_fold};
///
/// let src = [10, 20, 30, 50, 60, 80];
/// let dst = [20, 30, 40, 60, 70, 90];
/// let groups = endpoint_groups(&src, &dst)?;
/// assert_eq!(groups, [10, 10, 10, 50, 50, 80]);
/// assert!(group_k_fold(&groups, 4, 17).is_err());
/// assert_eq!(group_k_fold(&groups, 3, 17)?.len(), 3);
/// # Ok::<(), sklearn_rust::Error>(())
/// ```
pub fn endpoint_groups(src: &[usize], dst: &[usize]) -> Result<Vec<usize>> {
    if src.is_empty() || src.len() != dst.len() {
        return Err("expected nonempty, equally sized endpoint columns");
    }
    let mut components = Components::default();
    for (&a, &b) in src.iter().zip(dst) {
        let left = components.index(a);
        let right = components.index(b);
        components.union(left, right);
    }
    Ok(src
        .iter()
        .map(|id| {
            let root = components.root(components.ids[id]);
            components.minimum[root]
        })
        .collect())
}

#[derive(Default)]
struct Components {
    ids: BTreeMap<usize, usize>,
    parent: Vec<usize>,
    size: Vec<usize>,
    minimum: Vec<usize>,
}

impl Components {
    fn index(&mut self, id: usize) -> usize {
        if let Some(&index) = self.ids.get(&id) {
            return index;
        }
        let index = self.parent.len();
        self.ids.insert(id, index);
        self.parent.push(index);
        self.size.push(1);
        self.minimum.push(id);
        index
    }

    fn root(&mut self, mut index: usize) -> usize {
        while self.parent[index] != index {
            self.parent[index] = self.parent[self.parent[index]];
            index = self.parent[index];
        }
        index
    }

    fn union(&mut self, a: usize, b: usize) {
        let mut left = self.root(a);
        let mut right = self.root(b);
        if left == right {
            return;
        }
        if self.size[left] < self.size[right] {
            std::mem::swap(&mut left, &mut right);
        }
        self.parent[right] = left;
        self.size[left] += self.size[right];
        self.minimum[left] = self.minimum[left].min(self.minimum[right]);
    }
}
