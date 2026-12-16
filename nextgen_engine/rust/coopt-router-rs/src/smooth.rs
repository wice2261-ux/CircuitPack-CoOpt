use crate::geometry::Pt;
pub type Vertex = (Pt, i64);
pub fn distance(a: Pt, b: Pt) -> f64 {
    ((a.0 - b.0).powi(2) + (a.1 - b.1).powi(2)).sqrt()
}
pub fn shortcuts(a: Pt, b: Pt) -> [Pt; 2] {
    let (x, y) = (b.0 - a.0, b.1 - a.1);
    let d = x.abs().min(y.abs());
    [
        (a.0 + x.signum() * d, a.1 + y.signum() * d),
        (b.0 - x.signum() * d, b.1 - y.signum() * d),
    ]
}
/// Shortest path through a bounded DAG of octilinear shortcuts. Each protected
/// index terminates a span. Layer changes can only use original via edges.
pub fn smooth_protected(
    path: &[Vertex],
    protected_indices: &[usize],
    legal: impl Fn(i64, Pt, Pt) -> bool,
    via_cost: f64,
) -> Vec<Vertex> {
    let n = path.len();
    if n < 3 {
        return path.to_vec();
    }
    let mut protected = vec![false; n];
    for &i in protected_indices {
        protected[i] = true;
    }
    let mut cost = vec![0.; n];
    let mut next = vec![(0, None); n];
    let mut stop = n - 1;
    for i in (0..n - 1).rev() {
        let (a, l) = path[i];
        let (b, k) = path[i + 1];
        cost[i] = cost[i + 1] + if l == k { distance(a, b) } else { via_cost };
        next[i] = (i + 1, None);
        for j in (i + 2..=stop.min(i + 16)).rev() {
            let (b, k) = path[j];
            if l != k {
                continue;
            }
            for c in shortcuts(a, b) {
                let (u, v) = (distance(a, c), distance(c, b));
                let price = u + v + cost[j];
                if price > cost[i] + 1e-10 || (price >= cost[i] - 1e-10 && next[i].0 >= j) {
                    continue;
                }
                if legal(l, a, c) && legal(l, c, b) {
                    cost[i] = price;
                    next[i] = (j, (u > 1e-8 && v > 1e-8).then_some((c, l)));
                    break;
                }
            }
        }
        if protected[i] {
            stop = i;
        }
    }
    let mut out = vec![path[0]];
    let mut keep = Vec::with_capacity(protected_indices.len());
    let mut i = 0;
    while i < n - 1 {
        let (j, c) = next[i];
        out.extend(c);
        if protected[j] {
            keep.push(out.len());
        }
        out.push(path[j]);
        i = j;
    }
    crate::length_budget::coalesce(out, &keep)
}

#[test]
fn protected_tee_and_shared_barrel() {
    let p = [
        ((0., 0.), 1),
        ((1., 1.), 1),
        ((2., 1.), 1),
        ((2., 1.), 2),
        ((3., 1.), 2),
        ((3., 1.), 1),
        ((4., 0.), 1),
    ];
    let result = smooth_protected(&p, &[1, 2, 3], |_, _, _| true, 1.5);
    assert!(result.windows(3).any(|w| w == &p[1..4]));
    assert_eq!(
        smooth_protected(&p, &[], |_, _, _| true, 1.5),
        vec![p[0], p[6]]
    );
    let long: Vec<_> = (0..40).map(|i| ((i as f64, 0.), 1)).collect();
    assert_eq!(smooth_protected(&long, &[], |_, _, _| true, 1.).len(), 2);
    assert_eq!(
        smooth_protected(&long, &[7, 23], |_, _, _| true, 1.),
        vec![long[0], long[7], long[23], long[39]]
    );
}
#[test]
fn straight_and_diagonal() {
    let p = [(0., 0.), (1., 0.), (2., 0.), (2., 1.), (2., 2.)].map(|a| (a, 1));
    assert_eq!(smooth_protected(&p, &[], |_, _, _| true, 1.).len(), 2);
    assert_eq!(smooth_protected(&p[..3], &[], |_, _, _| true, 1.).len(), 2);
}
