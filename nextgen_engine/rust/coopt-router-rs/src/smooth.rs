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
// Greedily pull each span taut. Skipping a layer excursion also removes both redundant vias.
pub fn smooth(path: &[Vertex], legal: impl Fn(i64, Pt, Pt) -> bool) -> Vec<Vertex> {
    let mut out = vec![path[0]];
    let mut i = 0;
    while i + 1 < path.len() {
        let (a, l) = path[i];
        let mut next = i + 1;
        'pull: for j in (i + 2..path.len()).rev() {
            let (b, k) = path[j];
            if k != l {
                continue;
            }
            for c in shortcuts(a, b) {
                if legal(l, a, c) && legal(l, c, b) {
                    if distance(a, c) > 1e-8 && distance(c, b) > 1e-8 {
                        out.push((c, l))
                    }
                    next = j;
                    break 'pull;
                }
            }
        }
        out.push(path[next]);
        i = next;
    }
    out
}
#[test]
fn straight_and_diagonal() {
    let p = [(0., 0.), (1., 0.), (2., 0.), (2., 1.), (2., 2.)].map(|a| (a, 1));
    assert_eq!(smooth(&p, |_, _, _| true).len(), 2);
    assert_eq!(smooth(&p[..3], |_, _, _| true).len(), 2);
}
