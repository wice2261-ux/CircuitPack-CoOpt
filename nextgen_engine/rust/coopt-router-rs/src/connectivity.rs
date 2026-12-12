//! Physical islands for scoring reroute passes. The separate Python auditor
//! also checks artwork after the editor serialization round trip.
use crate::{
    geometry::{segment_distance, track_points, Pad, Pt, Shape},
    protocol::*,
    Session,
};
use std::collections::BTreeMap;
struct Span {
    a: Pt,
    b: Pt,
    r: f64,
    layer: i64,
    id: usize,
}
fn root(parent: &mut [usize], mut i: usize) -> usize {
    while parent[i] != i {
        parent[i] = parent[parent[i]];
        i = parent[i]
    }
    i
}
fn join(parent: &mut [usize], a: usize, b: usize) {
    let x = root(parent, a);
    parent[x] = root(parent, b)
}

pub(crate) fn disconnected<'a>(
    run: &mut Session,
    repair: bool,
    nets: &BTreeMap<&'a str, Vec<&Pad>>,
) -> BTreeMap<&'a str, Vec<Pt>> {
    let mut errors = BTreeMap::new();
    let mut changed = false;
    for (&n, pads) in nets {
        if pads.len() < 2 {
            continue;
        }
        let mut spans = vec![];
        let mut parent: Vec<_> = (0..pads.len()).collect();
        for t in run.tracks.iter().filter(|t| t["net"] == n) {
            let id = parent.len();
            parent.push(id);
            for e in track_points(t).windows(2) {
                spans.push(Span {
                    a: e[0],
                    b: e[1],
                    r: f(&t["width_mm"]) * 0.5,
                    layer: t["layer_id"].as_i64().unwrap(),
                    id,
                })
            }
        }
        for v in run.vias.iter().filter(|v| v["net"] == n) {
            let id = parent.len();
            parent.push(id);
            for &layer in &run.layers {
                if !arr(&v["unused_inner_layers"]).iter().any(|x| x == layer)
                    && (arr(&v["layer_ids"]).is_empty()
                        || arr(&v["layer_ids"]).iter().any(|x| x == layer || x == 12))
                {
                    spans.push(Span {
                        a: xy(v),
                        b: xy(v),
                        r: f(&v["diameter_mm"]) * 0.5,
                        layer,
                        id,
                    })
                }
            }
        }
        let mut zones = BTreeMap::new();
        let mut touch_zone = |parent: &mut Vec<usize>, id, l, p| {
            if let Some(z) = run.world.zone(n, l, p) {
                join(parent, id, *zones.entry((l, z)).or_insert(id))
            }
        };
        for (i, p) in pads.iter().enumerate() {
            for &l in &p.layers {
                touch_zone(&mut parent, i, l, p.p)
            }
        }
        for (i, s) in spans.iter().enumerate() {
            touch_zone(&mut parent, s.id, s.layer, s.a);
            touch_zone(&mut parent, s.id, s.layer, s.b);
            for (j, p) in pads.iter().enumerate() {
                if p.layers.contains(&s.layer)
                    && match &p.shape {
                        Shape::Segment(a, b) => {
                            segment_distance(s.a, s.b, *a, *b) <= p.radius + s.r
                        }
                        Shape::Area(poly) => poly.touches(s.a, s.b, s.r),
                    }
                {
                    join(&mut parent, s.id, j)
                }
            }
            for t in &spans[..i] {
                if t.layer == s.layer && segment_distance(s.a, s.b, t.a, t.b) <= s.r + t.r {
                    join(&mut parent, s.id, t.id)
                }
            }
        }
        let mut islands = BTreeMap::new();
        for i in 0..pads.len() {
            *islands.entry(root(&mut parent, i)).or_insert(0) += 1
        }
        let (&best, &size) = islands.iter().max_by_key(|(_, v)| *v).unwrap();
        if size < pads.len() {
            // One final search between actual copper islands can recover a
            // trapped centre by approaching another edge of the same land.
            if repair
                && !arr(&run.req["contract"]["diff_pairs"])
                    .iter()
                    .any(|v| v["positive_net"] == n || v["negative_net"] == n)
            {
                let rule = rule(run.req, n);
                let mut taps: BTreeMap<usize, crate::Group> = BTreeMap::new();
                for span in &spans {
                    let group = taps.entry(root(&mut parent, span.id)).or_default();
                    crate::sample(group, span.a, span.b, span.layer);
                }
                for (i, p) in pads.iter().enumerate() {
                    let g = taps.entry(root(&mut parent, i)).or_default();
                    if root(&mut parent, i) == best && size > 1 {
                        g.extend(crate::terminal(p));
                    } else {
                        g.extend(land_contacts(run, p, rule))
                    }
                }
                if let Some(mut tree) = taps.remove(&best) {
                    for (other, g) in taps {
                        if !islands.contains_key(&other) || g.is_empty() || tree.is_empty() {
                            continue;
                        }
                        if let Some(path) = run.wire(n, &tree, &g, rule, 4) {
                            tree.extend(path);
                            tree.extend(g);
                            changed = true
                        }
                    }
                }
            }
            errors.insert(
                n,
                pads.iter()
                    .enumerate()
                    .filter_map(|(i, p)| (size < 2 || root(&mut parent, i) != best).then_some(p.p))
                    .collect(),
            );
        }
    }
    if changed {
        disconnected(run, false, nets)
    } else {
        errors
    }
}

fn land_contacts(run: &Session, p: &Pad, rule: Rule) -> crate::Group {
    let mut contacts = crate::terminal(p);
    for d in 0..16 {
        let angle = d as f64 * std::f64::consts::PI / 8.;
        for i in (1..=24).rev() {
            let a = (
                p.p.0 + i as f64 * 0.05 * angle.cos(),
                p.p.1 + i as f64 * 0.05 * angle.sin(),
            );
            let r = rule.width * 0.4;
            let hits = match &p.shape {
                Shape::Segment(c, b) => segment_distance(*c, *b, a, a) < p.radius + r,
                Shape::Area(poly) => poly.touches(a, a, r),
            };
            if hits {
                for &l in &p.layers {
                    if run.world.track(&p.net, l, a, a, rule.width) {
                        contacts.push((a, l))
                    }
                }
                break;
            }
        }
    }
    contacts
}
