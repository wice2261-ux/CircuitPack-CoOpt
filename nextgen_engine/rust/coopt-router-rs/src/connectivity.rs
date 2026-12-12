//! Score and repair only certified islands of the visible routing.
use crate::{
    geometry::{segment_distance, Pad, Pt, Shape},
    protocol::*,
    transaction::ImmutableBase,
    views::{pad_key, ElectricalConnectivityView},
    Session,
};
use std::collections::BTreeMap;
pub(crate) fn disconnected<'a>(
    run: &mut Session,
    repair: bool,
    nets: &BTreeMap<&'a str, Vec<&Pad>>,
) -> (BTreeMap<&'a str, Vec<Pt>>, usize) {
    let base = ImmutableBase::from_routing(run.req, &run.tracks, &run.vias);
    let view = ElectricalConnectivityView::new(&base.view());
    let terminals = view.terminals();
    let mut errors = BTreeMap::new();
    let mut changed = false;
    for (&n, pads) in nets {
        if pads.len() < 2 {
            continue;
        }
        let roots: Vec<_> = pads.iter().map(|p| terminals[&pad_key(p)]).collect();
        let mut islands = BTreeMap::new();
        for i in 0..pads.len() {
            *islands.entry(roots[i]).or_insert(0) += 1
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
                let mut taps = view.taps(n);
                for (i, p) in pads.iter().enumerate() {
                    let g = taps.entry(roots[i]).or_default();
                    if roots[i] == best && size > 1 {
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
                    .filter_map(|(i, p)| (size < 2 || roots[i] != best).then_some(p.p))
                    .collect(),
            );
        }
    }
    if changed {
        disconnected(run, false, nets)
    } else {
        let failed = view
            .constraints
            .iter()
            .filter(|(id, state)| {
                (id.starts_with("diff_pair:") || id.starts_with("decoupling:"))
                    && state.as_str() != "ok"
            })
            .count();
        (errors, failed)
    }
}

fn land_contacts(run: &Session, p: &Pad, rule: Rule) -> crate::Group {
    let mut contacts = crate::terminal(p);
    let net = run.world.bind(&p.net);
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
                    if run.world.validate_track(net, l, a, a, rule.width) {
                        contacts.push((a, l))
                    }
                }
                break;
            }
        }
    }
    contacts
}
