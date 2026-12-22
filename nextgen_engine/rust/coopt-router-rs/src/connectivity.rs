//! Score and repair only certified islands of the visible routing.
use crate::{
    geometry::{Pad, Pt},
    protocol::*,
    transaction::ImmutableBase,
    views::{pad_key, ElectricalConnectivityView},
    Session,
};
use std::collections::BTreeMap;
use std::time::{Duration, Instant};

/// Require a strict gain in the victim's original certain island. Other
/// islands may already be joined on an incomplete net.
pub(crate) fn gained_endpoint(
    before: &ElectricalConnectivityView,
    after: &ElectricalConnectivityView,
    victim: &Pad,
    pads: &[&Pad],
) -> bool {
    let (old, new) = (before.terminals(), after.terminals());
    let key = pad_key(victim);
    pads.iter().any(|p| {
        let other = pad_key(p);
        old[&key] != old[&other] && new[&key] == new[&other]
    })
}

pub(crate) fn disconnected<'a>(
    run: &mut Session,
    repair: bool,
    nets: &BTreeMap<&'a str, Vec<&Pad>>,
) -> (BTreeMap<&'a str, Vec<Pt>>, usize) {
    let base = ImmutableBase::from_routing(run.req, &run.tracks, &run.vias);
    let view = ElectricalConnectivityView::new(&base.view());
    run.metrics.plane_islands_verified = view.plane_islands;
    run.metrics.plane_splits_detected = run.metrics.plane_splits_detected.max(view.plane_splits);
    let terminals = view.terminals();
    let mut errors = BTreeMap::new();
    let mut changed = false;
    let pairs = arr(&run.req["contract"]["diff_pairs"]);
    let paired = |net: &str| {
        pairs.iter().any(|p| {
            p["intent_status"] != "ambiguous"
                && (p["positive_net"] == net || p["negative_net"] == net)
        })
    };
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
            if repair && !paired(n) {
                let rule = rule(run.req, n);
                let mut taps = view.taps(n);
                for (i, p) in pads.iter().enumerate() {
                    let g = taps.entry(roots[i]).or_default();
                    g.extend(crate::terminal(p, &run.world, rule));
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
    // Retry the complete pair atomically against the final certified islands.
    // A lane may only be patched inside this paired transaction.
    if repair && errors.keys().any(|n| paired(n)) && Instant::now() < run.deadline {
        let lands: Vec<_> = nets
            .iter()
            .filter(|(n, _)| paired(n))
            .flat_map(|(_, pads)| pads.iter().copied().cloned())
            .collect();
        let started = Instant::now();
        let crate::diff_pair::RouteOutput {
            tracks,
            vias,
            dp_failures,
            dp_diagnostics,
            ..
        } = crate::diff_pair::route(
            run.req,
            &run.world,
            &lands,
            &run.tracks,
            &run.vias,
            run.deadline
                .min(Instant::now() + Duration::from_millis(400)),
        );
        run.telemetry.dp_elapsed_ms += started.elapsed().as_secs_f64() * 1000.;
        run.telemetry.dp_diagnostics.extend(dp_diagnostics);
        run.failures.extend(dp_failures);
        changed |= !tracks.is_empty() || !vias.is_empty();
        for track in tracks {
            run.add(track, false);
        }
        for via in vias {
            run.add(via, true);
        }
    }
    if changed {
        disconnected(run, false, nets)
    } else {
        // Only report lengths measured on the final certain partition.
        run.failures.retain(|f| f["code"] != "LengthBudgetExceeded");
        let caps = arr(&run.req["contract"]["decoupling"]);
        let in_scope = |cap: &serde_json::Value| {
            ["cap_endpoint", "target_endpoint"]
                .iter()
                .all(|&key| nets.contains_key(s(&cap[key]["net"])))
        };
        for (i, d, limit) in view.over_length {
            let cap = &caps[i];
            if !in_scope(cap) {
                continue;
            }
            run.failure(
                s(&cap["cap_endpoint"]["net"]),
                crate::FailureCode::LengthBudgetExceeded,
            );
            let f = run.failures.last_mut().unwrap();
            f["constraint_id"] = format!("decoupling:{i}").into();
            f["length_mm"] = d.into();
            f["limit_mm"] = limit.into();
        }
        let failed = caps
            .iter()
            .enumerate()
            .filter(|(_, cap)| in_scope(cap))
            .map(|(i, _)| format!("decoupling:{i}"))
            .chain(
                pairs
                    .iter()
                    .filter(|pair| {
                        ["positive_net", "negative_net"]
                            .iter()
                            .all(|&key| nets.contains_key(s(&pair[key])))
                    })
                    .map(|pair| format!("diff_pair:{}", s(&pair["name"]))),
            )
            .filter(|id| view.constraints.get(id).is_some_and(|state| state != "ok"))
            .count();
        (errors, failed)
    }
}
