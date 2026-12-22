//! Reassign a blocked corridor and its displaced routes together. Unlike
//! endpoint-centred rip-up, the seed may be anywhere along a long span.
use crate::{
    boundary,
    geometry::{Bounds, Pad, Pt},
    protocol::{arr, rule, s},
    ripup,
    transaction::ImmutableBase,
    views::{pad_key, ElectricalConnectivityView as Graph},
    Session,
};
use std::{
    collections::{BTreeMap, BTreeSet, VecDeque},
    time::{Duration, Instant},
};

pub(crate) fn repair(
    run: &mut Session,
    errors: &BTreeMap<&str, Vec<Pt>>,
    nets: &BTreeMap<&str, Vec<&Pad>>,
    targets: &BTreeSet<String>,
) -> bool {
    if !run.escapes.exits.is_empty() {
        return false;
    }
    let deadline = run.deadline.min(Instant::now() + Duration::from_secs(2));
    let mut base = ImmutableBase::resume(run.req, &run.escapes, Some((&run.tracks, &run.vias)));
    let before = Graph::new(&base.view());
    let roots = before.terminals();
    let mut attempts = 12;
    for (&net, points) in errors {
        let leased = |base: &ImmutableBase, n: &str| {
            base.view()
                .constraint_ids(n)
                .iter()
                .any(|k| k.starts_with("diff_pair:") || k.starts_with("decoupling:"))
        };
        if leased(&base, net)
            || nets
                .get(net)
                .is_none_or(|pads| pads.iter().any(|p| !roots.contains_key(&pad_key(p))))
        {
            continue;
        }
        for &p in nets[net].iter().filter(|p| points.contains(&p.p)) {
            if Instant::now() >= deadline || attempts == 0 {
                return false;
            }
            let Some(q) = nets[net]
                .iter()
                .copied()
                .filter(|q| roots[&pad_key(q)] != roots[&pad_key(p)])
                .min_by(|a, b| crate::distance(a.p, p.p).total_cmp(&crate::distance(b.p, p.p)))
            else {
                continue;
            };
            let local = Bounds::around(p.p, q.p, 5.);
            let window = if run.req["local_window"].is_object() {
                let outer = Bounds::parse(&run.req["local_window"]);
                if outer.covers(local) {
                    local
                } else {
                    outer
                }
            } else {
                local
            };
            let hits = run
                .search(net, rule(run.req, net), &run.layers, 4)
                .blockers(run.layers.iter().map(|&l| (p.p, q.p, l)).collect());
            if hits.is_empty() {
                continue;
            }
            let mut slots = BTreeMap::<String, BTreeSet<_>>::new();
            for o in base.view().visible_objects() {
                let n = s(&o.data["net"]);
                if n != net
                    && targets.contains(n)
                    && boundary::can_remove(o, window)
                    && !leased(&base, n)
                    && base.view().explicit_users(o.id).is_empty()
                    && (o.kind != crate::transaction::ObjectKind::Via
                        || before.dependencies.physical_dependents(o.id).len() <= 2)
                {
                    slots.entry(n.to_owned()).or_default().insert(o.id);
                }
            }
            if slots.len() < 2 {
                continue;
            }
            let mut seeds = Vec::new();
            for hit in hits {
                if slots.contains_key(&hit.net) && !seeds.contains(&hit.net) {
                    seeds.push(hit.net);
                    if seeds.len() == 4 {
                        break;
                    }
                }
            }
            if seeds.is_empty() {
                continue;
            }
            let mut queue = VecDeque::from([seeds]);
            while let Some(mut chain) = queue.pop_front() {
                if Instant::now() >= deadline || attempts == 0 {
                    return false;
                }
                let ids: BTreeSet<_> = chain
                    .iter()
                    .flat_map(|n| slots[n].iter().copied())
                    .collect();
                if ids.len() > 32 {
                    continue;
                }
                let plan = boundary::plan_subgraph(&base.view(), &ids, window, true);
                if plan.removable != ids
                    || ids.iter().any(|&id| {
                        let dep = before.dependencies.removal_impact(id);
                        !dep.explicit_users.is_empty()
                    })
                {
                    continue;
                }
                let start = run.failures.len();
                for _ in 0..chain.len() {
                    if Instant::now() >= deadline || attempts == 0 {
                        break;
                    }
                    attempts -= 1;
                    if chain.len() >= 2 {
                        run.metrics.multinet_repair_attempts += 1;
                    }
                    let end = deadline.min(Instant::now() + Duration::from_millis(400));
                    let mut tx = base.begin();
                    let order: Vec<_> = chain.iter().map(String::as_str).collect();
                    // Shared repair stages all cuts, connects the victim, then
                    // rebridges every old island including mandatory ports.
                    // A single displacement is only a probe for the next link.
                    if ripup::repair(
                        run,
                        &mut tx,
                        &before,
                        &plan,
                        &order,
                        window,
                        Some((p, &nets[net])),
                        end,
                    )
                    .is_ok()
                        && chain.len() >= 2
                        && tx.commit_before(end)
                    {
                        run.failures.truncate(start);
                        ripup::publish(run, &base);
                        run.metrics.multinet_repair_commits += 1;
                        run.telemetry.swap_chain_commits += 1;
                        return true;
                    }
                    chain.rotate_left(1);
                }
                // A displaced route can itself need another occupied slot.
                // Retry the extended chain from pristine copper, never from
                // the speculative partial transaction.
                let mut seen = BTreeSet::new();
                if chain.len() < 4 {
                    for hit in run.failures[start..]
                        .iter()
                        .flat_map(|f| arr(&f["top_blockers"]))
                    {
                        let n = s(&hit["net"]);
                        if slots.contains_key(n) && !chain.iter().any(|k| k == n) && seen.insert(n)
                        {
                            let mut next = chain.clone();
                            next.push(n.to_owned());
                            queue.push_back(next);
                        }
                    }
                }
                run.failures.truncate(start);
                *run.telemetry
                    .rollbacks
                    .entry("candidate_truncated")
                    .or_default() += 1;
            }
        }
    }
    false
}
