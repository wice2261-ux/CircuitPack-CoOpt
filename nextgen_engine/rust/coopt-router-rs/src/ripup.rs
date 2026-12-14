//! Bounded, single-transaction edits. The session sees only committed copper.
use crate::{
    boundary::{self, BoundaryPlan, BoundaryPort},
    distance,
    geometry::{segment_distance, track_points, Bounds, Pad, Pt},
    pathfinder::{FailureCode, Search},
    protocol::*,
    terminal,
    transaction::{ImmutableBase, ObjectId, ObjectKind, Transaction, WorldView},
    views::{pad_key, ElectricalConnectivityView as Graph},
    Group, Session,
};
use serde_json::json;
use std::{
    collections::{BTreeMap, BTreeSet},
    time::{Duration, Instant},
};

#[derive(Default, Debug)]
pub struct RemovalImpact {
    pub disconnected_endpoint_sets: Vec<Vec<String>>,
    pub affected_constraints: BTreeSet<String>,
    pub affected_pairs: BTreeSet<String>,
    pub affected_shared_vias: BTreeSet<ObjectId>,
    pub boundary_connections: Vec<BoundaryPort>,
    pub repair_lower_bound: usize,
}

pub fn compute_removal_impact(
    view: &WorldView,
    candidates: &BTreeSet<ObjectId>,
    window: Bounds,
) -> RemovalImpact {
    analyze(
        view,
        &Graph::new(view),
        &boundary::plan(view, candidates, window),
        candidates,
    )
}

fn analyze(
    view: &WorldView,
    before: &Graph,
    plan: &BoundaryPlan,
    candidates: &BTreeSet<ObjectId>,
) -> RemovalImpact {
    let mut impact = RemovalImpact {
        boundary_connections: plan.ports.clone(),
        ..Default::default()
    };
    let mut neighborhood = candidates.clone();
    for &id in candidates {
        let dep = before.dependencies.removal_impact(id);
        neighborhood.extend(dep.physical_dependents);
        impact.affected_constraints.extend(dep.affected_constraints);
    }
    for o in view
        .visible_objects()
        .into_iter()
        .filter(|o| o.kind == ObjectKind::Via && neighborhood.contains(&o.id))
    {
        let dep = before.dependencies.removal_impact(o.id);
        let removing = candidates.contains(&o.id);
        let has_other_dependents = dep
            .physical_dependents
            .iter()
            .any(|id| !candidates.contains(id));
        if !dep.explicit_users.is_empty()
            || dep.physical_dependents.len() > 2
            || (removing && has_other_dependents)
        {
            impact.affected_shared_vias.insert(o.id);
            impact.affected_constraints.extend(dep.affected_constraints);
        }
    }
    let projected = &plan.projected;
    let mut islands: BTreeMap<usize, BTreeSet<usize>> = BTreeMap::new();
    let roots = projected.terminals();
    let original = before.terminals();
    // Compare each *old* island independently, including partially routed nets.
    for (net, groups) in &before.partition {
        for group in groups {
            let mut split: BTreeMap<usize, Vec<String>> = BTreeMap::new();
            for key in group {
                if let Some(&root) = roots.get(key) {
                    split.entry(root).or_default().push(key.clone());
                }
            }
            if split.len() > 1 {
                impact.affected_constraints.extend(view.constraint_ids(net));
                impact
                    .disconnected_endpoint_sets
                    .extend(split.values().cloned());
            }
            if let Some(root) = group.first().and_then(|key| original.get(key)) {
                islands.entry(*root).or_default().extend(split.keys());
            }
        }
    }
    for port in &plan.ports {
        for root in before.object_roots(port.source_object_id) {
            islands
                .entry(root)
                .or_default()
                .insert(port.external_component_id);
        }
    }
    impact.repair_lower_bound = islands.values().map(|g| g.len().saturating_sub(1)).sum();
    impact.affected_pairs = impact
        .affected_constraints
        .iter()
        .filter_map(|k| k.strip_prefix("diff_pair:").map(str::to_string))
        .collect();
    impact
}

fn publish(run: &mut Session, base: &ImmutableBase) {
    run.tracks.clear();
    run.vias.clear();
    run.ids.clear();
    for o in base.view().visible_objects() {
        match o.kind {
            ObjectKind::Track => run.tracks.push(o.data.clone()),
            ObjectKind::Via => run.vias.push(o.data.clone()),
            _ => continue,
        }
        run.ids.insert(s(&o.data["id"]).to_owned());
    }
    run.world = base.view().routing_world();
    base.publish_ledger(&mut run.escapes);
}

// Use the committed object handles for retained contacts and newly allocated
// handles for stubs. Component numbers are meaningful only inside one graph.
fn obligations(
    before: &Graph,
    plan: &BoundaryPlan,
    stubs: &[ObjectId],
) -> Option<BTreeMap<usize, BTreeSet<ObjectId>>> {
    let mut groups = BTreeMap::<usize, BTreeSet<ObjectId>>::new();
    for &id in &plan.removable {
        let roots = before.object_roots(id);
        if roots.len() != 1 {
            return None;
        }
        let g = groups.entry(*roots.first()?).or_default();
        g.extend(
            before
                .dependencies
                .physical_dependents(id)
                .difference(&plan.removable),
        );
        for (port, &stub) in plan.ports.iter().zip(stubs) {
            if port.source_object_id == id {
                g.insert(stub);
            }
        }
    }
    Some(groups)
}

fn sites(
    view: &WorldView,
    graph: &Graph,
    net: &str,
    window: Option<Bounds>,
) -> BTreeMap<usize, Group> {
    let world = view.routing_world();
    let mut groups = graph.taps(net);
    let roots = graph.terminals();
    for o in view.visible_objects() {
        if let Some(p) = o
            .pad
            .as_ref()
            .filter(|p| p.net == net && !p.layers.is_empty())
        {
            if let Some(&root) = roots.get(&pad_key(p)) {
                groups.entry(root).or_default().extend(terminal(
                    p,
                    &world,
                    rule(view.request(), net),
                ));
            }
        }
    }
    for g in groups.values_mut() {
        g.retain(|&(p, l)| {
            window.is_none_or(|w| w.covers(Bounds(p, p))) && world.route_layer(net, l)
        });
    }
    groups
}

fn bridge(
    run: &mut Session,
    tx: &mut Transaction,
    net: &str,
    from: &Group,
    to: &Group,
    window: Option<Bounds>,
    deadline: Instant,
) -> Option<()> {
    if Instant::now() >= deadline || from.is_empty() || to.is_empty() {
        return None;
    }
    let mut world = tx.view().routing_world();
    world.set_window(window);
    let layers: Vec<_> = run
        .layers
        .iter()
        .copied()
        .filter(|&l| world.route_layer(net, l))
        .collect();
    let r = rule(run.req, net);
    let search = Search {
        world: &world,
        net,
        rule: r,
        layers: &layers,
        pitch: 0.1,
        deadline,
        prices: &run.prices,
        hint: run.req["layer_hints"][net].as_i64(),
        via_limit: 4,
    };
    // NodeLimit already spent the bounded expansion allowance. Preserve its
    // exact failure instead of restarting with a larger label frontier.
    let result = match search.wire(from, to) {
        Err(err)
            if window.is_some()
                && matches!(
                    err.code,
                    FailureCode::ViaBudgetExhausted
                        | FailureCode::OpenSetExhausted
                        | FailureCode::LengthBudgetExceeded
                )
                && Instant::now() < deadline =>
        {
            run.metrics.observe(err.metrics);
            search.wire_s2(from, to, None)
        }
        other => other,
    };
    let path = match result {
        Ok(path) => path,
        Err(err) => {
            run.metrics.observe(err.metrics);
            run.failures.push(json!(err));
            return None;
        }
    };
    run.metrics.observe(path.metrics);
    for (mut obj, via) in run.path_objects(net, &path.vertices, r) {
        // Disjoint routes in the same transaction must not reuse session IDs.
        obj["id"] = serde_json::Value::Null;
        tx.stage_add(
            if via {
                ObjectKind::Via
            } else {
                ObjectKind::Track
            },
            obj,
        )
        .ok()?;
    }
    Some(())
}

fn connect_victim(
    run: &mut Session,
    tx: &mut Transaction,
    victim: &Pad,
    pads: &[&Pad],
    window: Bounds,
    deadline: Instant,
) -> Result<(), &'static str> {
    let net = &victim.net;
    let graph = Graph::on_net(&tx.view(), net);
    let roots = graph.terminals();
    let start = roots[&pad_key(victim)];
    let others: BTreeSet<_> = pads
        .iter()
        .map(|p| roots[&pad_key(p)])
        .filter(|&r| r != start)
        .collect();
    if others.is_empty() {
        return Err("no_connectivity_gain");
    }
    let outer = run.req["local_window"]
        .is_object()
        .then(|| Bounds::parse(&run.req["local_window"]));
    let mut taps = sites(&tx.view(), &graph, net, outer);
    let mut from = taps.remove(&start).ok_or("victim_connect_failed")?;
    let mut to: Group = others
        .iter()
        .filter_map(|k| taps.remove(k))
        .flatten()
        .collect();
    let local = |v: &crate::Vertex| window.covers(Bounds(v.0, v.0));
    let bounds = if from.iter().any(local) && to.iter().any(local) {
        from.retain(local);
        to.retain(local);
        Some(window)
    } else {
        outer
    };
    bridge(run, tx, net, &to, &from, bounds, deadline).ok_or("victim_connect_failed")?;
    let after = Graph::on_net(&tx.view(), net);
    crate::connectivity::gained_endpoint(&graph, &after, victim, pads)
        .then_some(())
        .ok_or("no_connectivity_gain")
}

fn repair(
    run: &mut Session,
    tx: &mut Transaction,
    before: &Graph,
    plan: &BoundaryPlan,
    net: &str,
    window: Bounds,
    victim: Option<(&Pad, &[&Pad])>,
    deadline: Instant,
) -> Result<(), &'static str> {
    let stubs = plan.stage(tx).map_err(|_| "transaction_rejected")?;
    let groups = obligations(before, plan, &stubs).ok_or("non_leaf_blocked")?;
    if let Some((p, pads)) = victim {
        connect_victim(run, tx, p, pads, window, deadline)?;
    }
    for ids in groups.values() {
        // Includes padless stubs and branch tips, which endpoint-only validation
        // cannot protect. Re-evaluate after every bridge (a path may tap a third island).
        for _ in 0..ids.len() {
            if Instant::now() >= deadline {
                return Err("deadline");
            }
            let graph = Graph::on_net(&tx.view(), net);
            let mut roots = BTreeSet::new();
            for &id in ids {
                let components = graph.object_roots(id);
                if components.len() != 1 {
                    return Err("rebridge_failed");
                }
                roots.extend(components);
            }
            if roots.len() < 2 {
                break;
            }
            let mut taps = sites(&tx.view(), &graph, net, Some(window));
            let mut ports = BTreeMap::<usize, Group>::new();
            for (port, &stub) in plan.ports.iter().zip(&stubs) {
                let root = *graph.object_roots(stub).first().ok_or("rebridge_failed")?;
                ports
                    .entry(root)
                    .or_default()
                    .push((port.position, port.layer));
            }
            taps.extend(ports);
            let a = roots.pop_first().ok_or("rebridge_failed")?;
            let from = taps.remove(&a).ok_or("rebridge_failed")?;
            let to: Group = roots
                .iter()
                .filter_map(|r| taps.remove(r))
                .flatten()
                .collect();
            bridge(run, tx, net, &from, &to, Some(window), deadline).ok_or("rebridge_failed")?;
            let after = Graph::on_net(&tx.view(), net);
            if ids
                .iter()
                .flat_map(|&id| after.object_roots(id))
                .collect::<BTreeSet<_>>()
                .len()
                > roots.len()
            {
                return Err("rebridge_failed");
            }
        }
    }
    (Instant::now() < deadline).then_some(()).ok_or("deadline")
}

fn attempt(
    run: &mut Session,
    base: &mut ImmutableBase,
    before: &Graph,
    ids: &BTreeSet<ObjectId>,
    net: &str,
    window: Bounds,
    victim: Option<(&Pad, &[&Pad])>,
    deadline: Instant,
) -> bool {
    let reject = |run: &mut Session, reason: &'static str| {
        let reason = if Instant::now() >= deadline {
            "deadline"
        } else {
            reason
        };
        *run.telemetry.rollbacks.entry(reason).or_default() += 1;
        false
    };
    if Instant::now() >= deadline || before.version != base.view().version() {
        return reject(run, "transaction_rejected");
    }
    let plan = boundary::plan(&base.view(), ids, window);
    if &plan.removable != ids || Instant::now() >= deadline {
        return reject(run, "transaction_rejected");
    }
    let impact = analyze(&base.view(), before, &plan, ids);
    if !impact.affected_pairs.is_empty()
        || !impact.affected_shared_vias.is_disjoint(ids)
        || impact.affected_constraints.iter().any(|k| {
            k.starts_with("decoupling:")
                && before.constraints.get(k).is_some_and(|v| v == "ok")
                && before.constraints.get(k) != plan.projected.constraints.get(k)
        })
    {
        return reject(run, "non_leaf_blocked");
    }
    if impact.repair_lower_bound > 2
        || (victim.is_some()
            && (impact.repair_lower_bound > 1 || !impact.affected_shared_vias.is_disjoint(ids)))
    {
        return reject(run, "non_leaf_blocked");
    }
    if victim.is_none() && impact.repair_lower_bound == 0 && plan.ports.len() == 1 {
        // A dangling entrance has no interior connection to repair.
        return reject(run, "no_connectivity_gain");
    }
    let mut tx = base.begin();
    if let Err(reason) = repair(run, &mut tx, before, &plan, net, window, victim, deadline) {
        tx.rollback();
        return reject(run, reason);
    }
    // commit runs full validation against the untouched baseline.
    if !tx.commit_before(deadline) {
        return reject(run, "transaction_rejected");
    }
    publish(run, base);
    true
}

pub(crate) fn repair_window(
    run: &mut Session,
    targets: &BTreeSet<String>,
    paired: &BTreeSet<&str>,
) {
    let window = Bounds::parse(&run.req["local_window"]);
    let mut base = ImmutableBase::resume(run.req, &run.escapes, Some((&run.tracks, &run.vias)));
    let mut cuts: BTreeMap<String, BTreeSet<ObjectId>> = BTreeMap::new();
    for o in base.view().visible_objects() {
        let net = s(&o.data["net"]);
        if targets.contains(net)
            && !paired.contains(net)
            && boundary::can_remove(o, window)
            && o.kind == ObjectKind::Track
        {
            cuts.entry(net.to_owned()).or_default().insert(o.id);
        }
    }
    for (net, ids) in cuts {
        if Instant::now() >= run.deadline {
            break;
        }
        let before = Graph::new(&base.view());
        attempt(
            run,
            &mut base,
            &before,
            &ids,
            &net,
            window,
            None,
            run.deadline,
        );
    }
}

fn choke_window(run: &Session, p: Pt) -> Bounds {
    let mut b = Bounds::around(p, p, 3.5);
    if run.req["local_window"].is_object() {
        let Bounds((x, y), (u, v)) = Bounds::parse(&run.req["local_window"]);
        // Keep the original stubs and their end caps outside a second cut.
        let inset = run.world.clearance_bound().min(0.1 * (u - x).min(v - y));
        b = Bounds(
            ((b.0 .0).max(x + inset), (b.0 .1).max(y + inset)),
            ((b.1 .0).min(u - inset), (b.1 .1).min(v - inset)),
        );
    }
    // The search checks both exact and writeback-rounded endpoints. Place
    // internal cuts on that lattice so a port cannot round out of its window.
    let Bounds(lo, hi) = b;
    let snapped = Bounds(crate::overlay::rounded(lo), crate::overlay::rounded(hi));
    if snapped.0 .0 < snapped.1 .0
        && snapped.0 .1 < snapped.1 .1
        && run.world.window().is_none_or(|outer| outer.covers(snapped))
    {
        snapped
    } else {
        b
    }
}

pub(crate) fn repair_blocked_endpoints(
    run: &mut Session,
    errors: &BTreeMap<&str, Vec<Pt>>,
    nets: &BTreeMap<&str, Vec<&Pad>>,
    targets: &BTreeSet<String>,
) -> bool {
    if errors.is_empty() || !run.escapes.exits.is_empty() {
        return false;
    }
    let now = Instant::now();
    let deadline =
        now + (run.deadline.saturating_duration_since(now) / 2).min(Duration::from_secs(4));
    let mut hits: BTreeMap<String, Vec<String>> = BTreeMap::new();
    for f in &run.failures {
        for b in arr(&f["top_blockers"]) {
            hits.entry(s(&f["net"]).into())
                .or_default()
                .push(s(&b["object_id"]).into());
        }
    }
    let mut victims: Vec<_> = errors
        .iter()
        .flat_map(|(&n, points)| nets[n].iter().copied().filter(|p| points.contains(&p.p)))
        .collect();
    victims.sort_by_key(|p| !hits.contains_key(&p.net));
    let mut base = ImmutableBase::resume(run.req, &run.escapes, Some((&run.tracks, &run.vias)));
    let mut changed = false;
    let mut cached_graph = None;
    for p in victims {
        if Instant::now() >= deadline {
            break;
        }
        let n = p.net.as_str();
        let paired = |net: &str| {
            base.view()
                .constraint_ids(net)
                .iter()
                .any(|k| k.starts_with("diff_pair:"))
        };
        if paired(n) {
            continue;
        }
        let window = choke_window(run, p.p);
        let mut seen = BTreeSet::new();
        let mut ranked = Vec::new();
        for &l in &p.layers {
            for o in base.view().query_copper(l, window) {
                let net = s(&o.data["net"]);
                if net == n
                    || !targets.contains(net)
                    || !seen.insert(o.id)
                    || !boundary::can_remove(o, window)
                    || paired(net)
                {
                    continue;
                }
                let d = if o.kind == ObjectKind::Via {
                    distance(p.p, xy(&o.data))
                } else {
                    let line = track_points(&o.data);
                    segment_distance(p.p, p.p, line[0], line[1])
                };
                let rank = hits
                    .get(n)
                    .and_then(|h| h.iter().position(|k| o.data["id"] == *k));
                if d <= 1.25 || rank.is_some() {
                    ranked.push((rank.unwrap_or(usize::MAX), d, net.to_owned(), o.id));
                }
            }
        }
        if ranked.is_empty() {
            *run.telemetry
                .rollbacks
                .entry("no_blocker_candidate")
                .or_default() += 1;
            continue;
        }
        ranked.sort_by(|a, b| a.0.cmp(&b.0).then(a.1.total_cmp(&b.1)).then(a.3.cmp(&b.3)));
        let graph = cached_graph.get_or_insert_with(|| Graph::new(&base.view()));
        let roots = graph.terminals();
        if nets[n]
            .iter()
            .all(|q| roots[&pad_key(q)] == roots[&pad_key(p)])
        {
            continue;
        }
        let mut tried = BTreeSet::new();
        for (_, _, net, id) in &ranked {
            if Instant::now() >= deadline || tried.len() >= 2 {
                break;
            }
            if !tried.insert(net) {
                continue;
            }
            let mut ids = BTreeSet::from([*id]);
            // Follow short polyline bends on the same branch, never flood
            // across a junction. Via GC requires both kinds of user to be gone.
            for (_, _, other, next) in &ranked {
                if other == net
                    && ids.len() < 4
                    && graph.dependencies.physical_dependents(*next).len() <= 2
                    && graph
                        .dependencies
                        .physical_dependents(*next)
                        .iter()
                        .any(|a| {
                            ids.contains(a) && graph.dependencies.physical_dependents(*a).len() <= 2
                        })
                {
                    ids.insert(*next);
                }
            }
            for o in base.view().visible_objects().into_iter().filter(|o| {
                o.kind == ObjectKind::Via
                    && o.data["net"] == *net
                    && boundary::can_remove(o, window)
            }) {
                let dep = graph.dependencies.removal_impact(o.id);
                if dep.explicit_users.is_empty()
                    && !dep.physical_dependents.is_empty()
                    && dep.physical_dependents.is_subset(&ids)
                {
                    ids.insert(o.id);
                }
            }
            run.metrics.leaf_ripup_attempts += 1;
            let end = deadline.min(Instant::now() + Duration::from_millis(600));
            if attempt(
                run,
                &mut base,
                graph,
                &ids,
                net,
                window,
                Some((p, &nets[n])),
                end,
            ) {
                run.metrics.leaf_ripup_commits += 1;
                changed = true;
                cached_graph = None;
                break;
            }
            run.metrics.leaf_ripup_rollbacks += 1;
        }
    }
    changed
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::transaction::obs_snapshot;
    use serde_json::Value;

    fn land(key: &str, net: &str, x: f64, y: f64) -> Value {
        json!({"id":key,"designator":key,"x_mm":x,"y_mm":y,"pads":[{
            "pad_id":key,"pad_number":key,"net":net,"width_mm":0.4,"height_mm":0.4}]})
    }
    fn fixture() -> Value {
        let layer = crate::geometry::active(&Value::Null)[0];
        let wall = |x, y, u, v| {
            json!({"kind":"keepout","prohibit_types":["TRACK","VIA"],"layer_ids":[layer],
            "outer_ring_mm":[[x,y],[u,y],[u,v],[x,v]]})
        };
        json!({"board":{"components":[land("left","branch",2.,3.55),land("right","branch",6.,3.55),
            land("pin","bus",4.,3.),land("far","bus",4.,5.)],
            "tracks":[{"id":"old","net":"branch","layer_id":layer,"width_mm":0.2,
                "start_x_mm":2.,"end_x_mm":6.,"start_y_mm":3.55,"end_y_mm":3.55}],
            "geometry_regions":[{"kind":"board_outline","outer_ring_mm":[[0,0],[8,0],[8,7],[0,7]]},
                wall(3.45,2.4,3.6,3.3),wall(4.4,2.4,4.55,3.3),wall(3.6,2.4,4.4,2.55)]},
            "placement":{},"contract":{}})
    }
    fn session(req: &Value) -> Session<'_> {
        let mut run = Session {
            req,
            world: crate::World::new(req),
            tracks: vec![],
            vias: vec![],
            layers: crate::geometry::active(&req["board"]),
            pitch: 0.1,
            deadline: Instant::now() + Duration::from_secs(5),
            prices: vec![],
            escapes: Default::default(),
            metrics: Default::default(),
            telemetry: Default::default(),
            ids: Default::default(),
            failures: vec![
                json!({"net":"bus","top_blockers":[{"object_id":"old","net":"branch"}]}),
            ],
        };
        for t in arr(&req["board"]["tracks"]) {
            run.add(t.clone(), false);
        }
        for v in arr(&req["board"]["vias"]) {
            run.add(v.clone(), true);
        }
        run
    }
    fn track(base: &ImmutableBase) -> ObjectId {
        base.view()
            .visible_objects()
            .into_iter()
            .find(|o| o.kind == ObjectKind::Track)
            .unwrap()
            .id
    }
    #[test]
    fn blocker_hit_repairs_both_nets_atomically() {
        let req = fixture();
        let mut run = session(&req);
        let pads = crate::geometry::pads(&req);
        let nets = BTreeMap::from([
            ("branch", vec![&pads[0], &pads[1]]),
            ("bus", vec![&pads[2], &pads[3]]),
        ]);
        let errors = crate::connectivity::disconnected(&mut run, false, &nets).0;
        assert_eq!(errors.len(), 1);
        assert!(repair_blocked_endpoints(
            &mut run,
            &errors,
            &nets,
            &BTreeSet::from(["branch".into(), "bus".into()])
        ));
        assert_eq!(run.metrics.leaf_ripup_commits, 1);
        assert_eq!(run.metrics.leaf_ripup_attempts, 1);
        assert!(crate::connectivity::disconnected(&mut run, false, &nets)
            .0
            .is_empty());
        assert!(!run.ids.contains("old"));
        assert_eq!(run.tracks[0]["net"], "bus");
        // Replay every emitted track and drill against the exact DFM checker.
        let mut base = ImmutableBase::from_routing(&req, &[], &[]);
        let mut tx = base.begin();
        for t in run.tracks {
            tx.stage_add(ObjectKind::Track, t).unwrap();
        }
        for v in run.vias {
            tx.stage_add(ObjectKind::Via, v).unwrap();
        }
        tx.validate().unwrap();
    }

    #[test]
    fn leaf_repair_inside_a_prior_cut_preserves_both_exterior_stubs() {
        let mut req = fixture();
        req["local_window"] = json!({"min_x_mm":2.6,"max_x_mm":5.4,"min_y_mm":1.,"max_y_mm":6.});
        let mut run = session(&req);
        let targets = BTreeSet::from(["branch".into(), "bus".into()]);
        repair_window(&mut run, &targets, &BTreeSet::new());
        let outside = run.tracks[..2].to_vec();
        let pads = crate::geometry::pads(&req);
        let nets = BTreeMap::from([("bus", vec![&pads[2], &pads[3]])]);
        let errors = crate::connectivity::disconnected(&mut run, false, &nets).0;
        assert!(
            repair_blocked_endpoints(&mut run, &errors, &nets, &targets),
            "{:?}",
            run.failures
        );
        assert!(outside.iter().all(|t| run.tracks.contains(t)));
        let base = ImmutableBase::from_routing(&req, &run.tracks, &run.vias);
        assert!(Graph::new(&base.view())
            .partition
            .values()
            .all(|p| p.len() == 1));
    }

    #[test]
    fn shared_via_and_three_way_trunk_are_not_leaves() {
        let mut req = fixture();
        req["board"]["components"]
            .as_array_mut()
            .unwrap()
            .push(land("tap", "branch", 3., 3.55));
        req["board"]["vias"] = json!([{"id":"shared","net":"branch","x_mm":5.,"y_mm":3.55,
            "diameter_mm":0.6,"drill_mm":0.3,"explicit_users":["owner","reuse"]}]);
        req["contract"]["net_classes"] = json!([{"name":"group","nets":["branch"],"width_mm":0.2}]);
        let mut base = ImmutableBase::new(&req);
        let old = obs_snapshot(&base.view());
        let ids = BTreeSet::from([track(&base)]);
        let window = Bounds((1., 1.), (7., 6.));
        let impact = compute_removal_impact(&base.view(), &ids, window);
        assert_eq!(impact.disconnected_endpoint_sets.len(), 3);
        assert_eq!(impact.repair_lower_bound, 2);
        assert!(impact.affected_constraints.contains("net_class:group"));
        assert_eq!(impact.affected_shared_vias.len(), 1);
        let mut run = session(&req);
        let pads = crate::geometry::pads(&req);
        let end = run.deadline;
        let before = Graph::new(&base.view());
        for candidates in [&ids, &impact.affected_shared_vias] {
            assert!(!attempt(
                &mut run,
                &mut base,
                &before,
                candidates,
                "branch",
                window,
                Some((&pads[2], &[&pads[2], &pads[3]])),
                end
            ));
            assert_eq!(old, obs_snapshot(&base.view()));
        }
    }

    #[test]
    fn failed_displaced_route_restores_original_after_victim_search() {
        let mut req = fixture();
        // No vertical room to go around either endpoint or to drill.
        req["board"]["authorized_via_spans"] = json!([]);
        let mut run = session(&req);
        let mut base = ImmutableBase::new(&req);
        let ids = BTreeSet::from([track(&base)]);
        let old = obs_snapshot(&base.view());
        let pads = crate::geometry::pads(&req);
        let end = run.deadline;
        let window = Bounds((3., 3.4), (5., 3.7));
        let before = Graph::new(&base.view());
        assert!(!attempt(
            &mut run,
            &mut base,
            &before,
            &ids,
            "branch",
            window,
            Some((&pads[2], &[&pads[2], &pads[3]])),
            end
        ));
        assert_eq!(run.telemetry.rollbacks["rebridge_failed"], 1);
        assert!(json!(run.metrics)["expanded_nodes"].as_u64().unwrap() > 0);
        assert_eq!(old, obs_snapshot(&base.view()));
        assert_eq!(run.tracks, arr(&req["board"]["tracks"]));
    }
}
