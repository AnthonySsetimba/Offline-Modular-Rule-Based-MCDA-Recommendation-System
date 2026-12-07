"""Module M6: computational checks (Chapter 3, Section 3.9.5).

Implemented here:  C1 constraint integrity   C2 coverage         C3 spoilage exposure
                   C4 optimality gap         C5 weight sensitivity C6 cross-method (TOPSIS)
                   (C8 run time is measured in run_pipeline.py)
NOT implemented yet: C7 parameter sensitivity.
"""
import random

from scipy.stats import kendalltau, spearmanr

from . import CRITERIA, EPS
from .rules import evaluate_pair
from .scoring import rescore, topsis_scores

SEED = 20261101


def c1_constraint_integrity(result, ds):
    """Re-test every recommendation from the raw data, independently of the filter output."""
    violations = []
    sent, got = {}, {}
    for a in result["allocations"]:
        lot, pt = ds.lots[a["lot_id"]], ds.points[a["point_id"]]
        ev = evaluate_pair(lot, pt, ds.dist[(a["lot_id"], a["point_id"])], ds.params, ds.suit)
        if not ev["feasible"]:
            violations.append(f"{a['lot_id']}->{a['point_id']}: {'; '.join(ev['reasons'])}")
        if a["kg"] + EPS < ev["qmin_kg"]:
            violations.append(f"{a['lot_id']}->{a['point_id']}: dispatch below minimum viable quantity")
        sent[a["lot_id"]] = sent.get(a["lot_id"], 0) + a["kg"]
        got[a["point_id"]] = got.get(a["point_id"], 0) + a["kg"]
    for lid, kg in sent.items():
        if kg > ds.lots[lid]["quantity_kg"] + 1e-6:
            violations.append(f"lot {lid} over-allocated")
    for pid, kg in got.items():
        if kg > ds.points[pid]["required_kg"] + 1e-6:
            violations.append(f"point {pid} over-supplied")
    return {"violations": len(violations), "details": violations}


def c2_coverage(result, ds):
    need = sum(p["required_kg"] for p in ds.points.values())
    got = sum(a["kg"] for a in result["allocations"])
    wneed = sum(p["urgency"] * p["required_kg"] for p in ds.points.values())
    wgot = sum(ds.points[a["point_id"]]["urgency"] * a["kg"] for a in result["allocations"])
    return {"demand_kg": need, "allocated_kg": got,
            "coverage": got / need if need else 0.0,
            "urgency_weighted_coverage": wgot / wneed if wneed else 0.0}


def c3_spoilage_exposure(result, ds):
    H = ds.params["H"]
    kg = sum(left for lid, left in result["supply_left"].items()
             if ds.lots[lid]["shelf_life_days"] <= H + EPS)
    total = sum(l["quantity_kg"] for l in ds.lots.values() if l["shelf_life_days"] <= H + EPS)
    return {"time_critical_kg_total": total, "time_critical_kg_unallocated": kg,
            "share_unallocated": (kg / total) if total else 0.0}


def c4_optimality_gap(result, lp):
    opt = lp["objective"]
    return {"greedy_objective": result["objective"], "lp_objective": opt,
            "ratio": (result["objective"] / opt) if opt > 0 else None}


def _topk(scores, k):
    order = sorted(range(len(scores)), key=lambda i: (-scores[i], i))
    return set(order[:k])


def c5_weight_sensitivity(scored, weights, n_random=1000, k=5):
    """Perturb each weight by +/-20% (8 runs) and draw n_random multiplicative perturbations
    (each weight x U[0.8, 1.2]); renormalise; compare rankings with the base ranking."""
    if len(scored) < 3:
        return None
    base = [r["score"] for r in scored]
    k = min(k, len(scored))
    rng = random.Random(SEED)

    def renorm(w):
        s = sum(w.values())
        return {c: w[c] / s for c in CRITERIA}

    variants = []
    for c in CRITERIA:
        for f in (0.8, 1.2):
            w = dict(weights); w[c] *= f
            variants.append(renorm(w))
    one_at_a_time = len(variants)
    for _ in range(n_random):
        variants.append(renorm({c: weights[c] * rng.uniform(0.8, 1.2) for c in CRITERIA}))

    taus, overlaps = [], []
    for w in variants:
        s = rescore(scored, w)
        t = kendalltau(base, s).correlation
        if t == t:                      # skip NaN from constant vectors
            taus.append(t)
        overlaps.append(len(_topk(base, k) & _topk(s, k)) / k)
    return {"runs": len(variants), "one_at_a_time_runs": one_at_a_time, "top_k": k,
            "kendall_tau_mean": sum(taus) / len(taus) if taus else None,
            "kendall_tau_min": min(taus) if taus else None,
            "top_k_overlap_mean": sum(overlaps) / len(overlaps),
            "top_k_overlap_min": min(overlaps)}


def c6_cross_method(scored, weights, k=5):
    if len(scored) < 3:
        return None
    ws = [r["score"] for r in scored]
    ts = topsis_scores(scored, weights)
    rho = spearmanr(ws, ts).correlation
    k = min(k, len(scored))
    return {"spearman_vs_topsis": None if rho != rho else float(rho),
            "top_k": k, "top_k_overlap": len(_topk(ws, k) & _topk(ts, k)) / k}
