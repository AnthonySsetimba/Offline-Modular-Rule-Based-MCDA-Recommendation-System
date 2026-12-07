"""Module M4 / Layer 3: assignment-style ranking (Chapter 3, Section 3.7).

Greedy allocation (transparent, primary)
    1. take the scored feasible pairs
    2. order: pairs from TIME-CRITICAL lots first (shelf life <= H), then the rest;
       inside each group by descending score   [time_critical_priority=True -> variant V3]
       (priority off -> pure score order       -> variant V3')
    3. a_ij = min(remaining lot, remaining need)
    4. if a_ij >= m_ij record it and update both remainders
    5. repeat until no pair remains

Linear-programming benchmark (Eq. 3.6)
    max sum S_ij x_ij   s.t.  sum_j x_ij <= Q_i,  sum_i x_ij <= D_j,  x >= 0
    The minimum-dispatch rule is relaxed so the problem stays a linear programme.
"""
import numpy as np
from scipy.optimize import linprog

from . import EPS


def greedy_allocate(scored, ds, time_critical_priority=True, tc_order="score"):
    """tc_order: how time-critical pairs are ordered among themselves.
        "score"       (default, as specified in Chapter 3): by descending score
        "shelf_life"  (extension): least remaining shelf life first, then by score.
    Chapter 3 specifies "score".  A run on the constructed dataset showed that it can serve a
    4-day lot ahead of a 2-day lot when both compete for the same recipient; "shelf_life"
    avoids that.  Keep the default unless you amend Chapter 3."""
    if tc_order not in ("score", "shelf_life"):
        raise ValueError("tc_order must be 'score' or 'shelf_life'")
    H = ds.params["H"]
    supply = {lid: l["quantity_kg"] for lid, l in ds.lots.items()}
    demand = {pid: p["required_kg"] for pid, p in ds.points.items()}

    def key(r):
        life = ds.lots[r["lot_id"]]["shelf_life_days"]
        tc = life <= H + EPS
        group = 0 if (time_critical_priority and tc) else 1
        sub = life if (group == 0 and tc_order == "shelf_life") else 0
        return (group, sub, -round(r["score"], 12), r["lot_id"], r["point_id"])

    ordered = sorted(scored, key=key)
    allocations = []
    for r in ordered:
        a = min(supply[r["lot_id"]], demand[r["point_id"]])
        if a > EPS and a + EPS >= r["qmin_kg"]:
            allocations.append({"order": len(allocations) + 1, "lot_id": r["lot_id"],
                                "point_id": r["point_id"], "kg": a, "score": r["score"],
                                "pair_rank": r["rank"]})
            supply[r["lot_id"]] -= a
            demand[r["point_id"]] -= a
    return {"allocations": allocations, "supply_left": supply, "demand_left": demand,
            "objective": sum(a["kg"] * a["score"] for a in allocations)}


def lp_benchmark(scored, ds):
    """Optimal value of the relaxed transportation problem, with its solution."""
    if not scored:
        return {"objective": 0.0, "x": {}}
    c = -np.array([r["score"] for r in scored])
    lots, pts = list(ds.lots), list(ds.points)
    A, b = [], []
    for lid in lots:
        A.append([1.0 if r["lot_id"] == lid else 0.0 for r in scored]); b.append(ds.lots[lid]["quantity_kg"])
    for pid in pts:
        A.append([1.0 if r["point_id"] == pid else 0.0 for r in scored]); b.append(ds.points[pid]["required_kg"])
    res = linprog(c, A_ub=np.array(A), b_ub=np.array(b), bounds=[(0, None)] * len(scored), method="highs")
    if not res.success:
        raise RuntimeError(f"LP benchmark failed: {res.message}")
    x = {(r["lot_id"], r["point_id"]): float(v) for r, v in zip(scored, res.x) if v > 1e-6}
    return {"objective": float(-res.fun), "x": x}


def unallocated_report(result, scored, excluded, ds):
    """Why does each lot still have stock, and which points are unserved?"""
    by_lot = {}
    for r in scored:
        by_lot.setdefault(r["lot_id"], []).append(r)
    excl_by_lot = {}
    for e in excluded:
        excl_by_lot.setdefault(e["lot_id"], []).append(e)
    lots_out = []
    for lid, left in result["supply_left"].items():
        if left <= EPS:
            continue
        feas = by_lot.get(lid, [])
        if not feas:
            counts = {}
            for e in excl_by_lot.get(lid, []):
                for tag in ("R1", "R2", "R3"):
                    if not e[tag]:
                        counts[tag] = counts.get(tag, 0) + 1
            why = ("no feasible recipient; every pair failed at least one rule "
                   f"(failures: {', '.join(f'{k} x{v}' for k, v in sorted(counts.items())) or 'no distances available'})")
        else:
            open_pts = [r for r in feas if result["demand_left"][r["point_id"]] > EPS]
            if not open_pts:
                why = "all feasible recipients are already filled"
            else:
                bits = [f"{r['point_id']} still needs {result['demand_left'][r['point_id']]:,.0f} kg "
                        f"but the minimum viable dispatch is {r['qmin_kg']:,.0f} kg" for r in open_pts[:3]]
                why = ("remaining need at the feasible recipients is below the minimum viable quantity ("
                       + "; ".join(bits) + ")")
        lots_out.append({"lot_id": lid, "food_type": ds.lots[lid]["food_type"],
                         "kg_left": left, "time_critical": ds.lots[lid]["shelf_life_days"] <= ds.params["H"] + EPS,
                         "shelf_life_days": ds.lots[lid]["shelf_life_days"], "reason": why})
    pts_out = [{"point_id": pid, "district": ds.points[pid]["district"],
                "facility_type": ds.points[pid]["facility_type"], "kg_unserved": left,
                "urgency": ds.points[pid]["urgency"]}
               for pid, left in result["demand_left"].items() if left > EPS]
    return lots_out, pts_out
