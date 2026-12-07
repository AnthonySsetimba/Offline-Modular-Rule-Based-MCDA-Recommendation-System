"""Module M3 / Layer 2: weighted multi-criteria scoring (Chapter 3, Section 3.6).

Criteria (raw measure -> direction)
    proximity          road distance d_ij                 -> cost
    urgency            IPC phase U_j                      -> benefit
    shelf_life_slack   min(L_i - t_ij, sigma_max)         -> benefit
    recipient_size     beneficiaries N_j                  -> benefit

Normalisation (Eq. 3.4) is min-max over the FEASIBLE set only.  A criterion with no
spread gets v = 1 for every pair (it neither rewards nor penalises).
Score (Eq. 3.5):  S_ij = sum_k w_k * v_ijk   (F_ij = 1 for every pair passed in).
"""
import math

from . import CRITERIA

COST = {"proximity"}


def raw_values(pair, ds):
    lot, pt = ds.lots[pair["lot_id"]], ds.points[pair["point_id"]]
    sigma_max = ds.params["sigma_max"]
    return {
        "proximity": pair["distance_km"],
        "urgency": pt["urgency"],
        "shelf_life_slack": min(lot["shelf_life_days"] - pair["transit_days"], sigma_max),
        "recipient_size": pt["beneficiaries"],
    }


def normalise(feasible, ds):
    """Attach raw values and normalised values v to each feasible pair (new dicts)."""
    rows = []
    for p in feasible:
        q = dict(p)
        q["raw"] = raw_values(p, ds)
        rows.append(q)
    for c in CRITERIA:
        vals = [r["raw"][c] for r in rows]
        lo, hi = (min(vals), max(vals)) if vals else (0, 0)
        for r in rows:
            r.setdefault("v", {})
            if hi - lo < 1e-12:
                r["v"][c] = 1.0
            elif c in COST:
                r["v"][c] = (hi - r["raw"][c]) / (hi - lo)
            else:
                r["v"][c] = (r["raw"][c] - lo) / (hi - lo)
    return rows


def score_pairs(feasible, ds, weights):
    """Return feasible pairs with score S, contributions, and rank (1 = best).
    Ties break on lot_id then point_id so results are deterministic."""
    rows = normalise(feasible, ds)
    for r in rows:
        r["contrib"] = {c: weights[c] * r["v"][c] for c in CRITERIA}
        r["score"] = sum(r["contrib"].values())
    rows.sort(key=lambda r: (-round(r["score"], 12), r["lot_id"], r["point_id"]))
    for i, r in enumerate(rows, 1):
        r["rank"] = i
    return rows


def rescore(rows, weights):
    """Recompute scores for already-normalised rows under different weights (for sensitivity)."""
    return [sum(weights[c] * r["v"][c] for c in CRITERIA) for r in rows]


def topsis_scores(rows, weights):
    """TOPSIS closeness coefficients (Eq. 3.3) on raw criterion values, vector-normalised.
    Used only as a cross-check on the weighted-sum ranking."""
    if not rows:
        return []
    denom = {c: math.sqrt(sum(r["raw"][c] ** 2 for r in rows)) or 1.0 for c in CRITERIA}
    V = [{c: weights[c] * r["raw"][c] / denom[c] for c in CRITERIA} for r in rows]
    best, worst = {}, {}
    for c in CRITERIA:
        col = [v[c] for v in V]
        best[c], worst[c] = (min(col), max(col)) if c in COST else (max(col), min(col))
    out = []
    for v in V:
        dp = math.sqrt(sum((v[c] - best[c]) ** 2 for c in CRITERIA))
        dm = math.sqrt(sum((v[c] - worst[c]) ** 2 for c in CRITERIA))
        out.append(dm / (dp + dm) if (dp + dm) > 0 else 0.5)
    return out
