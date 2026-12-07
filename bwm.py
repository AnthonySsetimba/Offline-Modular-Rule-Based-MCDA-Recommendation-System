"""Best-Worst Method weight elicitation (Chapter 3, Section 3.6.3; Rezaei 2015).

For one expert, solve the linear programme

    min xi
    s.t. |w_B - a_Bj * w_j| <= xi,   |w_j - a_jW * w_W| <= xi   for all j
         sum(w) = 1, w >= 0

Consistency ratio CR = xi* / CI(a_BW), CI taken from Rezaei's table (a_BW = 1..9).
Panel weights are combined by the normalised geometric mean.

Weights come from a JSON config (see config/bwm_panel.json).  Three methods:
    "bwm"    : solve BWM per expert, aggregate by geometric mean (default)
    "roc"    : rank-order-centroid fallback from a single ranking (Chapter 3 fallback)
    "fixed"  : weights given directly (for testing / sensitivity runs)

NOTE: the supplied panel file is ILLUSTRATIVE.  Replace it with real expert judgements.
"""
import json
import math

import numpy as np
from scipy.optimize import linprog

from . import CRITERIA

# Consistency index for a_BW = 1..9 (Rezaei, 2015, Table 1)
CI_TABLE = {1: 0.00, 2: 0.44, 3: 1.00, 4: 1.63, 5: 2.30, 6: 3.00, 7: 3.73, 8: 4.47, 9: 5.23}


def solve_bwm(criteria, best, worst, a_best, a_worst):
    """Return dict(weights, xi, cr) for one expert.

    a_best[c]  : preference of the best criterion over c (1-9; a_best[best] = 1)
    a_worst[c] : preference of c over the worst criterion (1-9; a_worst[worst] = 1)
    """
    n = len(criteria)
    if best == worst:
        raise ValueError("best and worst criterion must differ")
    for c in criteria:
        for name, a in (("best-to-others", a_best), ("others-to-worst", a_worst)):
            if not (1 <= a[c] <= 9):
                raise ValueError(f"{name} value for '{c}' must be between 1 and 9, got {a[c]}")
    if a_best[best] != 1 or a_worst[worst] != 1:
        raise ValueError("comparison of a criterion with itself must equal 1")

    ib, iw = criteria.index(best), criteria.index(worst)
    aB = np.array([a_best[c] for c in criteria], dtype=float)
    aW = np.array([a_worst[c] for c in criteria], dtype=float)

    c_obj = np.zeros(n + 1)
    c_obj[-1] = 1.0
    A, b = [], []
    for j in range(n):
        for sign in (1, -1):
            row = np.zeros(n + 1); row[ib] += sign; row[j] -= sign * aB[j]; row[-1] = -1
            A.append(row); b.append(0.0)
            row = np.zeros(n + 1); row[j] += sign; row[iw] -= sign * aW[j]; row[-1] = -1
            A.append(row); b.append(0.0)
    A_eq = [np.r_[np.ones(n), 0.0]]
    res = linprog(c_obj, A_ub=np.array(A), b_ub=np.array(b), A_eq=np.array(A_eq), b_eq=[1.0],
                  bounds=[(0, None)] * (n + 1), method="highs")
    if not res.success:
        raise RuntimeError(f"BWM linear programme failed: {res.message}")
    w, xi = res.x[:n], float(res.x[-1])
    a_bw = int(round(a_best[worst]))
    ci = CI_TABLE[a_bw]
    cr = (xi / ci) if ci > 0 else (0.0 if xi < 1e-9 else float("inf"))
    return {"weights": {c: float(w[i]) for i, c in enumerate(criteria)}, "xi": xi, "cr": cr}


def roc_weights(order):
    """Rank-order-centroid weights for a list of criteria from most to least important."""
    n = len(order)
    return {c: sum(1.0 / i for i in range(k + 1, n + 1)) / n for k, c in enumerate(order)}


def geometric_mean_weights(weight_dicts, criteria):
    g = {c: math.exp(sum(math.log(max(w[c], 1e-12)) for w in weight_dicts) / len(weight_dicts))
         for c in criteria}
    s = sum(g.values())
    return {c: g[c] / s for c in criteria}


def load_weights(config_path, cr_threshold=None):
    """Read the panel config and return a result dict with weights and a full audit trail."""
    with open(config_path, encoding="utf-8") as f:
        cfg = json.load(f)
    criteria = cfg.get("criteria", CRITERIA)
    if sorted(criteria) != sorted(CRITERIA):
        raise ValueError(f"criteria must be exactly {CRITERIA}")
    method = cfg.get("method", "bwm")
    thr = cr_threshold if cr_threshold is not None else cfg.get("cr_threshold", 0.25)
    out = {"method": method, "status": cfg.get("status", ""), "criteria": criteria,
           "cr_threshold": thr, "experts": [], "warnings": []}

    if method == "fixed":
        w = cfg["weights"]
        s = sum(w[c] for c in criteria)
        out["weights"] = {c: w[c] / s for c in criteria}
    elif method == "roc":
        out["weights"] = roc_weights(cfg["ranking"])
        out["ranking"] = cfg["ranking"]
    elif method == "bwm":
        ws = []
        for e in cfg["experts"]:
            r = solve_bwm(criteria, e["best"], e["worst"], e["best_to_others"], e["others_to_worst"])
            r["id"] = e["id"]; r["best"] = e["best"]; r["worst"] = e["worst"]
            if r["cr"] > thr:
                out["warnings"].append(
                    f"expert {e['id']}: consistency ratio {r['cr']:.3f} exceeds {thr}; "
                    f"ask the expert to revisit the judgements")
            out["experts"].append(r)
            ws.append(r["weights"])
        out["weights"] = geometric_mean_weights(ws, criteria)
        out["spread"] = {c: {"min": min(w[c] for w in ws), "max": max(w[c] for w in ws),
                             "sd": float(np.std([w[c] for w in ws]))} for c in criteria}
    else:
        raise ValueError(f"unknown weight method '{method}'")
    return out
