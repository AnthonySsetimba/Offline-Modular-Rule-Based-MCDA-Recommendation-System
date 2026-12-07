"""Module M2 / Layer 1: rule-based filtering (Chapter 3, Section 3.5).

Transit time   t_ij = d_ij / (v * h) + tau                                  (Eq. 3.1)
R1 shelf life  L_i >= t_ij + b
R2 quantity    Q_i >= m_ij,  m_ij = max(m_disp, rho * D_j)
R3 food type   Phi(food_i, facility_j) = 1
F_ij = R1 * R2 * R3                                                          (Eq. 3.2)

The rules are non-compensatory: a pair that fails any rule never reaches scoring.
Every failed rule is recorded with the actual numbers so M5 can explain the exclusion.
"""
from . import EPS


def evaluate_pair(lot, pt, d_km, params, suit):
    v, h, tau, b = params["v"], params["h"], params["tau"], params["b"]
    m_disp, rho = params["m_disp"], params["rho"]
    t = d_km / (v * h) + tau
    qmin = max(m_disp, rho * pt["required_kg"])
    r1 = lot["shelf_life_days"] + EPS >= t + b
    r2 = lot["quantity_kg"] + EPS >= qmin
    r3 = suit[lot["food_type"]][pt["facility_type"]] == 1
    reasons = []
    if not r1:
        reasons.append(f"R1 shelf life {lot['shelf_life_days']:g} d < transit {t:.2f} d + buffer {b:g} d")
    if not r2:
        reasons.append(f"R2 lot quantity {lot['quantity_kg']:,.0f} kg < minimum viable {qmin:,.0f} kg")
    if not r3:
        reasons.append(f"R3 {lot['food_type']} not suitable for {pt['facility_type']}")
    return {"lot_id": lot["lot_id"], "point_id": pt["point_id"], "distance_km": d_km,
            "transit_days": t, "qmin_kg": qmin, "R1": r1, "R2": r2, "R3": r3,
            "feasible": r1 and r2 and r3, "reasons": reasons}


def filter_pairs(ds):
    """Evaluate every lot x point pair that has a distance. Returns (all_pairs, feasible, excluded)."""
    pairs = []
    for lid, lot in ds.lots.items():
        for pid, pt in ds.points.items():
            d = ds.dist.get((lid, pid))
            if d is None:
                continue
            pairs.append(evaluate_pair(lot, pt, d, ds.params, ds.suit))
    feasible = [p for p in pairs if p["feasible"]]
    excluded = [p for p in pairs if not p["feasible"]]
    return pairs, feasible, excluded
