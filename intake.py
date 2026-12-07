"""Module M1: intake and validation (Chapter 3, Section 3.4.5).

Rules
-----
* A record missing a CRITICAL field, or holding an invalid value, is rejected and
  written to the rejection log with the reason.
* A missing OPTIONAL field gets a documented default, and the default is FLAGGED so
  that the output can show where the data was thin.

Critical (lots)   : lot_id, source_town, food_type, quantity_kg, shelf_life_days
Critical (points) : point_id, district, facility_type, required_kg
Optional (points) : urgency_ipc  -> district baseline phase (data/districts.csv)
                    beneficiaries -> median for the same facility type in this scenario
Pairs             : a missing distance removes that pair (logged).
"""
import csv
import os
import statistics
from types import SimpleNamespace


def _read(path):
    with open(path, newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def _num(x):
    """Return float or None for blank/invalid."""
    if x is None:
        return None
    x = str(x).strip()
    if x == "":
        return None
    try:
        return float(x)
    except ValueError:
        return None


def load_reference(data_dir):
    """Load parameters, suitability matrix, district baselines, and source towns."""
    d = os.path.join(data_dir, "data")
    params = {r["symbol"]: float(r["value"]) for r in _read(os.path.join(d, "parameters.csv"))}
    suit = {}
    for r in _read(os.path.join(d, "suitability_matrix.csv")):
        food = r["food_type"]
        suit[food] = {k: int(v) for k, v in r.items() if k != "food_type"}
    districts = {r["district"]: int(r["constructed_ipc_phase_baseline"])
                 for r in _read(os.path.join(d, "districts.csv"))}
    towns = {r["town"]: r["region"] for r in _read(os.path.join(d, "source_towns.csv"))}
    return SimpleNamespace(params=params, suit=suit, districts=districts, towns=towns)


def load_scenario(ref, scenario_dir):
    """Read one scenario folder and return a validated Dataset."""
    lots_raw = _read(os.path.join(scenario_dir, "surplus_lots.csv"))
    pts_raw = _read(os.path.join(scenario_dir, "demand_points.csv"))
    dist_raw = _read(os.path.join(scenario_dir, "pair_distances.csv"))

    rejections, flags = [], {}
    facility_types = set(next(iter(ref.suit.values())).keys())

    # ---------------------------------------------------------------- lots
    lots, seen = {}, set()
    for r in lots_raw:
        lid = (r.get("lot_id") or "").strip()
        q, life = _num(r.get("quantity_kg")), _num(r.get("shelf_life_days"))
        food, town = (r.get("food_type") or "").strip(), (r.get("source_town") or "").strip()
        problems = []
        if not lid: problems.append("missing lot_id")
        if lid in seen: problems.append("duplicate lot_id")
        if food not in ref.suit: problems.append(f"unknown or missing food_type '{food}'")
        if town not in ref.towns: problems.append(f"unknown or missing source_town '{town}'")
        if q is None or q <= 0: problems.append("missing or non-positive quantity_kg")
        if life is None or life <= 0: problems.append("missing or non-positive shelf_life_days")
        if problems:
            rejections.append({"record_type": "lot", "id": lid or "(blank)",
                               "reason": "; ".join(problems)})
            continue
        seen.add(lid)
        lots[lid] = {"lot_id": lid, "source_town": town, "region": ref.towns[town],
                     "food_type": food, "quantity_kg": q, "shelf_life_days": life}

    # -------------------------------------------------------------- points
    pts, seen = {}, set()
    for r in pts_raw:
        pid = (r.get("point_id") or "").strip()
        dist = (r.get("district") or "").strip()
        fac = (r.get("facility_type") or "").strip()
        need = _num(r.get("required_kg"))
        problems = []
        if not pid: problems.append("missing point_id")
        if pid in seen: problems.append("duplicate point_id")
        if dist not in ref.districts: problems.append(f"unknown or missing district '{dist}'")
        if fac not in facility_types: problems.append(f"unknown or missing facility_type '{fac}'")
        if need is None or need <= 0: problems.append("missing or non-positive required_kg")
        if problems:
            rejections.append({"record_type": "point", "id": pid or "(blank)",
                               "reason": "; ".join(problems)})
            continue
        seen.add(pid)
        pts[pid] = {"point_id": pid, "district": dist, "facility_type": fac,
                    "required_kg": need,
                    "beneficiaries": _num(r.get("beneficiaries")),
                    "urgency": _num(r.get("urgency_ipc"))}

    # Optional-field defaults (flagged).  Urgency outside 1-5 is treated as invalid -> default.
    ben_by_fac = {}
    for p in pts.values():
        if p["beneficiaries"] is not None and p["beneficiaries"] > 0:
            ben_by_fac.setdefault(p["facility_type"], []).append(p["beneficiaries"])
    all_ben = [b for v in ben_by_fac.values() for b in v]
    for p in pts.values():
        pf = []
        if p["urgency"] is None or not (1 <= p["urgency"] <= 5):
            p["urgency"] = float(ref.districts[p["district"]])
            pf.append(f"urgency defaulted to district baseline phase {p['urgency']:g}")
        if p["beneficiaries"] is None or p["beneficiaries"] <= 0:
            pool = ben_by_fac.get(p["facility_type"]) or all_ben
            if pool:
                p["beneficiaries"] = float(statistics.median(pool))
                src = "facility-type median" if ben_by_fac.get(p["facility_type"]) else "overall median"
                pf.append(f"beneficiaries defaulted to {src} ({p['beneficiaries']:,.0f})")
            else:
                p["beneficiaries"] = 1.0
                pf.append("beneficiaries defaulted to 1 (no data available)")
        if pf:
            flags[p["point_id"]] = pf

    # ------------------------------------------------------------ distances
    dist = {}
    for r in dist_raw:
        d = _num(r.get("distance_km"))
        key = ((r.get("lot_id") or "").strip(), (r.get("point_id") or "").strip())
        if d is not None and d > 0:
            dist[key] = d
    for lid in lots:
        for pid in pts:
            if (lid, pid) not in dist:
                rejections.append({"record_type": "pair", "id": f"{lid}->{pid}",
                                   "reason": "missing or invalid distance_km; pair removed"})

    return SimpleNamespace(lots=lots, points=pts, dist=dist, flags=flags,
                           rejections=rejections, params=ref.params, suit=ref.suit,
                           districts=ref.districts)
