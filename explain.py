"""Module M5: explanation output (Chapter 3, Section 3.8).

Every recommendation carries: (i) the rules passed with the actual numbers, (ii) the four
criterion contributions ordered from largest to smallest, (iii) any defaulted or flagged
data, and (iv) the runner-up alternative for the same lot.  Excluded pairs carry the
failed rule.  The output is deterministic template text, readable by non-technical staff.
"""
from . import CRITERIA

LABEL = {"proximity": "proximity", "urgency": "urgency",
         "shelf_life_slack": "shelf-life slack", "recipient_size": "recipient size"}


def _fact(c, r, ds):
    raw = r["raw"][c]
    if c == "proximity":
        return f"{raw:,.0f} km"
    if c == "urgency":
        return f"IPC phase {raw:g}"
    if c == "shelf_life_slack":
        cap = ds.params["sigma_max"]
        return f"{raw:.1f} days spare" + (" (capped)" if raw >= cap - 1e-9 else "")
    return f"{raw:,.0f} people"


def _name(food):
    return "sorghum/millet" if food == "sorghum_millet" else food.replace("_", " ")


def explain_allocations(result, scored, ds, variant_label, time_critical_priority):
    idx = {(r["lot_id"], r["point_id"]): r for r in scored}
    by_lot = {}
    for r in scored:
        by_lot.setdefault(r["lot_id"], []).append(r)
    H = ds.params["H"]
    b = ds.params["b"]
    out = [f"# Recommendations ({variant_label})", ""]
    for a in result["allocations"]:
        r = idx[(a["lot_id"], a["point_id"])]
        lot, pt = ds.lots[a["lot_id"]], ds.points[a["point_id"]]
        out.append(f"## {a['order']}. Send {a['kg']:,.0f} kg of {_name(lot['food_type'])} "
                   f"from {lot['source_town']} (lot {lot['lot_id']}) to the "
                   f"{pt['district']} {pt['facility_type'].replace('_', ' ')} (point {pt['point_id']})")
        out.append(f"- **Rules passed:** shelf life {lot['shelf_life_days']:g} d against transit "
                   f"{r['transit_days']:.2f} d plus buffer {b:g} d (R1); lot of {lot['quantity_kg']:,.0f} kg "
                   f"against minimum viable {r['qmin_kg']:,.0f} kg (R2); "
                   f"{_name(lot['food_type'])} suits a {pt['facility_type'].replace('_', ' ')} (R3).")
        order = sorted(CRITERIA, key=lambda c: -r["contrib"][c])
        parts = [f"{LABEL[c]} {r['contrib'][c]:.3f} ({_fact(c, r, ds)})" for c in order]
        out.append(f"- **Score {r['score']:.3f}** (rank {r['rank']} of {len(scored)} feasible pairs): "
                   + "; ".join(parts) + ".")
        if time_critical_priority and lot["shelf_life_days"] <= H + 1e-9:
            out.append(f"- **Time-critical lot** (shelf life {lot['shelf_life_days']:g} d <= {H:g} d): "
                       f"allocated before long-life stock.")
        alts = [x for x in by_lot[a["lot_id"]] if x["point_id"] != a["point_id"]]
        if alts:
            alt = alts[0]
            ap = ds.points[alt["point_id"]]
            out.append(f"- **Runner-up for this lot:** {ap['district']} {ap['facility_type'].replace('_', ' ')} "
                       f"({alt['point_id']}), score {alt['score']:.3f}.")
        else:
            out.append("- **Runner-up for this lot:** none; this is its only feasible recipient.")
        flags = ds.flags.get(a["point_id"])
        if flags:
            out.append(f"- **Data flags at {a['point_id']}:** " + "; ".join(flags) + ".")
        out.append("")
    return "\n".join(out)


def explain_leftovers(lots_out, pts_out):
    out = ["# Not allocated", ""]
    if not lots_out:
        out.append("All stock was allocated.")
    for l in lots_out:
        tag = " **[time-critical]**" if l["time_critical"] else ""
        out.append(f"- Lot {l['lot_id']} ({_name(l['food_type'])}, {l['shelf_life_days']:g} d shelf life){tag}: "
                   f"{l['kg_left']:,.0f} kg left. Reason: {l['reason']}.")
    out += ["", "# Unserved demand", ""]
    if not pts_out:
        out.append("All demand points were fully served.")
    for p in pts_out:
        out.append(f"- Point {p['point_id']} ({p['district']}, {p['facility_type'].replace('_', ' ')}, "
                   f"phase {p['urgency']:g}): {p['kg_unserved']:,.0f} kg still needed.")
    return "\n".join(out)
