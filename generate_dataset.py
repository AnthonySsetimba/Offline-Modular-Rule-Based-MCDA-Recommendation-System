#!/usr/bin/env python3
"""
generate_dataset.py
Constructed dataset for: A Modular Rule-Based MCDA Recommendation Architecture
for the Food Surplus-Hunger Paradox: A Karamoja Case Study (S. Anthony, UCU).

Writes the baseline tables and five scenarios (A-E, Chapter 3 Table 3.x) to
the folder that contains this script. Uses only the Python standard library.
Fixed seed => identical output on every run.

    python3 generate_dataset.py

IMPORTANT: every quantity, shelf life, IPC phase, beneficiary count and facility
below is CONSTRUCTED by the author for demonstration. Town and district names
are real places; their coordinates are approximate; distances are estimates
(great-circle x circuity factor), to be replaced with road-mapping values.
"""
import csv, math, random, os

SEED = 20261101
HERE = os.path.dirname(os.path.abspath(__file__))
CIRCUITY = 1.40          # road distance ~ great-circle distance x 1.40
rng = random.Random(SEED)

# ----------------------------------------------------------------- places
# (name, region, lat, lon) -- approximate centroids
SOURCE_TOWNS = [
    ("Soroti",     "Teso",  1.7150, 33.6110),
    ("Kumi",       "Teso",  1.4617, 33.9361),
    ("Serere",     "Teso",  1.4994, 33.5497),
    ("Katakwi",    "Teso",  1.9136, 33.9667),
    ("Mbale",      "Elgon", 1.0804, 34.1753),
    ("Sironko",    "Elgon", 1.2300, 34.1800),
    ("Kapchorwa",  "Elgon", 1.4000, 34.4500),
]
# (district, lat, lon, baseline constructed IPC-style phase 1-5)
DISTRICTS = [
    ("Moroto",        2.5339, 34.6667, 4),
    ("Kaabong",       3.5167, 34.1333, 4),
    ("Kotido",        3.0066, 34.1112, 4),
    ("Karenga",       3.4500, 33.8500, 4),
    ("Napak",         2.3300, 34.2500, 3),
    ("Nakapiripirit", 1.9167, 34.7833, 4),
    ("Amudat",        1.9500, 34.9500, 3),
    ("Nabilatuk",     2.0667, 34.5333, 3),
    ("Abim",          2.7064, 33.6772, 3),
]
FOODS = ["maize_grain", "sorghum_millet", "beans", "cassava_flour",
         "fresh_vegetables", "fresh_fruit"]
FACILITIES = ["school", "distribution_centre", "health_facility"]
PERISHABLE = {"fresh_vegetables", "fresh_fruit"}

# ------------------------------------------------------- baseline surplus lots
# lot_id, source_town, food_type, quantity_kg, shelf_life_days
LOTS = [
    ("L01", "Soroti",    "maize_grain",      24000, 120),
    ("L02", "Soroti",    "sorghum_millet",    9000, 150),
    ("L03", "Kumi",      "maize_grain",      15000, 100),
    ("L04", "Serere",    "beans",             7000, 110),
    ("L05", "Katakwi",   "sorghum_millet",    6000, 140),
    ("L06", "Kumi",      "fresh_vegetables",  3500,   4),
    ("L07", "Serere",    "fresh_fruit",       2500,   6),
    ("L08", "Mbale",     "maize_grain",      20000, 130),
    ("L09", "Mbale",     "beans",            10000, 120),
    ("L10", "Sironko",   "cassava_flour",     8000,  90),
    ("L11", "Sironko",   "fresh_vegetables",  3000,   2),
    ("L12", "Kapchorwa", "beans",             6000, 100),
    ("L13", "Kapchorwa", "maize_grain",      12000, 110),
    ("L14", "Katakwi",   "cassava_flour",     5000,  75),
]
# ------------------------------------------------------ baseline demand points
# point_id, district, facility_type, required_kg, beneficiaries
POINTS = [
    ("P01", "Moroto",        "distribution_centre", 18000, 14000),
    ("P02", "Moroto",        "school",               3000,  1800),
    ("P03", "Kaabong",       "distribution_centre", 15000, 11000),
    ("P04", "Kaabong",       "health_facility",      2500,   700),
    ("P05", "Kotido",        "distribution_centre", 14000, 10000),
    ("P06", "Kotido",        "school",               3500,  2200),
    ("P07", "Karenga",       "distribution_centre",  9000,  6000),
    ("P08", "Karenga",       "health_facility",      2000,   500),
    ("P09", "Napak",         "distribution_centre",  8000,  6500),
    ("P10", "Napak",         "school",               2800,  1600),
    ("P11", "Nakapiripirit", "distribution_centre", 11000,  8500),
    ("P12", "Nakapiripirit", "health_facility",      2200,   650),
    ("P13", "Amudat",        "distribution_centre",  7000,  5000),
    ("P14", "Amudat",        "school",               2500,  1400),
    ("P15", "Nabilatuk",     "distribution_centre",  6500,  4800),
    ("P16", "Nabilatuk",     "health_facility",      1800,   450),
    ("P17", "Abim",          "distribution_centre",  8000,  6000),
    ("P18", "Abim",          "school",               3000,  1900),
]
PARAMS = [  # name, symbol, value, unit, note
    ("avg_speed", "v", 35, "km/h", "starting value; calibrate with logistics expert"),
    ("driving_hours_per_day", "h", 8, "hours", "single-driver day"),
    ("handling_allowance", "tau", 0.5, "days", "loading and unloading"),
    ("shelf_life_buffer", "b", 1, "days", "margin for delay"),
    ("min_dispatch", "m_disp", 500, "kg", "smallest practical dispatch; calibrate"),
    ("min_share_of_need", "rho", 0.10, "fraction", "avoids trivial matches"),
    ("slack_cap", "sigma_max", 30, "days", "caps shelf-life slack in scoring"),
    ("time_critical_horizon", "H", 7, "days", "lots with shelf life <= H are time-critical"),
]

# ------------------------------------------------------------------ helpers
def haversine(lat1, lon1, lat2, lon2):
    R = 6371.0
    p1, p2 = math.radians(lat1), math.radians(lat2)
    dphi, dl = p2 - p1, math.radians(lon2 - lon1)
    a = math.sin(dphi/2)**2 + math.cos(p1)*math.cos(p2)*math.sin(dl/2)**2
    return 2 * R * math.asin(math.sqrt(a))

def r5(x):
    return int(5 * round(x / 5.0))

def write(path, header, rows):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(header)
        w.writerows(rows)

town_xy = {t[0]: (t[2], t[3]) for t in SOURCE_TOWNS}
town_region = {t[0]: t[1] for t in SOURCE_TOWNS}
dist_xy = {d[0]: (d[1], d[2]) for d in DISTRICTS}
dist_ipc = {d[0]: d[3] for d in DISTRICTS}

# town x district base distance
base_dist = {}
for t in SOURCE_TOWNS:
    for d in DISTRICTS:
        gc = haversine(t[2], t[3], d[1], d[2])
        base_dist[(t[0], d[0])] = r5(gc * CIRCUITY)

# facility-specific offset (km) so facilities in one district differ slightly
point_offset = {p[0]: rng.choice([-10, -5, 0, 5, 10, 15, 20]) for p in POINTS}

def pair_distance(town, point):
    pid, dist = point[0], point[1]
    return max(10, base_dist[(town, dist)] + point_offset[pid])

# ------------------------------------------------------ static reference files
write(os.path.join(HERE, "data", "source_towns.csv"),
      ["town", "region", "lat_approx", "lon_approx"], SOURCE_TOWNS)
write(os.path.join(HERE, "data", "districts.csv"),
      ["district", "lat_approx", "lon_approx", "constructed_ipc_phase_baseline"], DISTRICTS)
write(os.path.join(HERE, "data", "distance_town_district_km.csv"),
      ["town"] + [d[0] for d in DISTRICTS],
      [[t[0]] + [base_dist[(t[0], d[0])] for d in DISTRICTS] for t in SOURCE_TOWNS])
supp = []
for f in FOODS:
    supp.append([f] + [0 if (f in PERISHABLE and fac == "distribution_centre") else 1
                       for fac in FACILITIES])
write(os.path.join(HERE, "data", "suitability_matrix.csv"),
      ["food_type"] + FACILITIES, supp)
write(os.path.join(HERE, "data", "parameters.csv"),
      ["parameter", "symbol", "value", "unit", "note"], PARAMS)

# --------------------------------------------------------------- scenarios
LOT_H = ["lot_id", "source_town", "region", "food_type", "quantity_kg", "shelf_life_days"]
PT_H = ["point_id", "district", "facility_type", "required_kg", "beneficiaries", "urgency_ipc"]

def make_lots(lots):
    return [[l[0], l[1], town_region[l[1]], l[2], l[3], l[4]] for l in lots]

def make_points(points, ipc_override=None):
    out = []
    for p in points:
        ipc = dist_ipc[p[1]] if not ipc_override else ipc_override[p[0]]
        out.append([p[0], p[1], p[2], p[3], p[4], ipc])
    return out

def scale_lots(lots, target_total):
    tot = sum(l[3] for l in lots)
    k = target_total / tot
    out = []
    for l in lots:
        q = max(500, int(round(l[3] * k / 100.0)) * 100)
        out.append((l[0], l[1], l[2], q, l[4]))
    return out

TOTAL_DEMAND = sum(p[3] for p in POINTS)
scenarios = {}

# A. Baseline
scenarios["A_baseline"] = (list(LOTS), make_points(POINTS), "Supply ~ demand")

# B. Scarcity: supply = 40% of demand, same mix
scenarios["B_scarcity"] = (scale_lots(LOTS, 0.40 * TOTAL_DEMAND), make_points(POINTS),
                           "Supply = 40% of demand")

# C. High competition: 5 lots only, 60% of demand, more urgent points
keepC = ["L01", "L03", "L08", "L09", "L06"]
lotsC = scale_lots([l for l in LOTS if l[0] in keepC], 0.60 * TOTAL_DEMAND)
ipcC = {}
for p in POINTS:
    base = dist_ipc[p[1]]
    if p[2] == "distribution_centre" and base == 4:
        ipcC[p[0]] = 5          # hypothetical stress, not a real classification
    elif base == 3:
        ipcC[p[0]] = 4
    else:
        ipcC[p[0]] = base
scenarios["C_high_competition"] = (lotsC, make_points(POINTS, ipcC),
                                   "5 lots, 60% of demand, most points at phase 4-5")

# D. Perishable-heavy: convert 5 lots to perishables -> 8 of 14 lots <= 7 days
convD = ["L02", "L04", "L09", "L12", "L14"]
lotsD = []
for l in LOTS:
    if l[0] in convD:
        food = rng.choice(["fresh_vegetables", "fresh_fruit"])
        life = rng.randint(2, 7)
        lotsD.append((l[0], l[1], food, min(l[3], 6000), life))
    else:
        lotsD.append(l)
scenarios["D_perishable_heavy"] = (lotsD, make_points(POINTS),
                                   "8 of 14 lots have shelf life <= 7 days")

# E. Sparse data: blank 30% of beneficiaries and 30% of urgency (optional fields)
ptsE = make_points(POINTS)
nblank = int(round(0.30 * len(ptsE)))
for col in (4, 5):          # beneficiaries, urgency_ipc
    for i in rng.sample(range(len(ptsE)), nblank):
        ptsE[i][col] = ""
scenarios["E_sparse_data"] = (list(LOTS), ptsE,
                              "30% of beneficiaries and urgency values blank")

summary = []
for code, (lots, pts, desc) in scenarios.items():
    lot_rows = make_lots(lots) if (lots and isinstance(lots[0], tuple)) else lots
    sdir = os.path.join(HERE, "scenarios", code)
    write(os.path.join(sdir, "surplus_lots.csv"), LOT_H, lot_rows)
    write(os.path.join(sdir, "demand_points.csv"), PT_H, pts)
    # pair distances (every lot x every point)
    pmap = {p[0]: p for p in POINTS}
    drows = [[l[0], p[0], pair_distance(l[1], pmap[p[0]])] for l in lots for p in pts]
    write(os.path.join(sdir, "pair_distances.csv"), ["lot_id", "point_id", "distance_km"], drows)
    supply = sum(l[3] for l in lots)
    demand = sum(p[3] for p in pts)
    tc = sum(1 for l in lots if l[4] <= 7)
    summary.append([code, len(lots), len(pts), supply, demand, round(supply/demand, 2),
                    tc, round(tc/len(lots), 2), desc])
write(os.path.join(HERE, "scenario_summary.csv"),
      ["scenario", "n_lots", "n_points", "supply_kg", "demand_kg", "supply_over_demand",
       "n_time_critical_lots", "share_time_critical", "description"], summary)
print("Dataset written to", HERE)
for s in summary:
    print(s)
