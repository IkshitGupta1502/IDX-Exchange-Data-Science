"""
check_app.py - Week 9 check that app.py builds the same model inputs as training.

For a random sample of April 2026 test sales, the app's own feature code (comps, school district join,
home fields) is run from each home's coordinates and details, and compared with the training features
and the saved Week 7 predictions. Run from the project folder:  python3 py/check_app.py  (about 2 min)
Writes results/week9_app_check.json.
"""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "py")]
import app  # noqa: E402
import feature_engineering as fe  # noqa: E402
import modeling as mdl  # noqa: E402
import preprocessing as pp  # noqa: E402

N, SEED = 1500, 0
ref, models = app.load_reference(), app.load_models()
clean = mdl.load_clean(ROOT / "processed" / "sold_sfr_clean.csv")
join_path = next(p for p in [ROOT / "processed" / "school_district_join.csv",
                             ROOT / "processed" / "school_district_join.csv.gz"] if p.exists())
join = pd.read_csv(join_path, dtype={"ListingKey": str})
preds = pd.read_csv(ROOT / "results" / "week7_test_predictions.csv", dtype={"ListingKey": str})
t = clean.merge(preds[["ListingKey", "pred_blend"]], on="ListingKey").merge(join, on="ListingKey")
t = t.sample(N, random_state=SEED)
index = app.CompIndex(ref["sales"], pd.Period("2026-04", "M"))

COMP = ["comp_log_ppsf", "comp_log_price", "comp_log_dist_km"]
SD = ["sd_elem_name", "sd_high_name", "sd_type", "sd_assist"] + fe.SD_NUM
LOC = ["zip5", "City", "CountyOrParish", "HighSchoolDistrict"]
HOME = ["LivingArea", "BedroomsTotal", "BathroomsTotalInteger", "LotSizeSquareFeet", "YearBuilt", "GarageSpaces",
        "ParkingTotal", "hoa_monthly", *pp.BIN_FEATURES, "levels_cat"]


def same(a, b):
    return (pd.isna(a) and pd.isna(b)) or a == b or (isinstance(a, float) and isinstance(b, float) and abs(a - b) < 1e-9)


rows = []
for _, r in t.iterrows():
    home = {c: (None if pd.isna(r[c]) else r[c]) for c in HOME}
    row, _, _ = app.build_row(ref, index, r.Latitude, r.Longitude, home)
    x = row.iloc[0]
    rows.append({"y": r.ClosePrice, "saved": r.pred_blend,
                 "app": app.predict(models, row)["Blend"],
                 "app_true_loc": app.predict(models, row.assign(**{c: r[c] for c in LOC}))["Blend"],
                 "comp_diff": max(abs(x[c] - r[c]) for c in COMP),
                 "sd_match": all(same(x[c], r[c]) for c in SD),
                 **{f"loc_{c}": same(x[c], r[c]) for c in LOC}})
o = pd.DataFrame(rows)


def acc(p):
    ape = (o[p] / o.y - 1).abs()
    return {"MdAPE": round(ape.median() * 100, 2), "within_10pct": round((ape <= 0.10).mean() * 100, 1)}


res = {
    "sample": f"{N} April 2026 test sales (seed {SEED})",
    "comp_features_max_abs_diff": float(o.comp_diff.max()),
    "school_fields_match_pct": round(o.sd_match.mean() * 100, 2),
    "location_fields_match_pct": {c: round(o[f"loc_{c}"].mean() * 100, 1) for c in LOC},
    "max_rel_diff_vs_saved_blend_with_true_location": float((o.app_true_loc / o.saved - 1).abs().max()),
    "accuracy": {"saved_week7_blend": acc("saved"), "app_derived_location": acc("app"),
                 "app_true_location": acc("app_true_loc")},
}
(ROOT / "results" / "week9_app_check.json").write_text(json.dumps(res, indent=2))
print(json.dumps(res, indent=2))
assert res["comp_features_max_abs_diff"] < 1e-9 and res["school_fields_match_pct"] == 100
assert res["max_rel_diff_vs_saved_blend_with_true_location"] < 1e-4
print("OK: app inputs match training")
