"""
app.py - Week 9: Streamlit app that predicts the close price of a California single-family home.

Run from the project folder:
    streamlit run app.py

What it does
    1. The user gives a location (street address, coordinates, or a demo sale from April 2026) and the
       home's details: LivingArea, Beds, Baths, LotSize, plus optional extras.
    2. The app builds the same 32 "set C" inputs the models were trained on:
         - home fields and age (from YearBuilt) entered by the user
         - comp features: the 10 nearest sales from the 12 months BEFORE the valuation month
           (same rule as preprocessing.add_comp_features, so no price of the home itself is used)
         - ZIP / City / County / MLS high-school district taken from the nearest recorded sales
         - school district layer: point-in-polygon join to the CDE 2024-25 boundaries
           (same code as feature_engineering.spatial_join)
         - seasonality from the valuation month
    3. It loads models/lightgbm.joblib and models/xgboost.joblib (full pipelines: preprocessor + model)
       and averages their log predictions: the Week 7 blend, MdAPE 7.06% on April 2026.

Team feature rule: no ListPrice, OriginalListPrice, DaysOnMarket, contract dates or anything derived from
them. The app never asks for them, and pp.assert_no_leakage() checks the model inputs.

The first launch reads processed/sold_sfr_clean.csv and the school district GeoJSON (about 30-60 s) and
saves processed/app_reference.joblib, so later launches start in a few seconds.
"""
from __future__ import annotations

import json
import sys
import urllib.parse
import urllib.request
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.neighbors import BallTree

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / "py"))
import feature_engineering as fe  # noqa: E402
import modeling as mdl  # noqa: E402
import preprocessing as pp  # noqa: E402

MODEL_FILES = {"LightGBM": ROOT / "models" / "lightgbm.joblib", "XGBoost": ROOT / "models" / "xgboost.joblib"}
CLEAN_FILE = ROOT / "processed" / "sold_sfr_clean.csv"
REF_CACHE = ROOT / "processed" / "app_reference.joblib"
TEST_PRED_FILE = ROOT / "results" / "week7_test_predictions.csv"

K_COMPS, LOOKBACK, PPSF_BOUNDS = 10, 12, (50, 3000)  # same as pp.add_comp_features
REF_COLS = ["ListingKey", "UnparsedAddress", "City", "zip5", "CountyOrParish", "Latitude", "Longitude",
            "HighSchoolDistrict", "CloseDate", "ClosePrice", "log_price", "LivingArea", "BedroomsTotal",
            "BathroomsTotalInteger", "LotSizeSquareFeet", "YearBuilt", "GarageSpaces", "ParkingTotal",
            "hoa_monthly", "PoolPrivateYN", "ViewYN", "FireplaceYN", "AttachedGarageYN", "levels_cat", "split"]
LEVELS = ["One", "Two", "ThreeOrMore", "MultiSplit"]


# ------------------------------------------------------------------------------------------------
# Reference data (sales for comps and location fields, school district polygons)
# ------------------------------------------------------------------------------------------------
def build_reference() -> dict:
    """Read the cleaned sales and the district boundaries once; returns everything the app needs."""
    sales = pd.read_csv(CLEAN_FILE, usecols=REF_COLS, dtype=mdl.STR_COLS, low_memory=False,
                        parse_dates=["CloseDate"])
    sales["close_month"] = sales["CloseDate"].dt.to_period("M")
    sales["ppsf"] = sales["ClosePrice"] / sales["LivingArea"]
    attrs, geoms = fe.load_districts(fe.find_boundary_file(ROOT))
    attrs = attrs.copy()
    attrs["_key"] = attrs[fe.NAME_COL].astype(str).str.strip() + " (" + attrs[fe.COUNTY_COL].astype(str) + ")"
    return {"sales": sales, "attrs": attrs[[fe.NAME_COL, fe.TYPE_COL, fe.COUNTY_COL, "_key"]],
            "district_attrs": fe.district_attributes(attrs), "geoms": geoms,
            "type_col": fe.TYPE_COL}


def load_reference() -> dict:
    sources = [CLEAN_FILE, fe.find_boundary_file(ROOT)]
    if REF_CACHE.exists() and REF_CACHE.stat().st_mtime > max(p.stat().st_mtime for p in sources):
        return joblib.load(REF_CACHE)
    ref = build_reference()
    joblib.dump(ref, REF_CACHE, compress=3)
    return ref


def load_models() -> dict:
    models = {name: joblib.load(path) for name, path in MODEL_FILES.items()}
    for m in models.values():
        pp.assert_no_leakage(sum(mdl.features_of(m).values(), []))
    return models


class CompIndex:
    """Nearest-sale lookup for one valuation month: pool = sales with a sane price per sq ft that closed
    in the LOOKBACK months strictly before that month (identical to pp.add_comp_features)."""

    def __init__(self, sales: pd.DataFrame, month: pd.Period):
        m = sales["close_month"]
        ok = sales["ppsf"].between(*PPSF_BOUNDS) & (m < month) & (m >= month - LOOKBACK)
        self.month = month
        self.pool = sales[ok].reset_index(drop=True)
        self.tree = BallTree(np.radians(self.pool[["Latitude", "Longitude"]].to_numpy()), metric="haversine")

    def nearest(self, lat: float, lon: float, k: int = K_COMPS) -> pd.DataFrame:
        dist, idx = self.tree.query(np.radians([[lat, lon]]), k=k)
        out = self.pool.iloc[idx[0]].copy()
        out["distance_km"] = dist[0] * pp.EARTH_KM
        return out


def comp_features(comps: pd.DataFrame) -> dict:
    return {"comp_log_ppsf": float(np.log(np.median(comps["ppsf"]))),
            "comp_log_price": float(np.median(comps["log_price"])),
            "comp_log_dist_km": float(np.log(np.median(comps["distance_km"]) + 0.01))}


def location_fields(index: CompIndex, lat: float, lon: float) -> dict:
    """ZIP, City and County of the nearest recorded sale; MLS high-school district = most common
    non-blank value among the 25 nearest sales (the field is often blank)."""
    near = index.nearest(lat, lon, k=25)
    first = near.iloc[0]
    hsd = near["HighSchoolDistrict"].dropna()
    return {"zip5": first["zip5"], "City": first["City"], "CountyOrParish": first["CountyOrParish"],
            "HighSchoolDistrict": hsd.mode().iloc[0] if len(hsd) else np.nan,
            "nearest_sale_km": float(near["distance_km"].iloc[0])}


def school_fields(ref: dict, lat: float, lon: float) -> dict:
    j = fe.spatial_join([lat], [lon], ref["attrs"], ref["geoms"], "_key", ref["type_col"]).iloc[0]
    out = {"sd_elem_name": j["sd_elem_name"], "sd_high_name": j["sd_high_name"], "sd_type": j["sd_type"]}
    k8 = int(j["sd_k8_idx"])
    for c in fe.SD_NUM + ["sd_assist"]:
        out[c] = ref["district_attrs"][c].iloc[k8] if k8 >= 0 else np.nan
    return {k: (np.nan if v is None else v) for k, v in out.items()}


def home_fields(h: dict, month: pd.Period) -> dict:
    """Same transforms as pp.add_row_features. Missing values stay NaN; the pipeline imputes them."""
    nan = lambda v: np.nan if v is None else float(v)  # noqa: E731
    lot = nan(h.get("LotSizeSquareFeet"))
    yb = nan(h.get("YearBuilt"))
    return {
        "log_living_area": np.log(float(h["LivingArea"])),
        "BedroomsTotal": nan(h.get("BedroomsTotal")), "BathroomsTotalInteger": nan(h.get("BathroomsTotalInteger")),
        "log_lot_sqft": np.log(lot) if lot and lot > 0 else np.nan,
        "age": max(month.year - yb, 0) if not np.isnan(yb) else np.nan,
        "GarageSpaces": nan(h.get("GarageSpaces")), "ParkingTotal": nan(h.get("ParkingTotal")),
        "hoa_monthly": nan(h.get("hoa_monthly")),
        "month_sin": np.sin(2 * np.pi * month.month / 12), "month_cos": np.cos(2 * np.pi * month.month / 12),
        **{c: nan(h.get(c)) for c in pp.BIN_FEATURES},
        "levels_cat": h.get("levels_cat") or np.nan,
    }


def build_row(ref: dict, index: CompIndex, lat: float, lon: float, home: dict, overrides: dict | None = None):
    """One model-ready row (all set C columns) plus the comps used and the derived location info."""
    comps = index.nearest(lat, lon)
    loc = location_fields(index, lat, lon)
    row = {"Latitude": lat, "Longitude": lon, **home_fields(home, index.month), **comp_features(comps),
           **{k: v for k, v in loc.items() if k != "nearest_sale_km"}, **school_fields(ref, lat, lon)}
    row.update(overrides or {})
    return pd.DataFrame([row]), comps, loc


def predict(models: dict, row: pd.DataFrame) -> dict:
    """Dollar prediction of each model and of the blend (mean of the two log predictions)."""
    logs = {name: float(m.predict(pp.model_frame(row, mdl.features_of(m)))[0]) for name, m in models.items()}
    out = {name: float(np.exp(v)) for name, v in logs.items()}
    out["Blend"] = float(np.exp(np.mean(list(logs.values()))))
    return out


def error_bands() -> pd.DataFrame:
    """Empirical April 2026 accuracy of the blend by predicted-price quintile: the 10th-90th
    percentile of actual / predicted gives an 80% range for a new estimate."""
    t = pd.read_csv(TEST_PRED_FILE)
    t["ratio"] = t["ClosePrice"] / t["pred_blend"]
    t["band"], edges = pd.qcut(t["pred_blend"], 5, labels=False, retbins=True)
    g = t.groupby("band").agg(lo=("ratio", lambda s: s.quantile(0.10)), hi=("ratio", lambda s: s.quantile(0.90)),
                              mdape=("ratio", lambda s: (s - 1).abs().median() * 100),
                              within10=("ratio", lambda s: ((s - 1).abs() <= 0.10).mean() * 100))
    g["edge_lo"], g["edge_hi"] = edges[:-1], edges[1:]
    return g


def band_for(bands: pd.DataFrame, price: float) -> pd.Series:
    i = int(np.clip(np.searchsorted(bands["edge_hi"].to_numpy(), price), 0, len(bands) - 1))
    return bands.iloc[i]


def geocode(address: str) -> dict | None:
    """US Census Bureau geocoder (free, no API key). Returns None if no match or no internet."""
    url = ("https://geocoding.geo.census.gov/geocoder/locations/onelineaddress?" +
           urllib.parse.urlencode({"address": address, "benchmark": "Public_AR_Current", "format": "json"}))
    try:
        with urllib.request.urlopen(url, timeout=10) as r:
            matches = json.loads(r.read())["result"]["addressMatches"]
    except Exception:
        return None
    if not matches:
        return None
    m = matches[0]
    return {"lat": float(m["coordinates"]["y"]), "lon": float(m["coordinates"]["x"]),
            "matched": m.get("matchedAddress", address), "zip": m.get("addressComponents", {}).get("zip")}


# ------------------------------------------------------------------------------------------------
# Streamlit interface
# ------------------------------------------------------------------------------------------------
def main():
    import streamlit as st

    st.set_page_config(page_title="CA Home Price Estimator", page_icon="🏠", layout="wide")

    ref = st.cache_resource(show_spinner="Loading sales and school district data (first launch only)...")(
        load_reference)()
    models = st.cache_resource(show_spinner="Loading models...")(load_models)()
    get_index = st.cache_resource(show_spinner="Building comp index...")(
        lambda m: CompIndex(ref["sales"], pd.Period(m, "M")))
    bands = st.cache_data(error_bands)()
    sales = ref["sales"]
    last_month = sales["close_month"].max()
    today_month = last_month + 1
    demo_pool = sales[sales["split"] == "test"]

    with st.sidebar:
        st.header("About the model")
        st.write("Blend of LightGBM and XGBoost (average of log predictions), trained on California "
                 "single-family sales from January 2025 to March 2026 and tested on April 2026 sales.")
        st.metric("Median error (MdAPE), April 2026", "7.06%")
        st.metric("Estimates within 10% of the sale price", "63.6%")
        st.caption(f"Valuation month for a new address: {today_month.strftime('%B %Y')} (the month after the "
                   f"latest sales in the data, {last_month.strftime('%B %Y')}). Comps come from the 12 months "
                   "before it.")
        st.caption("Never used as inputs: list price, days on market, contract dates.")

    st.title("🏠 California Home Price Estimator")
    st.write("Estimate the close price of any California single-family home, on or off the market.")

    # ---- 1. Location ----
    st.subheader("1. Location")
    mode = st.radio("How do you want to give the location?",
                    ["Street address", "Latitude / longitude", "Demo: a real April 2026 sale"], horizontal=True)
    loc, demo, overrides = None, None, {}
    if mode == "Street address":
        address = st.text_input("Address", placeholder="e.g. 1600 Amphitheatre Pkwy, Mountain View, CA 94043")
        if address:
            g = st.cache_data(show_spinner="Looking up the address...")(geocode)(address)
            if g is None:
                st.warning("Address not found (or no internet connection). Check the spelling, or use "
                           "latitude / longitude instead.")
            else:
                st.caption(f"Matched: {g['matched']} ({g['lat']:.5f}, {g['lon']:.5f})")
                loc = (g["lat"], g["lon"])
                if g.get("zip"):
                    overrides["zip5"] = g["zip"]  # the geocoded ZIP beats the nearest sale's ZIP
    elif mode == "Latitude / longitude":
        c1, c2 = st.columns(2)
        lat = c1.number_input("Latitude", value=34.0522, format="%.5f")
        lon = c2.number_input("Longitude", value=-118.2437, format="%.5f")
        loc = (lat, lon)
    else:
        if st.button("Pick another sale") or "demo_key" not in st.session_state:
            st.session_state.demo_key = demo_pool.sample(1).iloc[0]["ListingKey"]
            st.session_state.demo_loaded = False
        demo = demo_pool[demo_pool["ListingKey"] == st.session_state.demo_key].iloc[0]
        st.caption(f"{demo['UnparsedAddress']}, {demo['City']} {demo['zip5']} (sold "
                   f"{demo['CloseDate']:%B %d, %Y}). The home details below are filled in from the record; the "
                   "valuation uses only sales before April 2026.")
        loc = (float(demo["Latitude"]), float(demo["Longitude"]))
        if not st.session_state.get("demo_loaded"):
            yn = lambda v: "Unknown" if pd.isna(v) else ("Yes" if v == 1 else "No")  # noqa: E731
            num = lambda v: None if pd.isna(v) else float(v)  # noqa: E731
            st.session_state.update({
                "LivingArea": float(demo["LivingArea"]), "BedroomsTotal": num(demo["BedroomsTotal"]),
                "BathroomsTotalInteger": num(demo["BathroomsTotalInteger"]),
                "LotSizeSquareFeet": num(demo["LotSizeSquareFeet"]), "YearBuilt": num(demo["YearBuilt"]),
                "GarageSpaces": num(demo["GarageSpaces"]), "ParkingTotal": num(demo["ParkingTotal"]),
                "hoa_monthly": num(demo["hoa_monthly"]),
                **{c: yn(demo[c]) for c in pp.BIN_FEATURES},
                "levels_cat": demo["levels_cat"] if demo["levels_cat"] in LEVELS else "Unknown"})
            st.session_state.demo_loaded = True

    # ---- 2. Home details ----
    st.subheader("2. Home details")
    for k, v in {"LivingArea": 1800.0, "BedroomsTotal": 3.0, "BathroomsTotalInteger": 2.0,
                 "LotSizeSquareFeet": 6000.0, "YearBuilt": None, "GarageSpaces": None, "ParkingTotal": None,
                 "hoa_monthly": None}.items():
        st.session_state.setdefault(k, v)
    c = st.columns(4)
    home = {
        "LivingArea": c[0].number_input("Living area (sq ft)", 300.0, 20000.0, step=50.0, format="%.0f", key="LivingArea"),
        "BedroomsTotal": c[1].number_input("Bedrooms", 1.0, 20.0, step=1.0, format="%.0f", key="BedroomsTotal"),
        "BathroomsTotalInteger": c[2].number_input("Bathrooms", 1.0, 20.0, step=1.0, format="%.0f", key="BathroomsTotalInteger"),
        "LotSizeSquareFeet": c[3].number_input("Lot size (sq ft)", 100.0, 43_560_000.0, step=500.0, format="%.0f",
                                               key="LotSizeSquareFeet"),
    }
    with st.expander("More details (optional: left blank, the model fills in a typical value)"):
        c = st.columns(4)
        home["YearBuilt"] = c[0].number_input("Year built", 1850.0, float(today_month.year + 1),
                                              step=1.0, format="%.0f", key="YearBuilt")
        home["GarageSpaces"] = c[1].number_input("Garage spaces", 0.0, 20.0, step=1.0, format="%.0f", key="GarageSpaces")
        home["ParkingTotal"] = c[2].number_input("Parking spaces (total)", 0.0, 50.0, step=1.0, format="%.0f",
                                                 key="ParkingTotal")
        home["hoa_monthly"] = c[3].number_input("HOA fee ($ per month)", 0.0, 5000.0, step=25.0,
                                                key="hoa_monthly")
        c = st.columns(5)
        labels = {"PoolPrivateYN": "Private pool", "ViewYN": "View", "FireplaceYN": "Fireplace",
                  "AttachedGarageYN": "Attached garage"}
        for i, (col, label) in enumerate(labels.items()):
            v = c[i].selectbox(label, ["Unknown", "Yes", "No"], key=col)
            home[col] = {"Yes": 1.0, "No": 0.0}.get(v)
        lv = c[4].selectbox("Levels", ["Unknown"] + LEVELS, key="levels_cat")
        home["levels_cat"] = None if lv == "Unknown" else lv

    # ---- 3. Estimate ----
    if loc is None:
        st.info("Enter a location to get an estimate.")
        return
    lat, lon = loc
    if not (pp.CA_LAT[0] <= lat <= pp.CA_LAT[1] and pp.CA_LON[0] <= lon <= pp.CA_LON[1]):
        st.error("That location is outside California. The model only covers California homes.")
        return

    month = pd.Period("2026-04", "M") if demo is not None else today_month
    index = get_index(str(month))
    row, comps, info = build_row(ref, index, lat, lon, home, overrides)
    pred = predict(models, row)
    price = pred["Blend"]
    b = band_for(bands, price)

    st.subheader("3. Estimate")
    c = st.columns(4)
    c[0].metric("Estimated close price", f"${price:,.0f}")
    c[1].metric("Likely range (80%)", f"${price * b['lo'] / 1e3:,.0f}K - ${price * b['hi'] / 1e3:,.0f}K")
    c[2].metric("Price per sq ft", f"${price / home['LivingArea']:,.0f}")
    if demo is not None:
        err = (price - demo["ClosePrice"]) / demo["ClosePrice"] * 100
        c[3].metric("Actual sale price", f"${demo['ClosePrice']:,.0f}", f"{err:+.1f}% estimate vs actual", delta_color="off")
    else:
        c[3].metric("Valuation month", month.strftime("%B %Y"))
    st.caption(f"LightGBM ${pred['LightGBM']:,.0f} · XGBoost ${pred['XGBoost']:,.0f}. For homes the model priced "
               f"in this range in April 2026, the median error was {b['mdape']:.1f}% and {b['within10']:.0f}% "
               "were within 10%. The range covers the middle 80% of those errors.")

    # warnings
    med_km = comps["distance_km"].median()
    if med_km > 5:
        st.warning(f"Few recent sales nearby (comps are {med_km:.0f} km away on median): treat this estimate "
                   "with extra caution.")
    if info["nearest_sale_km"] > 2 and "zip5" not in overrides:
        st.warning(f"ZIP / city were taken from a sale {info['nearest_sale_km']:.1f} km away; they may not "
                   "match this address.")
    if price > 2.3e6:
        st.warning("Above $2.3M the model is less accurate (April 2026 median error 11.4%).")

    left, right = st.columns([3, 2])
    with left:
        st.markdown(f"**{K_COMPS} nearest sales used as comps** ({(month - LOOKBACK).strftime('%b %Y')} to "
                    f"{(month - 1).strftime('%b %Y')})")
        pts = pd.concat([comps[["Latitude", "Longitude"]].assign(color="#2a78d6", size=40),
                         pd.DataFrame({"Latitude": [lat], "Longitude": [lon], "color": ["#eb6834"], "size": [90]})])
        st.map(pts, latitude="Latitude", longitude="Longitude", color="color", size="size")
        show = comps.assign(Sold=comps["CloseDate"].dt.strftime("%Y-%m-%d"),
                            Price=comps["ClosePrice"].map("${:,.0f}".format),
                            PerSqFt=comps["ppsf"].map("${:,.0f}".format),
                            Km=comps["distance_km"].round(2))
        st.dataframe(show[["UnparsedAddress", "City", "Sold", "Price", "LivingArea", "BedroomsTotal",
                           "BathroomsTotalInteger", "PerSqFt", "Km"]].rename(columns={
                               "UnparsedAddress": "Address", "LivingArea": "Sq ft", "BedroomsTotal": "Beds",
                               "BathroomsTotalInteger": "Baths", "PerSqFt": "$/sq ft"}),
                     hide_index=True, width="stretch")
    with right:
        r = row.iloc[0]
        fmt = lambda v: "Unknown" if pd.isna(v) else v  # noqa: E731
        st.markdown("**What the model sees about this location**")
        st.table(pd.DataFrame({"Value": [
            fmt(r["CountyOrParish"]), fmt(r["City"]), fmt(r["zip5"]), fmt(r["HighSchoolDistrict"]),
            fmt(r["sd_elem_name"]), fmt(r["sd_high_name"]), fmt(r["sd_type"]),
            "Unknown" if pd.isna(r["sd_sed_pct"]) else f"{r['sd_sed_pct']:.0f}%",
            f"${np.exp(r['comp_log_ppsf']):,.0f}", f"${np.exp(r['comp_log_price']):,.0f}", f"{med_km:.2f} km",
        ]}, index=["County", "City", "ZIP", "MLS high school district", "K-8 school district",
                   "9-12 school district", "District type", "Disadvantaged students (K-8 district)",
                   "Comp median $/sq ft", "Comp median price", "Comp median distance"]).astype(str))


if __name__ == "__main__":
    main()
