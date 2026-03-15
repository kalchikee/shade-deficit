"""
Shade Deficit Project - Phase 3: Equity Analysis
- Joins Census ACS block-group demographics to school routes
- Tests for canopy disparity across income quartiles & racial composition
- Outputs equity_summary.json for the web map
"""

import geopandas as gpd
import pandas as pd
import numpy as np
import json
import requests
from pathlib import Path
from scipy import stats

DATA_DIR = Path(__file__).parent.parent / "data"
WGS84 = "EPSG:4326"
AUSTIN_CRS = "EPSG:32614"


def load_block_group_geometries():
    """Download Travis County block group boundaries from Census TIGER."""
    print("Fetching Travis County block group boundaries...")
    url = (
        "https://tigerweb.geo.census.gov/arcgis/rest/services/TIGERweb/"
        "tigerWMS_ACS2022/MapServer/10/query"
    )
    params = {
        "where": "STATE='48' AND COUNTY='453'",
        "outFields": "GEOID,NAME",
        "f": "geojson",
        "outSR": "4326",
        "resultRecordCount": 1000,
    }
    r = requests.get(url, params=params, timeout=60)
    gdf = gpd.GeoDataFrame.from_features(r.json()["features"], crs=WGS84)
    print(f"  {len(gdf)} block groups loaded")
    return gdf


def join_census_to_routes(routes_gdf, bg_gdf, census_df):
    """Spatial join routes to block groups, then merge census attrs."""
    routes_proj = routes_gdf.to_crs(AUSTIN_CRS)
    bg_proj = bg_gdf.to_crs(AUSTIN_CRS)

    joined = gpd.sjoin(routes_proj, bg_proj[["GEOID", "geometry"]], how="left", predicate="intersects")
    joined = joined.merge(census_df[["GEOID", "median_income", "pct_nonwhite",
                                     "pct_hispanic", "pct_no_vehicle", "children_under18"]],
                          on="GEOID", how="left")
    return joined.to_crs(WGS84)


def equity_analysis(routes_df):
    """T-tests and ANOVA comparing canopy coverage across demographic groups."""
    results = {}

    # Income quartile groups
    routes_df["income_quartile"] = pd.qcut(
        routes_df["median_income"].dropna(),
        q=4, labels=["Q1 (Lowest)", "Q2", "Q3", "Q4 (Highest)"]
    )
    income_groups = [
        group["canopy_pct"].dropna().values
        for _, group in routes_df.groupby("income_quartile", observed=True)
        if len(group) > 1
    ]
    if len(income_groups) >= 2:
        f_stat, p_val = stats.f_oneway(*income_groups)
        results["income_anova"] = {
            "f_statistic": round(float(f_stat), 3),
            "p_value": round(float(p_val), 4),
            "significant": p_val < 0.05,
            "mean_canopy_by_quartile": {
                q: round(float(routes_df[routes_df["income_quartile"] == q]["canopy_pct"].mean()), 1)
                for q in ["Q1 (Lowest)", "Q2", "Q3", "Q4 (Highest)"]
                if q in routes_df["income_quartile"].values
            },
        }

    # High vs low minority share (above/below median)
    median_nonwhite = routes_df["pct_nonwhite"].median()
    high_minority = routes_df[routes_df["pct_nonwhite"] >= median_nonwhite]["canopy_pct"].dropna()
    low_minority = routes_df[routes_df["pct_nonwhite"] < median_nonwhite]["canopy_pct"].dropna()
    if len(high_minority) > 1 and len(low_minority) > 1:
        t_stat, p_val = stats.ttest_ind(high_minority, low_minority)
        results["race_ttest"] = {
            "t_statistic": round(float(t_stat), 3),
            "p_value": round(float(p_val), 4),
            "significant": p_val < 0.05,
            "mean_canopy_high_minority": round(float(high_minority.mean()), 1),
            "mean_canopy_low_minority": round(float(low_minority.mean()), 1),
            "canopy_gap_pct_points": round(float(low_minority.mean() - high_minority.mean()), 1),
        }

    # Summary by school
    school_summary = (
        routes_df.groupby("school_name")["canopy_pct"]
        .agg(["mean", "min", "max", "count"])
        .reset_index()
        .rename(columns={"mean": "avg_canopy", "min": "min_canopy",
                         "max": "max_canopy", "count": "num_routes"})
        .sort_values("avg_canopy")
    )
    results["school_summary"] = school_summary.to_dict(orient="records")

    return results


if __name__ == "__main__":
    print("=" * 60)
    print("Shade Deficit – Equity Analysis")
    print("=" * 60)

    routes = gpd.read_file(DATA_DIR / "routes.geojson")
    census_df = pd.read_csv(DATA_DIR / "census_acs_raw.csv")

    bg_gdf = load_block_group_geometries()
    routes_with_census = join_census_to_routes(routes, bg_gdf, census_df)
    routes_with_census.to_file(DATA_DIR / "routes_with_census.geojson", driver="GeoJSON")
    print("  Saved routes_with_census.geojson")

    eq_results = equity_analysis(routes_with_census)

    out_path = DATA_DIR / "equity_summary.json"
    with open(out_path, "w") as f:
        json.dump(eq_results, f, indent=2, default=str)
    print(f"  Saved equity_summary.json")

    if "race_ttest" in eq_results:
        rt = eq_results["race_ttest"]
        print(f"\nRace equity: canopy gap = {rt['canopy_gap_pct_points']} ppt "
              f"(p={rt['p_value']}, {'significant' if rt['significant'] else 'not significant'})")
    if "income_anova" in eq_results:
        ia = eq_results["income_anova"]
        print(f"Income ANOVA: F={ia['f_statistic']}, p={ia['p_value']} "
              f"({'significant' if ia['significant'] else 'not significant'})")

    print("\nEquity analysis complete!")
