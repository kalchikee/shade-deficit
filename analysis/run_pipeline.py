"""
Shade Deficit – Full Pipeline (run once to generate all data/GeoJSON files)
Fetches real data from Austin Open Data, OSM, and Census APIs.
Outputs GeoJSON files consumed by the web map (index.html).
"""

import requests
import geopandas as gpd
import pandas as pd
import numpy as np
import osmnx as ox
import networkx as nx
import json
import math
import warnings
from pathlib import Path
from shapely.geometry import Point, LineString, Polygon
from shapely.ops import unary_union
from scipy import stats

warnings.filterwarnings("ignore")

DATA_DIR = Path(__file__).parent.parent / "data"
DATA_DIR.mkdir(exist_ok=True)

WGS84 = "EPSG:4326"
AUSTIN_CRS = "EPSG:32614"   # UTM Zone 14N – metres
AUSTIN_BBOX = (30.0986, -97.9383, 30.5171, -97.5616)  # south, west, north, east
# OSM overpass uses: south, west, north, east
# osmnx graph_from_bbox uses: west, south, east, north
AUSTIN_BBOX_OSM = (-97.9383, 30.0986, -97.5616, 30.5171)  # west, south, east, north

CANOPY_BUFFER_M = 5
SEGMENT_LENGTH_M = 50
WALK_SPEED_MPS = 1.34    # 3 mph


# ── STEP 1: Schools ──────────────────────────────────────────────────────────
def fetch_schools():
    print("\n[1/5] Fetching Austin schools from OSM...")
    q = f"""
    [out:json][timeout:60];
    (
      node[amenity=school]({AUSTIN_BBOX[0]},{AUSTIN_BBOX[1]},{AUSTIN_BBOX[2]},{AUSTIN_BBOX[3]});
      way[amenity=school]({AUSTIN_BBOX[0]},{AUSTIN_BBOX[1]},{AUSTIN_BBOX[2]},{AUSTIN_BBOX[3]});
    );
    out center 500;
    """
    r = requests.post("https://overpass-api.de/api/interpreter", data=q, timeout=120)
    elements = r.json().get("elements", [])

    records = []
    for e in elements:
        tags = e.get("tags", {})
        center = e.get("center", {})
        lat = e.get("lat") or center.get("lat")
        lon = e.get("lon") or center.get("lon")
        name = tags.get("name", "")
        if not (lat and lon and name):
            continue
        records.append({
            "school_name": name,
            "school_type": tags.get("isced:level", tags.get("grades", "K-12")),
            "osm_id": e["id"],
            "geometry": Point(lon, lat),
        })

    gdf = gpd.GeoDataFrame(records, crs=WGS84)
    # Keep only schools roughly within Austin city (tighter bbox)
    gdf = gdf[
        (gdf.geometry.y > 30.12) & (gdf.geometry.y < 30.49) &
        (gdf.geometry.x > -97.85) & (gdf.geometry.x < -97.61)
    ].reset_index(drop=True)
    # Sample to ~50 schools spread across the city for manageable analysis
    if len(gdf) > 60:
        gdf = gdf.sample(60, random_state=42).reset_index(drop=True)
    print(f"    {len(gdf)} schools")
    return gdf


# ── STEP 2: Tree Canopy (Austin Urban Forest Inventory) ──────────────────────
def fetch_canopy():
    print("\n[2/5] Fetching Austin tree canopy (Urban Forest Inventory)...")
    url = "https://data.austintexas.gov/resource/wrik-xasw.json"
    all_trees = []
    limit = 10000
    offset = 0
    while True:
        r = requests.get(url, params={"$limit": limit, "$offset": offset}, timeout=60)
        batch = r.json()
        if not batch:
            break
        all_trees.extend(batch)
        offset += limit
        print(f"    fetched {len(all_trees)} trees...", end="\r")
        if len(batch) < limit:
            break

    print(f"\n    Total: {len(all_trees)} trees")

    records = []
    for t in all_trees:
        try:
            lon = float(t["longtitude"])
            lat = float(t["latitude"])
            diam_in = float(t.get("diameter") or 6)
            records.append({
                "species": t.get("species", "Unknown"),
                "diameter_in": diam_in,
                "geometry": Point(lon, lat),
            })
        except (ValueError, TypeError, KeyError):
            continue

    gdf = gpd.GeoDataFrame(records, crs=WGS84)
    # Buffer each tree by crown radius estimate:
    # crown radius (m) ≈ diameter_in * 0.9 (rough urban forestry rule)
    gdf_proj = gdf.to_crs(AUSTIN_CRS)
    gdf_proj["crown_r_m"] = (gdf_proj["diameter_in"] * 0.9).clip(1.5, 12)
    gdf_proj["geometry"] = gdf_proj.apply(
        lambda row: row.geometry.buffer(row["crown_r_m"]), axis=1
    )
    print(f"    {len(gdf_proj)} tree canopy polygons created")
    return gdf_proj.to_crs(WGS84)


# ── STEP 3: OSM Walking Network ──────────────────────────────────────────────
def fetch_osm_network():
    print("\n[3/5] Downloading Austin OSM pedestrian network...")
    G = ox.graph_from_bbox(
        bbox=AUSTIN_BBOX_OSM,
        network_type="walk",
        retain_all=False,
    )
    print(f"    {len(G.nodes)} nodes, {len(G.edges)} edges")
    return G


# ── STEP 4: Generate Routes & Canopy Analysis ────────────────────────────────
def generate_routes_and_canopy(schools_gdf, canopy_gdf, G):
    print("\n[4/5] Generating walking routes and calculating canopy coverage...")

    # Pre-build canopy union projected
    canopy_proj = canopy_gdf.to_crs(AUSTIN_CRS)
    print("    Building canopy spatial union (may take ~30s)...")
    canopy_union = unary_union(canopy_proj.geometry)

    routes = []
    segments_all = []
    schools_proj = schools_gdf.to_crs(AUSTIN_CRS)

    for i, school in schools_gdf.iterrows():
        lat, lon = school.geometry.y, school.geometry.x
        try:
            orig_node = ox.nearest_nodes(G, X=lon, Y=lat)
        except Exception:
            continue

        # Find 4 destination nodes at 400–900 m walking distance (weight="length" = metres)
        try:
            lengths = nx.single_source_dijkstra_path_length(G, orig_node, cutoff=900, weight="length")
        except Exception:
            continue

        far_nodes = [(n, d) for n, d in lengths.items() if 400 <= d <= 900]
        if len(far_nodes) < 2:
            continue

        # Pick angularly diverse destinations
        dests = pick_diverse(far_nodes, G, lon, lat, n=4)

        for dest_node in dests:
            try:
                path_nodes = nx.shortest_path(G, orig_node, dest_node, weight="length")
                coords = [(G.nodes[n]["x"], G.nodes[n]["y"]) for n in path_nodes]
                if len(coords) < 2:
                    continue
                line_wgs = LineString(coords)
            except (nx.NetworkXNoPath, nx.NodeNotFound):
                continue

            # Project for accurate measurements
            line_proj = gpd.GeoSeries([line_wgs], crs=WGS84).to_crs(AUSTIN_CRS).iloc[0]
            length_m = line_proj.length

            corridor = line_proj.buffer(CANOPY_BUFFER_M)
            corridor_area = corridor.area
            if corridor_area == 0:
                canopy_pct = 0.0
            else:
                try:
                    overlap = corridor.intersection(canopy_union)
                    canopy_pct = round((overlap.area / corridor_area) * 100, 2)
                except Exception:
                    canopy_pct = 0.0

            walk_time_min = round(length_m / WALK_SPEED_MPS / 60, 1)
            thermal_idx = round(walk_time_min * (100 - canopy_pct) / 100, 2)
            exposure_class = classify(canopy_pct)
            route_id = f"school{i}_dest{dest_node}"

            routes.append({
                "route_id": route_id,
                "school_name": school["school_name"],
                "school_type": school["school_type"],
                "length_m": round(length_m),
                "walk_time_min": walk_time_min,
                "canopy_pct": canopy_pct,
                "exposure_class": exposure_class,
                "thermal_exposure_idx": thermal_idx,
                "geometry": line_wgs,
            })

            # Segment into 50-m blocks
            num_seg = max(1, int(length_m / SEGMENT_LENGTH_M))
            for si in range(num_seg):
                seg = interpolate_segment(line_proj, si / num_seg, (si + 1) / num_seg)
                if seg is None:
                    continue
                seg_corridor = seg.buffer(CANOPY_BUFFER_M)
                seg_area = seg_corridor.area
                if seg_area == 0:
                    seg_canopy = 0.0
                else:
                    try:
                        seg_canopy = round(
                            (seg_corridor.intersection(canopy_union).area / seg_area) * 100, 2
                        )
                    except Exception:
                        seg_canopy = 0.0

                # Back to WGS84
                seg_wgs = gpd.GeoSeries([seg], crs=AUSTIN_CRS).to_crs(WGS84).iloc[0]
                trees_needed = max(0, int(math.ceil(seg.length * (1 - seg_canopy / 100) / 8)))

                segments_all.append({
                    "route_id": route_id,
                    "school_name": school["school_name"],
                    "segment_idx": si,
                    "seg_length_m": round(seg.length),
                    "canopy_pct": seg_canopy,
                    "canopy_gap": round(100 - seg_canopy, 2),
                    "exposure_class": classify(seg_canopy),
                    "trees_needed": trees_needed,
                    "geometry": seg_wgs,
                })

        pct_done = (i + 1) / len(schools_gdf) * 100
        print(f"    {i+1}/{len(schools_gdf)} schools processed ({pct_done:.0f}%)...", end="\r")

    print()
    if routes:
        routes_gdf = gpd.GeoDataFrame(routes, crs=WGS84)
    else:
        routes_gdf = gpd.GeoDataFrame(columns=["route_id","school_name","school_type",
            "length_m","walk_time_min","canopy_pct","exposure_class",
            "thermal_exposure_idx","geometry"], geometry="geometry", crs=WGS84)

    if segments_all:
        segments_gdf = gpd.GeoDataFrame(segments_all, crs=WGS84)
    else:
        segments_gdf = gpd.GeoDataFrame(columns=["route_id","school_name","segment_idx",
            "seg_length_m","canopy_pct","canopy_gap","exposure_class","trees_needed","geometry"],
            geometry="geometry", crs=WGS84)

    # Priority score: normalise canopy_gap to 0–100
    if len(segments_gdf) > 0:
        mn = segments_gdf["canopy_gap"].min()
        mx = segments_gdf["canopy_gap"].max()
        if mx > mn:
            segments_gdf["priority_score"] = (
                (segments_gdf["canopy_gap"] - mn) / (mx - mn) * 100
            ).round(1)
        else:
            segments_gdf["priority_score"] = 50.0

    print(f"    {len(routes_gdf)} routes, {len(segments_gdf)} segments")
    return routes_gdf, segments_gdf


def pick_diverse(node_dist_list, G, origin_lon, origin_lat, n):
    """Return n angularly-spread destination nodes."""
    nd_angles = []
    for node, _ in node_dist_list[:30]:
        nx_lon = G.nodes[node]["x"]
        nx_lat = G.nodes[node]["y"]
        angle = math.atan2(nx_lat - origin_lat, nx_lon - origin_lon)
        nd_angles.append((angle, node))
    nd_angles.sort()
    step = max(1, len(nd_angles) // n)
    return [nd_angles[i * step][1] for i in range(min(n, len(nd_angles)))]


def interpolate_segment(line, start_frac, end_frac):
    """Extract a sub-LineString between fractional distances."""
    try:
        start_d = line.length * start_frac
        end_d = line.length * end_frac
        coords = list(line.coords)
        result = []
        d = 0.0
        started = False
        for i in range(len(coords) - 1):
            p1, p2 = coords[i], coords[i + 1]
            dx, dy = p2[0] - p1[0], p2[1] - p1[1]
            seg_len = math.hypot(dx, dy)
            if seg_len == 0:
                continue
            if not started and d + seg_len >= start_d:
                t = (start_d - d) / seg_len
                result.append((p1[0] + t * dx, p1[1] + t * dy))
                started = True
            if started:
                if d + seg_len >= end_d:
                    t = (end_d - d) / seg_len
                    result.append((p1[0] + t * dx, p1[1] + t * dy))
                    break
                result.append(p2)
            d += seg_len
        if len(result) >= 2:
            return LineString(result)
    except Exception:
        pass
    return None


def classify(canopy_pct):
    if canopy_pct < 25:
        return "High Exposure"
    elif canopy_pct < 50:
        return "Moderate Exposure"
    return "Adequate Shade"


# ── STEP 5: Census & Equity ──────────────────────────────────────────────────
def fetch_census_and_equity(routes_gdf):
    print("\n[5/5] Fetching Census ACS demographics...")
    base = "https://api.census.gov/data/2022/acs/acs5"
    variables = ",".join([
        "B19013_001E", "B03002_001E", "B03002_003E",
        "B03002_012E", "B03002_004E", "B09001_001E",
        "B08141_001E", "B08141_002E", "NAME",
    ])
    params = {"get": variables, "for": "block group:*", "in": "state:48 county:453"}
    try:
        r = requests.get(base, params=params, timeout=30)
        rows = r.json()
        headers = rows[0]
        df = pd.DataFrame(rows[1:], columns=headers)
        df["GEOID"] = df["state"] + df["county"] + df["tract"] + df["block group"]
        num_cols = [c for c in headers if c not in ("NAME", "state", "county", "tract", "block group")]
        for col in num_cols:
            df[col] = pd.to_numeric(df[col], errors="coerce")
        df["pct_nonwhite"] = 1 - (df["B03002_003E"] / df["B03002_001E"].replace(0, np.nan))
        df["pct_hispanic"] = df["B03002_012E"] / df["B03002_001E"].replace(0, np.nan)
        df["pct_no_vehicle"] = df["B08141_002E"] / df["B08141_001E"].replace(0, np.nan)
        df["median_income"] = df["B19013_001E"]
        print(f"    {len(df)} block groups")
    except Exception as e:
        print(f"    Census API error: {e} – skipping equity analysis")
        return {}

    # Fetch block group geometries via TIGER
    print("    Fetching Travis County block group geometries...")
    try:
        tiger_url = (
            "https://tigerweb.geo.census.gov/arcgis/rest/services/TIGERweb/"
            "tigerWMS_ACS2022/MapServer/10/query"
        )
        params_tiger = {
            "where": "STATE='48' AND COUNTY='453'",
            "outFields": "GEOID",
            "f": "geojson",
            "outSR": "4326",
            "resultRecordCount": 1000,
        }
        r2 = requests.get(tiger_url, params=params_tiger, timeout=60)
        bg_gdf = gpd.GeoDataFrame.from_features(r2.json()["features"], crs=WGS84)
        bg_gdf = bg_gdf.merge(df[["GEOID", "median_income", "pct_nonwhite",
                                   "pct_hispanic", "pct_no_vehicle"]], on="GEOID", how="left")
    except Exception as e:
        print(f"    TIGER error: {e}")
        return {}

    # Spatial join routes → block groups
    routes_proj = routes_gdf.to_crs(AUSTIN_CRS)
    bg_proj = bg_gdf.to_crs(AUSTIN_CRS)
    joined = gpd.sjoin(routes_proj, bg_proj[["GEOID", "median_income", "pct_nonwhite",
                                              "pct_hispanic", "pct_no_vehicle", "geometry"]],
                       how="left", predicate="intersects")

    # Run equity statistics
    eq = {}

    # Income quartile ANOVA
    joined = joined.copy()
    valid_income = joined["median_income"].dropna()
    if len(valid_income) > 10:
        joined["income_quartile"] = pd.qcut(
            joined["median_income"].fillna(valid_income.median()),
            q=4, labels=["Q1 (Lowest)", "Q2", "Q3", "Q4 (Highest)"], duplicates="drop"
        )
        groups = [g["canopy_pct"].dropna().values
                  for _, g in joined.groupby("income_quartile", observed=True)
                  if len(g) > 1]
        if len(groups) >= 2:
            f_stat, p_val = stats.f_oneway(*groups)
            eq["income_anova"] = {
                "f_statistic": round(float(f_stat), 3),
                "p_value": round(float(p_val), 4),
                "significant": bool(p_val < 0.05),
                "mean_canopy_by_quartile": {
                    q: round(float(joined[joined["income_quartile"] == q]["canopy_pct"].mean()), 1)
                    for q in ["Q1 (Lowest)", "Q2", "Q3", "Q4 (Highest)"]
                    if q in joined["income_quartile"].values
                },
            }

    # Race t-test
    med_nw = joined["pct_nonwhite"].median()
    if not np.isnan(med_nw):
        hi = joined[joined["pct_nonwhite"] >= med_nw]["canopy_pct"].dropna()
        lo = joined[joined["pct_nonwhite"] < med_nw]["canopy_pct"].dropna()
        if len(hi) > 1 and len(lo) > 1:
            t_stat, p_val = stats.ttest_ind(hi, lo)
            eq["race_ttest"] = {
                "t_statistic": round(float(t_stat), 3),
                "p_value": round(float(p_val), 4),
                "significant": bool(p_val < 0.05),
                "mean_canopy_high_minority": round(float(hi.mean()), 1),
                "mean_canopy_low_minority": round(float(lo.mean()), 1),
                "canopy_gap_pct_points": round(float(lo.mean() - hi.mean()), 1),
            }

    # School-level summary
    school_summary = []
    for name, grp in routes_gdf.groupby("school_name"):
        school_summary.append({
            "school_name": name,
            "avg_canopy": round(float(grp["canopy_pct"].mean()), 1),
            "min_canopy": round(float(grp["canopy_pct"].min()), 1),
            "num_routes": int(len(grp)),
            "exposure_class": grp["exposure_class"].mode().iloc[0] if len(grp) > 0 else "",
        })
    school_summary.sort(key=lambda x: x["avg_canopy"])
    eq["school_summary"] = school_summary

    # Overall stats
    eq["overall"] = {
        "total_routes": int(len(routes_gdf)),
        "mean_canopy_pct": round(float(routes_gdf["canopy_pct"].mean()), 1),
        "pct_high_exposure": round(float((routes_gdf["canopy_pct"] < 25).mean() * 100), 1),
        "pct_adequate_shade": round(float((routes_gdf["canopy_pct"] >= 50).mean() * 100), 1),
        "total_schools": int(routes_gdf["school_name"].nunique()),
    }

    return eq


# ── MAIN ─────────────────────────────────────────────────────────────────────
if __name__ == "__main__":
    print("=" * 60)
    print("  Shade Deficit – Full Analysis Pipeline")
    print("  Study Area: Austin, Texas")
    print("=" * 60)

    schools = fetch_schools()
    schools.to_file(DATA_DIR / "schools.geojson", driver="GeoJSON")

    canopy = fetch_canopy()
    # Save a 5000-tree sample for the web map (full dataset is too large)
    canopy_sample = canopy.sample(min(5000, len(canopy)), random_state=42)
    canopy_sample.to_file(DATA_DIR / "canopy_sample.geojson", driver="GeoJSON")
    print(f"    Saved canopy_sample.geojson ({len(canopy_sample)} polygons)")

    G = fetch_osm_network()

    routes_gdf, segments_gdf = generate_routes_and_canopy(schools, canopy, G)
    routes_gdf.to_file(DATA_DIR / "routes.geojson", driver="GeoJSON")
    segments_gdf.to_file(DATA_DIR / "segments.geojson", driver="GeoJSON")
    print(f"    Saved routes.geojson and segments.geojson")

    # Top 100 priority segments
    if len(segments_gdf) > 0:
        top100 = segments_gdf.nlargest(100, "priority_score")
        top100.to_file(DATA_DIR / "top100_priority.geojson", driver="GeoJSON")
        print(f"    Saved top100_priority.geojson")

    equity = fetch_census_and_equity(routes_gdf)
    with open(DATA_DIR / "equity_summary.json", "w") as f:
        json.dump(equity, f, indent=2, default=str)
    print(f"    Saved equity_summary.json")

    print("\n" + "=" * 60)
    print("  Pipeline complete!")
    if "overall" in equity:
        ov = equity["overall"]
        print(f"  {ov['total_routes']} routes across {ov['total_schools']} schools")
        print(f"  Mean canopy: {ov['mean_canopy_pct']}%")
        print(f"  High exposure routes: {ov['pct_high_exposure']}%")
    print("=" * 60)
