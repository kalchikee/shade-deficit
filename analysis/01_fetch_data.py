"""
Shade Deficit Project - Phase 1: Data Acquisition
Fetches real data for Austin, TX:
  - Austin ISD elementary schools from NCES/Austin Open Data
  - Tree canopy polygons from Austin Community Tree Priority Map
  - OSM pedestrian walking network
  - Census ACS demographics (block group level)
Outputs GeoJSON to ../data/
"""

import requests
import geopandas as gpd
import pandas as pd
import osmnx as ox
import json
import time
from shapely.geometry import Point, box
from pathlib import Path

DATA_DIR = Path(__file__).parent.parent / "data"
DATA_DIR.mkdir(exist_ok=True)

# Austin, TX bounding box (approx city limits)
AUSTIN_BBOX = (-97.9383, 30.0986, -97.5616, 30.5171)
AUSTIN_PLACE = "Austin, Texas, USA"
AUSTIN_CRS = "EPSG:32614"   # UTM Zone 14N - metres, good for Austin


# ── 1. Schools ──────────────────────────────────────────────────────────────
def fetch_schools():
    """Austin ISD schools from Austin Open Data (Socrata)."""
    print("Fetching Austin ISD schools...")
    url = "https://data.austintexas.gov/resource/tn4m-by84.json"
    params = {"$limit": 500, "$where": "school_type='Elementary'"}
    r = requests.get(url, params=params, timeout=30)
    data = r.json()

    if not data:
        # Fallback: all school types
        params = {"$limit": 500}
        r = requests.get(url, params=params, timeout=30)
        data = r.json()

    records = []
    for s in data:
        try:
            lat = float(s.get("latitude") or s.get("y") or 0)
            lon = float(s.get("longitude") or s.get("x") or 0)
            if lat == 0 or lon == 0:
                continue
            records.append({
                "school_name": s.get("school_name") or s.get("name") or "Unknown",
                "school_type": s.get("school_type", ""),
                "address": s.get("address", ""),
                "geometry": Point(lon, lat),
            })
        except (ValueError, TypeError):
            continue

    if not records:
        print("  Austin Open Data returned no schools – using NCES EDGE fallback")
        records = fetch_schools_nces()

    gdf = gpd.GeoDataFrame(records, crs="EPSG:4326")
    print(f"  {len(gdf)} schools loaded")
    return gdf


def fetch_schools_nces():
    """Fallback: pull Austin-area elementary schools from NCES EDGE API."""
    url = (
        "https://nces.ed.gov/opengis/rest/services/K12_School_Locations/"
        "EDGE_GEOCODE_PUBLICSCH_2324/FeatureServer/0/query"
    )
    params = {
        "where": "LSTATE='TX' AND LCITY='Austin' AND STYPE=1",
        "outFields": "NAME,ADDRESS,LATCOD,LONCOD",
        "f": "json",
        "$limit": 300,
    }
    r = requests.get(url, params=params, timeout=30)
    feats = r.json().get("features", [])
    records = []
    for f in feats:
        a = f["attributes"]
        lat = float(a.get("LATCOD") or 0)
        lon = float(a.get("LONCOD") or 0)
        if lat and lon:
            records.append({
                "school_name": a.get("NAME", "Unknown"),
                "school_type": "Elementary",
                "address": a.get("ADDRESS", ""),
                "geometry": Point(lon, lat),
            })
    return records


# ── 2. OSM Pedestrian Network ────────────────────────────────────────────────
def fetch_osm_network():
    """Download Austin pedestrian/walk network via OSMnx."""
    print("Downloading Austin OSM walking network (this may take a minute)...")
    G = ox.graph_from_place(AUSTIN_PLACE, network_type="walk", retain_all=False)
    nodes, edges = ox.graph_to_gdfs(G)
    edges = edges.reset_index()
    print(f"  {len(edges)} edge segments, {len(nodes)} nodes")
    return G, nodes, edges


# ── 3. Austin Tree Canopy ────────────────────────────────────────────────────
def fetch_tree_canopy():
    """
    Austin Community Tree Priority Map – canopy polygons via Socrata API.
    Falls back to city urban forest dataset if needed.
    """
    print("Fetching Austin tree canopy data...")

    # Try Austin urban forestry / canopy dataset
    endpoints = [
        # Urban Forest Inventory
        "https://data.austintexas.gov/resource/wrik-xasw.json",
        # Trees dataset (point locations)
        "https://data.austintexas.gov/resource/mbfu-6fxb.json",
    ]

    for url in endpoints:
        try:
            params = {"$limit": 50000}
            r = requests.get(url, params=params, timeout=60)
            if r.status_code == 200:
                data = r.json()
                if data:
                    print(f"  Got {len(data)} records from {url.split('/')[4]}")
                    return parse_tree_points(data)
        except Exception as e:
            print(f"  {url}: {e}")
            continue

    print("  Using OSM landuse=forest + natural=tree_row as canopy proxy")
    return fetch_canopy_osm()


def parse_tree_points(data):
    """Convert tree point records to GeoDataFrame with buffer as canopy."""
    records = []
    for t in data:
        try:
            loc = t.get("location") or {}
            lat = float(t.get("latitude") or loc.get("latitude") or t.get("y") or 0)
            lon = float(t.get("longitude") or loc.get("longitude") or t.get("x") or 0)
            if lat == 0 or lon == 0:
                continue
            records.append({
                "tree_id": t.get("id", ""),
                "species": t.get("common_name", ""),
                "geometry": Point(lon, lat),
            })
        except (ValueError, TypeError):
            continue

    if not records:
        return None

    gdf = gpd.GeoDataFrame(records, crs="EPSG:4326")
    # Buffer each tree point by 5 m crown radius (approx) to get canopy polygon
    gdf_proj = gdf.to_crs(AUSTIN_CRS)
    gdf_proj["geometry"] = gdf_proj.geometry.buffer(5)
    return gdf_proj.to_crs("EPSG:4326")


def fetch_canopy_osm():
    """Download tree/forest polygons from OSM via Overpass."""
    overpass_url = "https://overpass-api.de/api/interpreter"
    # Trees, forests, tree rows in Austin bbox
    west, south, east, north = AUSTIN_BBOX
    query = f"""
    [out:json][timeout:120];
    (
      way["landuse"="forest"]({south},{west},{north},{east});
      way["natural"="wood"]({south},{west},{north},{east});
      way["natural"="tree_row"]({south},{west},{north},{east});
      relation["landuse"="forest"]({south},{west},{north},{east});
    );
    out geom;
    """
    r = requests.post(overpass_url, data=query, timeout=180)
    elements = r.json().get("elements", [])
    print(f"  Got {len(elements)} OSM canopy features")

    polys = []
    from shapely.geometry import Polygon, LineString
    for el in elements:
        if el.get("type") == "way" and "geometry" in el:
            coords = [(n["lon"], n["lat"]) for n in el["geometry"]]
            if len(coords) >= 3:
                try:
                    polys.append({"geometry": Polygon(coords), "source": "osm"})
                except Exception:
                    pass

    if not polys:
        return None
    gdf = gpd.GeoDataFrame(polys, crs="EPSG:4326")
    return gdf


# ── 4. Census ACS Demographics ──────────────────────────────────────────────
def fetch_census_acs():
    """
    Pull ACS 5-year block group data for Travis County (Austin) via Census API.
    Variables: median income, race/ethnicity, children under 18, vehicle ownership.
    """
    print("Fetching Census ACS demographics for Travis County...")
    # ACS 5-year 2022 block group data
    # Travis County FIPS: state=48, county=453
    base = "https://api.census.gov/data/2022/acs/acs5"
    variables = ",".join([
        "B19013_001E",   # Median household income
        "B03002_001E",   # Total population (race table)
        "B03002_003E",   # Non-Hispanic White
        "B03002_012E",   # Hispanic/Latino
        "B03002_004E",   # Non-Hispanic Black
        "B09001_001E",   # Children under 18
        "B08141_001E",   # Total workers (vehicle availability base)
        "B08141_002E",   # No vehicle available
        "NAME",
    ])
    params = {
        "get": variables,
        "for": "block group:*",
        "in": "state:48 county:453",
    }
    r = requests.get(base, params=params, timeout=30)
    rows = r.json()
    headers = rows[0]
    df = pd.DataFrame(rows[1:], columns=headers)

    # GEOID for joining to shapefiles
    df["GEOID"] = df["state"] + df["county"] + df["tract"] + df["block group"]
    numeric_cols = [c for c in headers if c not in ("NAME", "state", "county", "tract", "block group")]
    for col in numeric_cols:
        df[col] = pd.to_numeric(df[col], errors="coerce")

    # Derived columns
    df["pct_nonwhite"] = 1 - (df["B03002_003E"] / df["B03002_001E"].replace(0, pd.NA))
    df["pct_hispanic"] = df["B03002_012E"] / df["B03002_001E"].replace(0, pd.NA)
    df["pct_no_vehicle"] = df["B08141_002E"] / df["B08141_001E"].replace(0, pd.NA)
    df["median_income"] = df["B19013_001E"]
    df["children_under18"] = df["B09001_001E"]

    print(f"  {len(df)} block groups loaded")
    return df


if __name__ == "__main__":
    print("=" * 60)
    print("Shade Deficit – Data Acquisition")
    print("=" * 60)

    # Schools
    schools = fetch_schools()
    schools.to_file(DATA_DIR / "schools_raw.geojson", driver="GeoJSON")
    print(f"  Saved schools_raw.geojson ({len(schools)} records)")

    # OSM network
    G, nodes, edges = fetch_osm_network()
    # Save edges as GeoJSON (we'll use them in the route analysis)
    edges[["osmid", "name", "highway", "length", "geometry"]].to_file(
        DATA_DIR / "osm_edges_raw.geojson", driver="GeoJSON"
    )
    print(f"  Saved osm_edges_raw.geojson")

    # Save the graph for use in route generation
    import pickle
    with open(DATA_DIR / "osm_graph.pkl", "wb") as f:
        pickle.dump(G, f)
    print(f"  Saved osm_graph.pkl")

    # Tree canopy
    canopy = fetch_tree_canopy()
    if canopy is not None:
        canopy.to_file(DATA_DIR / "canopy_raw.geojson", driver="GeoJSON")
        print(f"  Saved canopy_raw.geojson ({len(canopy)} records)")
    else:
        print("  WARNING: No canopy data retrieved")

    # Census ACS
    census_df = fetch_census_acs()
    census_df.to_csv(DATA_DIR / "census_acs_raw.csv", index=False)
    print(f"  Saved census_acs_raw.csv")

    print("\nData acquisition complete!")
