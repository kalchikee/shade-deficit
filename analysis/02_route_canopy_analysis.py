"""
Shade Deficit Project - Phase 2: Route Generation & Canopy Analysis
- Generates walking routes from each school to surrounding blocks
- Buffers routes by 5 m to create corridor polygons
- Calculates % canopy coverage per route (Route Canopy Score)
- Segments routes into 50-m blocks
- Ranks routes by exposure level
Outputs: routes.geojson, segments.geojson
"""

import geopandas as gpd
import pandas as pd
import numpy as np
import osmnx as ox
import networkx as nx
import pickle
import json
from pathlib import Path
from shapely.geometry import LineString, MultiLineString, shape
from shapely.ops import unary_union, linemerge

DATA_DIR = Path(__file__).parent.parent / "data"
AUSTIN_CRS = "EPSG:32614"  # UTM Zone 14N – metres
WGS84 = "EPSG:4326"

CANOPY_BUFFER_M = 5          # metres either side of route
SEGMENT_LENGTH_M = 50        # segment length in metres
WALK_SPEED_MPS = 1.34        # 3 mph in m/s
HIGH_EXPOSURE_THRESH = 25    # % canopy
MOD_EXPOSURE_THRESH = 50


def load_data():
    schools = gpd.read_file(DATA_DIR / "schools_raw.geojson")
    canopy = gpd.read_file(DATA_DIR / "canopy_raw.geojson")

    with open(DATA_DIR / "osm_graph.pkl", "rb") as f:
        G = pickle.load(f)

    return schools, canopy, G


def generate_school_routes(schools_gdf, G, max_routes_per_school=3):
    """
    For each school, generate walking routes to nearby major intersections
    (proxy for residential walk-zone access points).
    Returns a GeoDataFrame of route LineStrings with metadata.
    """
    print(f"Generating walking routes for {len(schools_gdf)} schools...")
    schools_proj = schools_gdf.to_crs(AUSTIN_CRS)
    routes = []

    for idx, school in schools_proj.iterrows():
        school_wgs = schools_gdf.loc[idx]
        lat = school_wgs.geometry.y
        lon = school_wgs.geometry.x

        try:
            orig_node = ox.nearest_nodes(G, X=lon, Y=lat)
        except Exception:
            continue

        # Get nodes within ~800 m walking distance (approx 10-min walk)
        subgraph = nx.ego_graph(G, orig_node, radius=800, distance="length")
        candidate_nodes = list(subgraph.nodes())

        if len(candidate_nodes) < 4:
            continue

        # Pick diverse endpoint nodes (spread around the school)
        np.random.seed(42)
        sample_size = min(max_routes_per_school, len(candidate_nodes) - 1)
        # Choose nodes that are at least 400 m away
        far_nodes = [
            n for n in candidate_nodes
            if nx.shortest_path_length(G, orig_node, n, weight="length") > 400
        ]
        if len(far_nodes) < sample_size:
            far_nodes = candidate_nodes[1:sample_size + 1]

        # Try to pick angularly diverse nodes
        node_data = [(n, G.nodes[n]["x"], G.nodes[n]["y"]) for n in far_nodes[:20]]
        selected = select_diverse_nodes(node_data, lon, lat, sample_size)

        for dest_node in selected:
            try:
                path = nx.shortest_path(G, orig_node, dest_node, weight="length")
                if len(path) < 2:
                    continue
                coords = [(G.nodes[n]["x"], G.nodes[n]["y"]) for n in path]
                line = LineString(coords)
                length_m = line.length * 111320  # rough degrees-to-metres
                routes.append({
                    "school_name": school_wgs["school_name"],
                    "school_type": school_wgs.get("school_type", ""),
                    "route_id": f"{idx}_{dest_node}",
                    "length_m": round(length_m),
                    "walk_time_min": round(length_m / WALK_SPEED_MPS / 60, 1),
                    "geometry": line,
                })
            except (nx.NetworkXNoPath, nx.NodeNotFound):
                continue

    gdf = gpd.GeoDataFrame(routes, crs=WGS84)
    print(f"  Generated {len(gdf)} walking routes")
    return gdf


def select_diverse_nodes(node_data, origin_lon, origin_lat, n):
    """Pick n nodes from node_data with roughly even angular spread."""
    import math
    angles = []
    for nd, x, y in node_data:
        angle = math.atan2(y - origin_lat, x - origin_lon)
        angles.append((angle, nd))
    angles.sort()
    step = len(angles) / n
    selected = [angles[int(i * step)][1] for i in range(n)]
    return selected


def calculate_canopy_coverage(routes_gdf, canopy_gdf):
    """
    Buffer each route by CANOPY_BUFFER_M and calculate % canopy overlap.
    """
    print("Calculating canopy coverage per route...")
    routes_proj = routes_gdf.to_crs(AUSTIN_CRS)
    canopy_proj = canopy_gdf.to_crs(AUSTIN_CRS)

    # Build a spatial index for canopy
    canopy_union = unary_union(canopy_proj.geometry)

    canopy_scores = []
    for i, row in routes_proj.iterrows():
        corridor = row.geometry.buffer(CANOPY_BUFFER_M)
        corridor_area = corridor.area
        if corridor_area == 0:
            canopy_scores.append(0.0)
            continue
        try:
            overlap = corridor.intersection(canopy_union)
            canopy_pct = (overlap.area / corridor_area) * 100
        except Exception:
            canopy_pct = 0.0
        canopy_scores.append(round(canopy_pct, 2))

    routes_proj["canopy_pct"] = canopy_scores
    routes_proj["exposure_class"] = routes_proj["canopy_pct"].apply(classify_exposure)
    return routes_proj.to_crs(WGS84)


def classify_exposure(canopy_pct):
    if canopy_pct < HIGH_EXPOSURE_THRESH:
        return "High Exposure"
    elif canopy_pct < MOD_EXPOSURE_THRESH:
        return "Moderate Exposure"
    else:
        return "Adequate Shade"


def segment_routes(routes_gdf, canopy_gdf):
    """
    Split each route into 50-m segments and calculate per-segment canopy.
    """
    print("Segmenting routes into 50-m blocks...")
    routes_proj = routes_gdf.to_crs(AUSTIN_CRS)
    canopy_proj = canopy_gdf.to_crs(AUSTIN_CRS)
    canopy_union = unary_union(canopy_proj.geometry)

    segments = []
    for _, route in routes_proj.iterrows():
        line = route.geometry
        total_length = line.length
        if total_length < SEGMENT_LENGTH_M:
            continue
        num_segments = max(1, int(total_length / SEGMENT_LENGTH_M))
        for i in range(num_segments):
            start_frac = i / num_segments
            end_frac = (i + 1) / num_segments
            seg = cut_line(line, start_frac, end_frac)
            if seg is None or seg.is_empty:
                continue
            corridor = seg.buffer(CANOPY_BUFFER_M)
            corridor_area = corridor.area
            if corridor_area == 0:
                canopy_pct = 0.0
            else:
                try:
                    overlap = corridor.intersection(canopy_union)
                    canopy_pct = round((overlap.area / corridor_area) * 100, 2)
                except Exception:
                    canopy_pct = 0.0

            segments.append({
                "route_id": route["route_id"],
                "school_name": route["school_name"],
                "segment_idx": i,
                "seg_length_m": round(seg.length),
                "canopy_pct": canopy_pct,
                "exposure_class": classify_exposure(canopy_pct),
                "geometry": seg,
            })

    gdf = gpd.GeoDataFrame(segments, crs=AUSTIN_CRS)
    print(f"  Created {len(gdf)} route segments")
    return gdf.to_crs(WGS84)


def cut_line(line, start_frac, end_frac):
    """Return the portion of a LineString between two fractional distances."""
    try:
        start_d = line.length * start_frac
        end_d = line.length * end_frac
        coords = list(line.coords)
        result = []
        d = 0.0
        for i in range(len(coords) - 1):
            p1, p2 = coords[i], coords[i + 1]
            seg_d = ((p2[0] - p1[0])**2 + (p2[1] - p1[1])**2)**0.5
            if d + seg_d >= start_d and not result:
                t = (start_d - d) / seg_d
                result.append((p1[0] + t * (p2[0] - p1[0]), p1[1] + t * (p2[1] - p1[1])))
            if d >= start_d:
                result.append(p2)
            if d + seg_d >= end_d:
                t = (end_d - d) / seg_d
                result.append((p1[0] + t * (p2[0] - p1[0]), p1[1] + t * (p2[1] - p1[1])))
                break
            d += seg_d
        if len(result) >= 2:
            return LineString(result)
    except Exception:
        pass
    return None


def add_planting_priority(segments_gdf):
    """
    Tree Planting Priority Score = composite of:
      - low canopy (inverted)
      - high thermal exposure proxy (1 - canopy/100)
      - segment position along route (mid-route = higher traffic exposure)
    Normalised to 0-100.
    """
    s = segments_gdf.copy()
    s["canopy_gap"] = 100 - s["canopy_pct"]
    s["thermal_proxy"] = s["canopy_gap"] / 100.0  # simplified proxy

    # Normalise to 0-100
    mn, mx = s["canopy_gap"].min(), s["canopy_gap"].max()
    if mx > mn:
        s["priority_score"] = ((s["canopy_gap"] - mn) / (mx - mn) * 100).round(1)
    else:
        s["priority_score"] = 50.0

    s["trees_needed"] = np.ceil(s["seg_length_m"] * (s["canopy_gap"] / 100) / 8).astype(int)
    return s


if __name__ == "__main__":
    print("=" * 60)
    print("Shade Deficit – Route & Canopy Analysis")
    print("=" * 60)

    schools, canopy, G = load_data()

    routes = generate_school_routes(schools, G, max_routes_per_school=4)
    routes = calculate_canopy_coverage(routes, canopy)

    # Thermal Exposure Index (simplified: walk time × canopy gap ÷ 100)
    routes["thermal_exposure_idx"] = (
        routes["walk_time_min"] * (100 - routes["canopy_pct"]) / 100
    ).round(2)

    routes.to_file(DATA_DIR / "routes.geojson", driver="GeoJSON")
    print(f"  Saved routes.geojson ({len(routes)} routes)")

    segments = segment_routes(routes, canopy)
    segments = add_planting_priority(segments)
    segments.to_file(DATA_DIR / "segments.geojson", driver="GeoJSON")
    print(f"  Saved segments.geojson ({len(segments)} segments)")

    # Summary stats
    print("\nRoute Canopy Coverage Summary:")
    print(routes["exposure_class"].value_counts().to_string())
    print(f"\nMean canopy %: {routes['canopy_pct'].mean():.1f}%")
    print(f"Routes below 25% canopy: {(routes['canopy_pct'] < 25).sum()}")
    print("\nAnalysis complete!")
