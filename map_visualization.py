"""
Interactive Map Visualization for Location Data using Flask
============================================================
Views:
1. Locations View - Plot locations from final_location_data.csv
2. Network View - Plot locations with cross-shopping edges
3. Site Scores View - Heatmap of site selection scores
4. Deprivation View - City deprivation analysis
5. Communities View - Network community clusters
6. Analytics Dashboard - Statistics and recommendations

API Endpoints:
- /api/locations - Get filtered locations
- /api/network - Get network edges
- /api/site-scores - Get site score data
- /api/deprivation - Get city deprivation scores
- /api/recommend - Get site recommendations for a brand
- /api/gaps - Gap analysis for a location
- /api/search - Search locations
- /api/stats - Overall statistics

Usage: python map_visualization.py
Then open http://localhost:8053 in your browser
"""

import pandas as pd
import numpy as np
import json
import os
from flask import Flask, render_template_string, jsonify, request
from collections import defaultdict
import networkx as nx
from math import radians, sin, cos, sqrt, atan2

# ============================================================
# LOAD DATA
# ============================================================
SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
DATA_DIR = os.path.join(SCRIPT_DIR, 'data')
ANALYSIS_DIR = os.path.join(DATA_DIR, 'analysis')

print("=" * 60)
print("DFW Site Selection Map Visualization")
print("=" * 60)

# Load location data (prefer parquet for speed)
LOCATION_PARQUET = os.path.join(DATA_DIR, 'final_location_data.parquet')
LOCATION_CSV = os.path.join(DATA_DIR, 'final_location_data.csv')

if os.path.exists(LOCATION_PARQUET):
    print("Loading location data from parquet...")
    df = pd.read_parquet(LOCATION_PARQUET)
else:
    print("Loading location data from CSV...")
    df = pd.read_csv(LOCATION_CSV)
print(f"  Locations: {len(df):,}")

# Clean data
df = df.dropna(subset=['LATITUDE', 'LONGITUDE'])
df['BRAND_NAME'] = df['BRAND_NAME'].fillna('Unknown Brand')
df['LOCATION_NAME'] = df['LOCATION_NAME'].fillna('Unknown Location')
df['TOP_CATEGORY'] = df['TOP_CATEGORY'].fillna('Unknown Category')
df['SUB_CATEGORY'] = df['SUB_CATEGORY'].fillna('Unknown')
df['CITY'] = df['CITY'].fillna('Unknown City')
df['county_name'] = df['county_name'].fillna('Unknown County')
df['STREET_ADDRESS'] = df['STREET_ADDRESS'].fillna('')

# Create lookups
placekey_coords = df.set_index('PLACEKEY')[['LATITUDE', 'LONGITUDE', 'LOCATION_NAME', 'BRAND_NAME']].to_dict('index')
placekey_geo = df.set_index('PLACEKEY')[['county_name', 'CITY']].to_dict('index')

# Load pre-computed edges
edges_df = None
EDGES_PARQUET = os.path.join(DATA_DIR, 'network_edges.parquet')
EDGES_CSV = os.path.join(DATA_DIR, 'network_edges.csv')

if os.path.exists(EDGES_PARQUET):
    edges_df = pd.read_parquet(EDGES_PARQUET)
    print(f"  Network edges: {len(edges_df):,}")
elif os.path.exists(EDGES_CSV):
    edges_df = pd.read_csv(EDGES_CSV)
    print(f"  Network edges: {len(edges_df):,}")
else:
    print("  Network edges: Not available")

# Load site scores (from Phase 5)
site_scores_df = None
SITE_SCORES_FILE = os.path.join(ANALYSIS_DIR, 'site_scores.csv')
if os.path.exists(SITE_SCORES_FILE):
    site_scores_df = pd.read_csv(SITE_SCORES_FILE)
    print(f"  Site scores: {len(site_scores_df):,}")
else:
    print("  Site scores: Not available (run phase5_site_selection.py)")

# Load deprivation scores
deprivation_df = None
DEPRIVATION_FILE = os.path.join(ANALYSIS_DIR, 'city_deprivation_scores.csv')
if os.path.exists(DEPRIVATION_FILE):
    deprivation_df = pd.read_csv(DEPRIVATION_FILE)
    print(f"  Deprivation scores: {len(deprivation_df):,} cities")
else:
    print("  Deprivation scores: Not available")

# Load association rules for gap analysis
rules_df = None
brand_rules = defaultdict(list)
RULES_FILE = os.path.join(ANALYSIS_DIR, 'association_rules.csv')
if os.path.exists(RULES_FILE):
    rules_df = pd.read_csv(RULES_FILE)
    for _, rule in rules_df.iterrows():
        brand_rules[rule['antecedent']].append({
            'consequent': rule['consequent'],
            'confidence': rule['confidence'],
            'lift': rule['lift'],
            'edge_count': int(rule.get('edge_count', 0))
        })
    print(f"  Association rules: {len(rules_df):,}")
else:
    print("  Association rules: Not available")

# Load brand cooccurrence
cooccur_df = None
COOCCUR_FILE = os.path.join(ANALYSIS_DIR, 'brand_cooccurrence.csv')
if os.path.exists(COOCCUR_FILE):
    cooccur_df = pd.read_csv(COOCCUR_FILE)
    print(f"  Brand pairs: {len(cooccur_df):,}")

# Load phase analysis JSON files
phase_data = {}
for phase in ['phase2_topology_analysis', 'phase3_node_importance',
              'phase4_spatial_analysis', 'phase5_site_selection']:
    json_file = os.path.join(ANALYSIS_DIR, f'{phase}.json')
    if os.path.exists(json_file):
        with open(json_file, 'r') as f:
            phase_data[phase] = json.load(f)

# Get unique values for filters
categories = ['All'] + sorted(df['TOP_CATEGORY'].unique().tolist())
counties = ['All'] + sorted(df['county_name'].unique().tolist())
cities = ['All'] + sorted(df['CITY'].unique().tolist())
brands = sorted(df['BRAND_NAME'].unique().tolist())

# ============================================================
# LOAD ROAD NETWORK FOR DISTANCE CALCULATION
# ============================================================
road_network = None
ROAD_NETWORK_FILE = os.path.join(DATA_DIR, 'dfw_road_network.graphml')

def haversine_distance(lat1, lon1, lat2, lon2):
    """Calculate haversine distance between two points in meters."""
    R = 6371000  # Earth's radius in meters
    lat1, lon1, lat2, lon2 = map(radians, [lat1, lon1, lat2, lon2])
    dlat = lat2 - lat1
    dlon = lon2 - lon1
    a = sin(dlat/2)**2 + cos(lat1) * cos(lat2) * sin(dlon/2)**2
    c = 2 * atan2(sqrt(a), sqrt(1-a))
    return R * c

def find_nearest_node(G, lat, lon):
    """Find the nearest network node to a given lat/lon coordinate."""
    min_dist = float('inf')
    nearest = None
    for node, data in G.nodes(data=True):
        node_lat = data.get('y', 0)
        node_lon = data.get('x', 0)
        dist = haversine_distance(lat, lon, node_lat, node_lon)
        if dist < min_dist:
            min_dist = dist
            nearest = node
    return nearest, min_dist

def get_road_distance(G, lat1, lon1, lat2, lon2, max_snap_dist=500):
    """
    Calculate road network distance between two points.
    Returns distance in meters, or None if unreachable.
    max_snap_dist: maximum distance to snap to nearest road node (meters)
    """
    if G is None:
        return None

    # Find nearest nodes
    node1, snap1 = find_nearest_node(G, lat1, lon1)
    node2, snap2 = find_nearest_node(G, lat2, lon2)

    # Check if points are too far from road network
    if snap1 > max_snap_dist or snap2 > max_snap_dist:
        return None

    if node1 is None or node2 is None:
        return None

    try:
        # Calculate shortest path length
        path_length = nx.shortest_path_length(G, node1, node2, weight='length')
        # Add snap distances
        return path_length + snap1 + snap2
    except nx.NetworkXNoPath:
        return None

# Build spatial index for faster node lookup
node_coords = None
node_ids = None

if os.path.exists(ROAD_NETWORK_FILE):
    print("\nLoading road network for distance calculation...")
    try:
        road_network = nx.read_graphml(ROAD_NETWORK_FILE)
        print(f"  Road network nodes: {road_network.number_of_nodes():,}")
        print(f"  Road network edges: {road_network.number_of_edges():,}")

        # Convert edge 'length' attribute from string to float (GraphML stores as strings)
        print("  Converting edge lengths to numeric...")
        for u, v, data in road_network.edges(data=True):
            if 'length' in data:
                try:
                    data['length'] = float(data['length'])
                except (ValueError, TypeError):
                    data['length'] = 0.0

        # Build coordinate arrays for faster nearest node lookup
        node_ids = list(road_network.nodes())
        node_coords = np.array([
            [float(road_network.nodes[n].get('y', 0)), float(road_network.nodes[n].get('x', 0))]
            for n in node_ids
        ])
        print("  Built spatial index for node lookup")
    except Exception as e:
        print(f"  Warning: Could not load road network: {e}")
        road_network = None
else:
    print("\nRoad network not found. Gap analysis will use fallback method.")
    print(f"  Expected: {ROAD_NETWORK_FILE}")

def find_nearest_node_fast(lat, lon):
    """Fast nearest node lookup using vectorized haversine."""
    if node_coords is None or node_ids is None:
        return None, float('inf')

    # Vectorized haversine
    R = 6371000
    lat1, lon1 = radians(lat), radians(lon)
    lat2 = np.radians(node_coords[:, 0])
    lon2 = np.radians(node_coords[:, 1])

    dlat = lat2 - lat1
    dlon = lon2 - lon1

    a = np.sin(dlat/2)**2 + cos(lat1) * np.cos(lat2) * np.sin(dlon/2)**2
    c = 2 * np.arctan2(np.sqrt(a), np.sqrt(1-a))
    distances = R * c

    min_idx = np.argmin(distances)
    return node_ids[min_idx], distances[min_idx]

def get_road_distance_fast(lat1, lon1, lat2, lon2, max_snap_dist=500):
    """
    Fast road network distance calculation.
    Returns distance in meters, or None if unreachable.
    """
    if road_network is None:
        return None

    node1, snap1 = find_nearest_node_fast(lat1, lon1)
    node2, snap2 = find_nearest_node_fast(lat2, lon2)

    if snap1 > max_snap_dist or snap2 > max_snap_dist:
        return None

    if node1 is None or node2 is None:
        return None

    try:
        path_length = nx.shortest_path_length(road_network, node1, node2, weight='length')
        return path_length + snap1 + snap2
    except (nx.NetworkXNoPath, nx.NodeNotFound):
        return None

# Pre-compute location coordinates for gap analysis
location_coords = {}
if site_scores_df is not None:
    for _, row in site_scores_df.iterrows():
        pk = row.get('PLACEKEY', '')
        if pk:
            location_coords[pk] = (row['LATITUDE'], row['LONGITUDE'])

# Calculate center
center_lat = df['LATITUDE'].mean()
center_lon = df['LONGITUDE'].mean()

# Build placekey to site score lookup
placekey_to_scores = {}
if site_scores_df is not None:
    placekey_to_scores = site_scores_df.set_index('PLACEKEY').to_dict('index')

print(f"\nData loaded successfully!")

# ============================================================
# FLASK APP
# ============================================================
app = Flask(__name__)

# HTML Template with all views
HTML_TEMPLATE = """
<!DOCTYPE html>
<html>
<head>
    <title>DFW Site Selection Dashboard</title>
    <meta charset="utf-8">
    <meta name="viewport" content="width=device-width, initial-scale=1">
    <link rel="stylesheet" href="https://unpkg.com/leaflet@1.9.4/dist/leaflet.css" />
    <link rel="stylesheet" href="https://unpkg.com/leaflet.markercluster@1.4.1/dist/MarkerCluster.css" />
    <link rel="stylesheet" href="https://unpkg.com/leaflet.markercluster@1.4.1/dist/MarkerCluster.Default.css" />
    <script src="https://cdn.jsdelivr.net/npm/chart.js"></script>
    <style>
        * { margin: 0; padding: 0; box-sizing: border-box; }
        body { font-family: 'Segoe UI', Arial, sans-serif; background: #1a1a2e; color: #eee; }

        .container { display: grid; grid-template-columns: 280px 1fr 320px; grid-template-rows: auto 1fr; height: 100vh; }

        .header {
            grid-column: 1 / -1;
            background: linear-gradient(135deg, #16213e 0%, #1a1a2e 100%);
            padding: 12px 20px;
            display: flex;
            justify-content: space-between;
            align-items: center;
            border-bottom: 1px solid #0f3460;
        }
        .header h1 { font-size: 20px; color: #e94560; }
        .header-stats { display: flex; gap: 25px; }
        .header-stat { text-align: center; }
        .header-stat .value { font-size: 20px; font-weight: bold; color: #00d9ff; }
        .header-stat .label { font-size: 10px; color: #888; text-transform: uppercase; }

        .sidebar {
            background: #16213e;
            padding: 15px;
            overflow-y: auto;
            border-right: 1px solid #0f3460;
        }
        .sidebar h3 { color: #e94560; margin-bottom: 12px; font-size: 12px; text-transform: uppercase; letter-spacing: 1px; }

        .filter-group { margin-bottom: 15px; }
        .filter-group label { display: block; font-size: 11px; color: #888; margin-bottom: 4px; }
        .filter-group select, .filter-group input[type="text"] {
            width: 100%;
            padding: 8px;
            background: #1a1a2e;
            border: 1px solid #0f3460;
            color: #eee;
            border-radius: 4px;
            font-size: 12px;
        }
        .filter-group select:focus, .filter-group input:focus { border-color: #e94560; outline: none; }

        .view-tabs { display: flex; flex-wrap: wrap; gap: 6px; margin-bottom: 15px; }
        .view-tab {
            padding: 6px 10px;
            background: #1a1a2e;
            border: 1px solid #0f3460;
            color: #888;
            cursor: pointer;
            border-radius: 4px;
            font-size: 11px;
            transition: all 0.2s;
        }
        .view-tab:hover { border-color: #e94560; color: #eee; }
        .view-tab.active { background: #e94560; border-color: #e94560; color: white; }

        .map-container { position: relative; }
        #map { height: 100%; width: 100%; background: #0d1117; }

        .right-panel {
            background: #16213e;
            padding: 15px;
            overflow-y: auto;
            border-left: 1px solid #0f3460;
        }

        .panel-section { margin-bottom: 20px; }
        .panel-section h3 {
            color: #e94560;
            margin-bottom: 12px;
            font-size: 12px;
            text-transform: uppercase;
            letter-spacing: 1px;
            border-bottom: 1px solid #0f3460;
            padding-bottom: 8px;
        }

        .stat-grid { display: grid; grid-template-columns: 1fr 1fr; gap: 8px; }
        .stat-card {
            background: #1a1a2e;
            padding: 12px;
            border-radius: 6px;
            text-align: center;
        }
        .stat-card .value { font-size: 18px; font-weight: bold; color: #00d9ff; }
        .stat-card .label { font-size: 10px; color: #888; margin-top: 3px; }

        .list-item {
            background: #1a1a2e;
            padding: 10px;
            margin-bottom: 6px;
            border-radius: 4px;
            cursor: pointer;
            transition: all 0.2s;
            border-left: 3px solid transparent;
        }
        .list-item:hover { background: #0f3460; border-left-color: #e94560; }
        .list-item .name { font-weight: bold; color: #eee; font-size: 12px; }
        .list-item .meta { font-size: 10px; color: #888; margin-top: 2px; }
        .list-item .score {
            float: right;
            background: #e94560;
            padding: 2px 6px;
            border-radius: 3px;
            font-size: 11px;
        }

        .chart-container { height: 180px; margin-bottom: 15px; }

        .recommendation-card {
            background: linear-gradient(135deg, #0f3460 0%, #16213e 100%);
            padding: 12px;
            border-radius: 6px;
            margin-bottom: 8px;
            border-left: 3px solid #00d9ff;
        }
        .recommendation-card .brand { font-weight: bold; color: #00d9ff; font-size: 12px; }
        .recommendation-card .reason { font-size: 11px; color: #888; margin-top: 3px; }
        .recommendation-card .metrics { display: flex; gap: 12px; margin-top: 8px; font-size: 10px; }
        .recommendation-card .metric { color: #e94560; }

        .loading {
            position: absolute;
            top: 50%; left: 50%;
            transform: translate(-50%, -50%);
            background: rgba(0,0,0,0.9);
            color: white;
            padding: 15px 30px;
            border-radius: 6px;
            z-index: 9999;
            display: none;
        }

        .legend {
            position: absolute;
            bottom: 25px;
            left: 10px;
            background: rgba(22, 33, 62, 0.95);
            padding: 12px;
            border-radius: 6px;
            z-index: 1000;
            min-width: 140px;
            font-size: 11px;
        }
        .legend h4 { color: #e94560; margin-bottom: 8px; font-size: 11px; text-transform: uppercase; }
        .legend-item { display: flex; align-items: center; margin: 4px 0; }
        .legend-color { width: 16px; height: 10px; margin-right: 6px; border-radius: 2px; }
        .legend-gradient { height: 12px; border-radius: 2px; margin: 8px 0; }
        .legend-labels { display: flex; justify-content: space-between; font-size: 10px; color: #888; }

        .btn {
            padding: 8px 16px;
            background: #e94560;
            color: white;
            border: none;
            border-radius: 4px;
            cursor: pointer;
            font-size: 12px;
            transition: all 0.2s;
            width: 100%;
        }
        .btn:hover { background: #ff6b6b; }

        .tabs { display: flex; border-bottom: 1px solid #0f3460; margin-bottom: 12px; }
        .tab {
            padding: 8px 12px;
            cursor: pointer;
            color: #888;
            font-size: 11px;
            border-bottom: 2px solid transparent;
        }
        .tab:hover { color: #eee; }
        .tab.active { color: #e94560; border-bottom-color: #e94560; }

        .tab-content { display: none; }
        .tab-content.active { display: block; }

        .search-box { position: relative; margin-bottom: 15px; }
        .search-box input {
            width: 100%;
            padding: 10px 12px;
            background: #1a1a2e;
            border: 1px solid #0f3460;
            color: #eee;
            border-radius: 4px;
            font-size: 12px;
        }
        .search-results {
            position: absolute;
            top: 100%;
            left: 0;
            right: 0;
            background: #16213e;
            border: 1px solid #0f3460;
            border-radius: 0 0 4px 4px;
            max-height: 250px;
            overflow-y: auto;
            z-index: 100;
            display: none;
        }
        .search-result-item {
            padding: 8px 12px;
            cursor: pointer;
            border-bottom: 1px solid #0f3460;
            font-size: 12px;
        }
        .search-result-item:hover { background: #0f3460; }

        .info-box {
            background: #1a1a2e;
            border: 1px solid #0f3460;
            border-radius: 4px;
            padding: 10px;
            font-size: 11px;
            color: #888;
            margin-bottom: 15px;
        }
    </style>
</head>
<body>
    <div class="container">
        <div class="header">
            <div>
                <h1>DFW Site Selection Dashboard</h1>
                <div style="font-size: 11px; color: #888; margin-top: 3px;">Network Science & Spatial Analysis</div>
            </div>
            <div class="header-stats">
                <div class="header-stat">
                    <div class="value">{{ total_pois }}</div>
                    <div class="label">POIs</div>
                </div>
                <div class="header-stat">
                    <div class="value">{{ total_brands }}</div>
                    <div class="label">Brands</div>
                </div>
                <div class="header-stat">
                    <div class="value">{{ total_communities }}</div>
                    <div class="label">Communities</div>
                </div>
                <div class="header-stat">
                    <div class="value">{{ total_cities }}</div>
                    <div class="label">Cities</div>
                </div>
            </div>
        </div>

        <div class="sidebar">
            <h3>Map Views</h3>
            <div class="view-tabs">
                <div class="view-tab active" data-view="locations">Locations</div>
                <div class="view-tab" data-view="network">Network</div>
                <div class="view-tab" data-view="site_scores">Site Scores</div>
                <div class="view-tab" data-view="deprivation">Deprivation</div>
                <div class="view-tab" data-view="communities">Communities</div>
                <div class="view-tab" data-view="categories">Categories</div>
            </div>

            <h3>Filters</h3>
            <div class="filter-group">
                <label>Category</label>
                <select id="filter-category">
                    {% for cat in categories %}
                    <option value="{{ cat }}">{{ cat }}</option>
                    {% endfor %}
                </select>
            </div>

            <div class="filter-group">
                <label>County</label>
                <select id="filter-county">
                    {% for county in counties %}
                    <option value="{{ county }}">{{ county }}</option>
                    {% endfor %}
                </select>
            </div>

            <div class="filter-group">
                <label>City</label>
                <select id="filter-city">
                    {% for city in cities %}
                    <option value="{{ city }}">{{ city }}</option>
                    {% endfor %}
                </select>
            </div>

            <div id="network-options" style="display:none;">
                <h3 style="margin-top:15px;">Network Options</h3>
                <div class="filter-group">
                    <label>Network Type</label>
                    <select id="network-type">
                        <option value="all">All Combined</option>
                        <option value="physical">Physical Brands</option>
                        <option value="local">Local Brands</option>
                        <option value="same_category">Same Category</option>
                    </select>
                </div>
                <div class="filter-group">
                    <label>Min Edge Weight</label>
                    <select id="min-weight">
                        <option value="5">5+</option>
                        <option value="10" selected>10+</option>
                        <option value="20">20+</option>
                        <option value="50">50+</option>
                    </select>
                </div>
                <div class="filter-group">
                    <label>Edge Limit</label>
                    <select id="edge-limit">
                        <option value="1000">1,000</option>
                        <option value="2000" selected>2,000</option>
                        <option value="5000">5,000</option>
                    </select>
                </div>
            </div>

            <h3 style="margin-top:20px;">Site Recommendation</h3>
            <div class="filter-group">
                <label>Brand to Place</label>
                <select id="recommend-brand">
                    <option value="">Select a brand...</option>
                    {% for brand in top_brands %}
                    <option value="{{ brand }}">{{ brand }}</option>
                    {% endfor %}
                </select>
            </div>
            <button class="btn" onclick="getRecommendations()">Find Best Sites</button>

            <div id="recommendations" style="margin-top: 12px;"></div>
        </div>

        <div class="map-container">
            <div id="map"></div>
            <div class="loading" id="loading">Loading...</div>
            <div class="legend" id="legend"></div>
        </div>

        <div class="right-panel">
            <div class="search-box">
                <input type="text" id="search-input" placeholder="Search locations, brands...">
                <div class="search-results" id="search-results"></div>
            </div>

            <div class="tabs">
                <div class="tab active" data-tab="top-locations">Top Sites</div>
                <div class="tab" data-tab="analytics">Analytics</div>
                <div class="tab" data-tab="gaps">Gap Analysis</div>
            </div>

            <div class="tab-content active" id="tab-top-locations">
                <div class="panel-section">
                    <h3>Top Sites by Score</h3>
                    <div id="top-sites-list"></div>
                </div>
            </div>

            <div class="tab-content" id="tab-analytics">
                <div class="panel-section">
                    <h3>Network Statistics</h3>
                    <div class="stat-grid">
                        <div class="stat-card">
                            <div class="value" id="stat-nodes">-</div>
                            <div class="label">Nodes</div>
                        </div>
                        <div class="stat-card">
                            <div class="value" id="stat-edges">-</div>
                            <div class="label">Edges</div>
                        </div>
                        <div class="stat-card">
                            <div class="value" id="stat-modularity">-</div>
                            <div class="label">Modularity</div>
                        </div>
                        <div class="stat-card">
                            <div class="value" id="stat-clusters">-</div>
                            <div class="label">Clusters</div>
                        </div>
                    </div>
                </div>

                <div class="panel-section">
                    <h3>Category Distribution</h3>
                    <div class="chart-container">
                        <canvas id="category-chart"></canvas>
                    </div>
                </div>

                <div class="panel-section">
                    <h3>Most Deprived Cities</h3>
                    <div id="deprived-cities-list"></div>
                </div>
            </div>

            <div class="tab-content" id="tab-gaps">
                <div class="panel-section">
                    <h3>Gap Analysis</h3>
                    <div class="filter-group" style="margin-bottom:10px;">
                        <label>Search Radius</label>
                        <select id="gap-radius">
                            <option value="1609">1 mile</option>
                            <option value="3219">2 miles</option>
                            <option value="4828">3 miles</option>
                            <option value="8047" selected>5 miles</option>
                            <option value="16093">10 miles</option>
                        </select>
                    </div>
                    <div class="info-box">
                        Click on a location to see missing stores. Distance is calculated using road network.
                    </div>
                    <div id="gap-analysis-results">
                        <div style="text-align: center; color: #666; padding: 20px;">
                            Select a location to analyze
                        </div>
                    </div>
                </div>

                <div class="panel-section">
                    <h3>Top Brand Pairs</h3>
                    <div id="brand-pairs-list"></div>
                </div>
            </div>
        </div>
    </div>

    <script src="https://unpkg.com/leaflet@1.9.4/dist/leaflet.js"></script>
    <script src="https://unpkg.com/leaflet.markercluster@1.4.1/dist/leaflet.markercluster.js"></script>
    <script src="https://unpkg.com/leaflet.heat@0.2.0/dist/leaflet-heat.js"></script>
    <script>
        // State
        let currentView = 'locations';
        let markers = L.markerClusterGroup({ maxClusterRadius: 50 });
        let heatLayer = null;
        let edgeLines = L.layerGroup();

        // Initialize map
        const map = L.map('map').setView([{{ center_lat }}, {{ center_lon }}], 10);

        L.tileLayer('https://{s}.basemaps.cartocdn.com/dark_all/{z}/{x}/{y}{r}.png', {
            attribution: '&copy; OpenStreetMap &copy; CARTO'
        }).addTo(map);

        map.addLayer(markers);

        // Color scales
        const colorScales = {
            site_scores: ['#1a1a2e', '#0f3460', '#00d9ff', '#00b894', '#fdcb6e'],
            deprivation: ['#00d9ff', '#00b894', '#fdcb6e', '#e17055', '#d63031'],
            communities: ['#e94560', '#00d9ff', '#00b894', '#fdcb6e', '#a29bfe', '#fd79a8', '#74b9ff', '#55efc4', '#ffeaa7', '#fab1a0',
                         '#81ecec', '#dfe6e9', '#636e72', '#b2bec3', '#ff7675', '#a29bfe', '#74b9ff', '#55efc4', '#ffeaa7', '#fab1a0'],
            categories: {
                'Restaurants and Other Eating Places': '#e74c3c',
                'Grocery Stores': '#27ae60',
                'Gasoline Stations': '#f39c12',
                'Health and Personal Care Stores': '#9b59b6',
                'General Merchandise Stores': '#c0392b',
                'Clothing and Clothing Accessories Stores': '#e91e63',
                'Building Material and Supplies Dealers': '#1e8449',
                'Electronics and Appliance Stores': '#3498db',
                'Specialty Food Stores': '#00bcd4',
                'Other': '#666'
            }
        };

        function getColor(value, min, max, scale) {
            if (max === min) return scale[Math.floor(scale.length / 2)];
            const normalized = (value - min) / (max - min);
            const index = Math.min(Math.floor(normalized * scale.length), scale.length - 1);
            return scale[Math.max(0, index)];
        }

        function updateLegend(view, minVal, maxVal) {
            const legend = document.getElementById('legend');
            let html = '<h4>' + view.replace('_', ' ') + '</h4>';

            if (view === 'categories') {
                for (const [cat, color] of Object.entries(colorScales.categories).slice(0, 8)) {
                    const shortCat = cat.length > 18 ? cat.substring(0, 18) + '...' : cat;
                    html += `<div class="legend-item"><div class="legend-color" style="background:${color}"></div>${shortCat}</div>`;
                }
            } else if (view === 'communities') {
                html += '<div class="legend-item">Colors represent different network communities</div>';
            } else if (view === 'network') {
                html += '<div class="legend-item"><div class="legend-color" style="background:#3498db"></div>Source</div>';
                html += '<div class="legend-item"><div class="legend-color" style="background:#e74c3c"></div>Target</div>';
                html += '<div class="legend-item"><div class="legend-color" style="background:#9b59b6"></div>Edge</div>';
            } else {
                const scale = colorScales[view] || colorScales.site_scores;
                html += '<div class="legend-gradient" style="background:linear-gradient(to right, ' + scale.join(',') + ')"></div>';
                html += '<div class="legend-labels"><span>Low</span><span>High</span></div>';
            }

            legend.innerHTML = html;
        }

        // Load data based on current view
        function loadData() {
            const category = document.getElementById('filter-category').value;
            const county = document.getElementById('filter-county').value;
            const city = document.getElementById('filter-city').value;

            document.getElementById('loading').style.display = 'block';
            document.getElementById('network-options').style.display = currentView === 'network' ? 'block' : 'none';

            if (currentView === 'network') {
                loadNetwork();
                return;
            }

            let endpoint = '/api/locations';
            let params = `category=${encodeURIComponent(category)}&county=${encodeURIComponent(county)}&city=${encodeURIComponent(city)}`;

            if (['site_scores', 'communities', 'deprivation'].includes(currentView)) {
                endpoint = '/api/site-scores';
                params += `&view=${currentView}`;
            }

            fetch(`${endpoint}?${params}`)
                .then(response => response.json())
                .then(data => {
                    markers.clearLayers();
                    if (heatLayer) {
                        map.removeLayer(heatLayer);
                        heatLayer = null;
                    }
                    edgeLines.clearLayers();

                    const locations = data.locations || [];
                    const minVal = data.min_val || 0;
                    const maxVal = data.max_val || 1;

                    // Use heatmap for score-based views with many points
                    if (['site_scores', 'deprivation'].includes(currentView) && locations.length > 300) {
                        const heatData = locations.map(loc => [
                            loc.lat || loc.LATITUDE,
                            loc.lon || loc.LONGITUDE,
                            (loc.value || loc.site_score || 0.5) * 2
                        ]);
                        heatLayer = L.heatLayer(heatData, {
                            radius: 25,
                            blur: 15,
                            maxZoom: 12,
                            gradient: {
                                0.0: colorScales[currentView][0],
                                0.25: colorScales[currentView][1],
                                0.5: colorScales[currentView][2],
                                0.75: colorScales[currentView][3],
                                1.0: colorScales[currentView][4]
                            }
                        });
                        map.addLayer(heatLayer);
                    }

                    // Add markers
                    locations.forEach(loc => {
                        const lat = loc.lat || loc.LATITUDE;
                        const lon = loc.lon || loc.LONGITUDE;
                        const name = loc.name || loc.LOCATION_NAME || 'Unknown';
                        const brand = loc.brand || loc.BRAND_NAME || 'Unknown';
                        const cat = loc.category || loc.TOP_CATEGORY || 'Unknown';
                        const cityName = loc.city || loc.CITY || 'Unknown';
                        const countyName = loc.county || loc.county_name || 'Unknown';
                        const placekey = loc.placekey || loc.PLACEKEY || '';
                        const address = loc.address || loc.STREET_ADDRESS || '';

                        let color;
                        if (currentView === 'categories' || currentView === 'locations') {
                            color = colorScales.categories[cat] || colorScales.categories['Other'];
                        } else if (currentView === 'communities') {
                            const commIdx = (loc.community || 0) % colorScales.communities.length;
                            color = colorScales.communities[commIdx];
                        } else {
                            const value = loc.value || loc.site_score || 0;
                            color = getColor(value, minVal, maxVal, colorScales[currentView] || colorScales.site_scores);
                        }

                        const marker = L.circleMarker([lat, lon], {
                            radius: 6,
                            fillColor: color,
                            color: '#fff',
                            weight: 1,
                            opacity: 0.9,
                            fillOpacity: 0.8
                        });

                        const scoreInfo = loc.site_score !== undefined ?
                            `<p><b>Site Score:</b> ${(loc.site_score * 100).toFixed(1)}%</p>` : '';
                        const communityInfo = loc.community !== undefined ?
                            `<p><b>Community:</b> ${loc.community}</p>` : '';

                        const addressInfo = address ? `<p><b>Address:</b> ${address}</p>` : '';

                        marker.bindPopup(`
                            <div style="min-width:250px;color:#333;">
                                <h3 style="margin:0 0 8px 0;">${name}</h3>
                                <p><b>Brand:</b> ${brand}</p>
                                <p><b>Category:</b> ${cat}</p>
                                ${addressInfo}
                                <p><b>City:</b> ${cityName}</p>
                                <p><b>County:</b> ${countyName}</p>
                                ${scoreInfo}
                                ${communityInfo}
                                <p style="font-size:11px;color:#666;word-break:break-all;"><b>Placekey:</b> ${placekey}</p>
                                <button onclick="analyzeGaps('${placekey}')"
                                    style="margin-top:8px;padding:5px 12px;background:#e94560;color:white;border:none;border-radius:3px;cursor:pointer;">
                                    Analyze Gaps
                                </button>
                            </div>
                        `);

                        markers.addLayer(marker);
                    });

                    updateLegend(currentView, minVal, maxVal);
                    document.getElementById('loading').style.display = 'none';
                })
                .catch(err => {
                    console.error(err);
                    document.getElementById('loading').style.display = 'none';
                });
        }

        // Load network view
        function loadNetwork() {
            const networkType = document.getElementById('network-type').value;
            const minWeight = document.getElementById('min-weight').value;
            const edgeLimit = document.getElementById('edge-limit').value;
            const county = document.getElementById('filter-county').value;
            const city = document.getElementById('filter-city').value;

            fetch(`/api/network?type=${networkType}&min_weight=${minWeight}&edge_limit=${edgeLimit}&county=${encodeURIComponent(county)}&city=${encodeURIComponent(city)}`)
                .then(response => response.json())
                .then(data => {
                    markers.clearLayers();
                    if (heatLayer) {
                        map.removeLayer(heatLayer);
                        heatLayer = null;
                    }
                    edgeLines.clearLayers();
                    map.addLayer(edgeLines);

                    // Draw edges
                    data.edges.forEach(edge => {
                        const weight = Math.min(edge.weight / 10, 6) + 1;
                        const line = L.polyline(
                            [[edge.source_lat, edge.source_lon], [edge.target_lat, edge.target_lon]],
                            { color: '#9b59b6', weight: weight, opacity: 0.5 }
                        );
                        line.bindPopup(`<b>From:</b> ${edge.source_name}<br><b>To:</b> ${edge.target_name}<br><b>Weight:</b> ${edge.weight}`);
                        edgeLines.addLayer(line);
                    });

                    // Draw nodes
                    data.nodes.forEach(node => {
                        const isSource = data.edges.some(e => e.source_placekey === node.PLACEKEY);
                        const color = isSource ? '#3498db' : '#e74c3c';
                        const marker = L.circleMarker([node.LATITUDE, node.LONGITUDE], {
                            radius: 7,
                            fillColor: color,
                            color: '#fff',
                            weight: 2,
                            fillOpacity: 0.9
                        });
                        marker.bindPopup(`<b>${node.LOCATION_NAME}</b><br>${node.BRAND_NAME}`);
                        markers.addLayer(marker);
                    });

                    updateLegend('network', 0, 1);
                    document.getElementById('loading').style.display = 'none';
                })
                .catch(err => {
                    console.error(err);
                    document.getElementById('loading').style.display = 'none';
                });
        }

        // Load top sites
        function loadTopSites() {
            fetch('/api/top-sites?limit=12')
                .then(response => response.json())
                .then(data => {
                    const container = document.getElementById('top-sites-list');
                    if (!data.sites || data.sites.length === 0) {
                        container.innerHTML = '<div class="info-box">No site scores available. Run phase5_site_selection.py</div>';
                        return;
                    }
                    container.innerHTML = data.sites.map(site => `
                        <div class="list-item" onclick="flyTo(${site.lat}, ${site.lon})">
                            <span class="score">${(site.score * 100).toFixed(0)}%</span>
                            <div class="name">${site.name}</div>
                            <div class="meta">${site.brand} &bull; ${site.city}</div>
                        </div>
                    `).join('');
                });
        }

        // Load statistics
        function loadStats() {
            fetch('/api/stats')
                .then(response => response.json())
                .then(data => {
                    document.getElementById('stat-nodes').textContent = data.nodes || '-';
                    document.getElementById('stat-edges').textContent = data.edges || '-';
                    document.getElementById('stat-modularity').textContent = data.modularity || '-';
                    document.getElementById('stat-clusters').textContent = data.clusters || '-';
                });
        }

        // Load deprived cities
        function loadDeprivedCities() {
            fetch('/api/deprivation?limit=8')
                .then(response => response.json())
                .then(data => {
                    const container = document.getElementById('deprived-cities-list');
                    if (!data.cities || data.cities.length === 0) {
                        container.innerHTML = '<div class="info-box">No deprivation data available</div>';
                        return;
                    }
                    container.innerHTML = data.cities.map(city => `
                        <div class="list-item" onclick="flyTo(${city.lat}, ${city.lon}, 13)">
                            <span class="score" style="background:#d63031">${(city.score * 100).toFixed(0)}%</span>
                            <div class="name">${city.city}</div>
                            <div class="meta">${city.county} &bull; ${city.poi_count} POIs</div>
                        </div>
                    `).join('');
                });
        }

        // Load brand pairs
        function loadBrandPairs() {
            fetch('/api/brand-pairs?limit=8')
                .then(response => response.json())
                .then(data => {
                    const container = document.getElementById('brand-pairs-list');
                    if (!data.pairs || data.pairs.length === 0) {
                        container.innerHTML = '<div class="info-box">No brand pair data available</div>';
                        return;
                    }
                    container.innerHTML = data.pairs.map(pair => `
                        <div class="list-item">
                            <div class="name">${pair.brand1} + ${pair.brand2}</div>
                            <div class="meta">${pair.count} co-occurrences</div>
                        </div>
                    `).join('');
                });
        }

        // Category chart
        function loadCategoryChart() {
            fetch('/api/category-stats')
                .then(response => response.json())
                .then(data => {
                    if (!data.categories || data.categories.length === 0) return;
                    const ctx = document.getElementById('category-chart').getContext('2d');
                    new Chart(ctx, {
                        type: 'doughnut',
                        data: {
                            labels: data.categories.map(c => c.name.substring(0, 15)),
                            datasets: [{
                                data: data.categories.map(c => c.count),
                                backgroundColor: data.categories.map(c => colorScales.categories[c.name] || '#666')
                            }]
                        },
                        options: {
                            responsive: true,
                            maintainAspectRatio: false,
                            plugins: { legend: { display: false } }
                        }
                    });
                });
        }

        // Get recommendations
        function getRecommendations() {
            const brand = document.getElementById('recommend-brand').value;
            if (!brand) return;

            document.getElementById('recommendations').innerHTML = '<div style="color:#888;font-size:11px;">Loading...</div>';

            fetch(`/api/recommend?brand=${encodeURIComponent(brand)}&limit=5`)
                .then(response => response.json())
                .then(data => {
                    const container = document.getElementById('recommendations');
                    if (!data.recommendations || data.recommendations.length === 0) {
                        container.innerHTML = '<div class="info-box">No recommendations found</div>';
                        return;
                    }

                    container.innerHTML = '<h4 style="color:#00d9ff;margin-bottom:8px;font-size:11px;">BEST LOCATIONS</h4>' +
                        data.recommendations.map(rec => `
                            <div class="recommendation-card" onclick="flyTo(${rec.lat}, ${rec.lon}, 14)">
                                <div class="brand">${rec.city}</div>
                                <div class="reason">${rec.name}</div>
                                <div class="metrics">
                                    <span class="metric">Score: ${(rec.score * 100).toFixed(0)}%</span>
                                </div>
                            </div>
                        `).join('');
                });
        }

        // Analyze gaps
        let currentGapPlacekey = null;

        // Make analyzeGaps globally accessible for onclick handlers in popups
        window.analyzeGaps = function(placekey) {
            if (!placekey) {
                console.error('No placekey provided');
                return;
            }
            currentGapPlacekey = placekey;
            console.log('Analyzing gaps for:', placekey);

            const radius = document.getElementById('gap-radius').value;

            // Switch to gaps tab immediately to show loading state
            document.querySelectorAll('.tab').forEach(t => t.classList.remove('active'));
            document.querySelectorAll('.tab-content').forEach(t => t.classList.remove('active'));
            document.querySelector('[data-tab="gaps"]').classList.add('active');
            document.getElementById('tab-gaps').classList.add('active');

            const container = document.getElementById('gap-analysis-results');
            container.innerHTML = '<div class="info-box">Loading gap analysis...</div>';

            fetch(`/api/gaps?placekey=${encodeURIComponent(placekey)}&radius=${radius}`)
                .then(response => {
                    if (!response.ok) {
                        throw new Error('Network response was not ok');
                    }
                    return response.json();
                })
                .then(data => {
                    console.log('Gap analysis data:', data);

                    // Build analysis info
                    const analysis = data.analysis || {};
                    const radiusMiles = (analysis.radius_meters / 1609.34).toFixed(1);
                    const methodLabel = analysis.method === 'road_network' ? 'Road Network' : 'Straight-line';

                    if (!data.gaps || data.gaps.length === 0) {
                        container.innerHTML = `
                            <div class="info-box">
                                <b>Location:</b> ${data.location.name}<br>
                                <b>Brand:</b> ${data.location.brand}<br>
                                <b>Nearby:</b> ${analysis.nearby_locations || 0} locations, ${analysis.nearby_brands || 0} brands<br>
                                <span style="font-size:10px;color:#666;">Method: ${methodLabel} (${radiusMiles} mi radius)</span>
                            </div>
                            <div class="info-box">No gaps identified - all associated brands are present nearby.</div>
                        `;
                        return;
                    }

                    container.innerHTML = `
                        <div class="info-box">
                            <b>Location:</b> ${data.location.name}<br>
                            <b>Brand:</b> ${data.location.brand}<br>
                            <b>Nearby:</b> ${analysis.nearby_locations || 0} locations, ${analysis.nearby_brands || 0} brands<br>
                            <span style="font-size:10px;color:#666;">Method: ${methodLabel} (${radiusMiles} mi radius)</span>
                        </div>
                        <h4 style="color:#00d9ff;margin-bottom:8px;font-size:11px;">MISSING STORES</h4>
                    ` + data.gaps.map(gap => `
                        <div class="recommendation-card">
                            <div class="brand">${gap.missing_brand}</div>
                            <div class="reason">Because of: ${gap.because_of}</div>
                            <div class="metrics">
                                <span class="metric">Conf: ${(gap.confidence * 100).toFixed(0)}%</span>
                                <span>Lift: ${gap.lift.toFixed(1)}</span>
                                <span style="color:#888;">Edges: ${gap.edge_count || 0}</span>
                            </div>
                        </div>
                    `).join('');
                })
                .catch(error => {
                    console.error('Error fetching gap analysis:', error);
                    container.innerHTML = `<div class="info-box" style="color:#e94560;">Error loading gap analysis: ${error.message}</div>`;
                });
        }

        // Re-analyze when radius changes
        document.getElementById('gap-radius').addEventListener('change', () => {
            if (currentGapPlacekey) {
                analyzeGaps(currentGapPlacekey);
            }
        });

        // Search
        function setupSearch() {
            const input = document.getElementById('search-input');
            const results = document.getElementById('search-results');
            let timeout;

            input.addEventListener('input', () => {
                clearTimeout(timeout);
                const query = input.value.trim();
                if (query.length < 2) {
                    results.style.display = 'none';
                    return;
                }

                timeout = setTimeout(() => {
                    fetch(`/api/search?q=${encodeURIComponent(query)}&limit=10`)
                        .then(response => response.json())
                        .then(data => {
                            if (!data.results || data.results.length === 0) {
                                results.style.display = 'none';
                                return;
                            }
                            results.innerHTML = data.results.map(r => `
                                <div class="search-result-item" onclick="flyTo(${r.lat}, ${r.lon}, 15); document.getElementById('search-results').style.display='none';">
                                    <div style="font-weight:bold;">${r.name}</div>
                                    <div style="font-size:10px;color:#888;">${r.brand} &bull; ${r.city}</div>
                                </div>
                            `).join('');
                            results.style.display = 'block';
                        });
                }, 300);
            });

            document.addEventListener('click', (e) => {
                if (!e.target.closest('.search-box')) results.style.display = 'none';
            });
        }

        function flyTo(lat, lon, zoom = 14) {
            map.flyTo([lat, lon], zoom);
        }

        // View tabs
        document.querySelectorAll('.view-tab').forEach(tab => {
            tab.addEventListener('click', () => {
                document.querySelectorAll('.view-tab').forEach(t => t.classList.remove('active'));
                tab.classList.add('active');
                currentView = tab.dataset.view;
                loadData();
            });
        });

        // Panel tabs
        document.querySelectorAll('.tab').forEach(tab => {
            tab.addEventListener('click', () => {
                document.querySelectorAll('.tab').forEach(t => t.classList.remove('active'));
                document.querySelectorAll('.tab-content').forEach(t => t.classList.remove('active'));
                tab.classList.add('active');
                document.getElementById('tab-' + tab.dataset.tab).classList.add('active');
            });
        });

        // Filter listeners
        ['filter-category', 'filter-county', 'filter-city', 'network-type', 'min-weight', 'edge-limit'].forEach(id => {
            const el = document.getElementById(id);
            if (el) el.addEventListener('change', loadData);
        });

        // Initialize
        loadData();
        loadTopSites();
        loadStats();
        loadDeprivedCities();
        loadBrandPairs();
        loadCategoryChart();
        setupSearch();
    </script>
</body>
</html>
"""

# ============================================================
# API ROUTES
# ============================================================

@app.route('/')
def index():
    # Get stats
    total_communities = 0
    if site_scores_df is not None and 'community' in site_scores_df.columns:
        total_communities = site_scores_df['community'].nunique()

    # Top 100 brands by count
    top_brands = df['BRAND_NAME'].value_counts().head(100).index.tolist()

    return render_template_string(
        HTML_TEMPLATE,
        total_pois=f"{len(df):,}",
        total_brands=f"{len(brands):,}",
        total_communities=str(total_communities),
        total_cities=str(len(cities)-1),
        categories=categories,
        counties=counties,
        cities=cities,
        top_brands=top_brands,
        center_lat=center_lat,
        center_lon=center_lon
    )

@app.route('/api/locations')
def get_locations():
    category = request.args.get('category', 'All')
    county = request.args.get('county', 'All')
    city = request.args.get('city', 'All')

    filtered_df = df.copy()

    if category != 'All':
        filtered_df = filtered_df[filtered_df['TOP_CATEGORY'] == category]
    if county != 'All':
        filtered_df = filtered_df[filtered_df['county_name'] == county]
    if city != 'All':
        filtered_df = filtered_df[filtered_df['CITY'] == city]

    # Limit for performance
    sample_df = filtered_df.head(3000)

    locations = sample_df[['PLACEKEY', 'LATITUDE', 'LONGITUDE', 'LOCATION_NAME', 'BRAND_NAME',
                           'TOP_CATEGORY', 'SUB_CATEGORY', 'CITY', 'county_name', 'STREET_ADDRESS']].to_dict('records')

    return jsonify({
        'locations': locations,
        'count': len(filtered_df),
        'brand_count': filtered_df['BRAND_NAME'].nunique(),
        'min_val': 0,
        'max_val': 1
    })

@app.route('/api/site-scores')
def get_site_scores():
    if site_scores_df is None:
        return jsonify({'locations': [], 'error': 'Site scores not available'})

    category = request.args.get('category', 'All')
    county = request.args.get('county', 'All')
    city = request.args.get('city', 'All')
    view = request.args.get('view', 'site_scores')

    filtered_df = site_scores_df.copy()

    if category != 'All':
        filtered_df = filtered_df[filtered_df['TOP_CATEGORY'] == category]
    if county != 'All':
        filtered_df = filtered_df[filtered_df['county_name'] == county]
    if city != 'All':
        filtered_df = filtered_df[filtered_df['CITY'] == city]

    # Determine value column
    value_col = 'site_score_norm'
    if view == 'communities':
        value_col = 'community'

    # Sample if needed
    if len(filtered_df) > 2500:
        filtered_df = filtered_df.sample(n=2500, random_state=42)

    locations = []
    for _, row in filtered_df.iterrows():
        value = row.get(value_col, 0)
        if pd.isna(value):
            value = 0

        locations.append({
            'placekey': row.get('PLACEKEY', ''),
            'lat': row['LATITUDE'],
            'lon': row['LONGITUDE'],
            'name': row.get('LOCATION_NAME', 'Unknown'),
            'brand': row.get('BRAND_NAME', 'Unknown'),
            'category': row.get('TOP_CATEGORY', 'Unknown'),
            'city': row.get('CITY', 'Unknown'),
            'county': row.get('county_name', 'Unknown'),
            'address': row.get('STREET_ADDRESS', ''),
            'site_score': float(row.get('site_score_norm', 0)),
            'community': int(row.get('community', 0)) if pd.notna(row.get('community')) else 0,
            'value': float(value)
        })

    min_val = filtered_df[value_col].min() if len(filtered_df) > 0 else 0
    max_val = filtered_df[value_col].max() if len(filtered_df) > 0 else 1

    return jsonify({
        'locations': locations,
        'count': len(locations),
        'min_val': float(min_val) if pd.notna(min_val) else 0,
        'max_val': float(max_val) if pd.notna(max_val) else 1
    })

@app.route('/api/network')
def get_network():
    if edges_df is None:
        return jsonify({'nodes': [], 'edges': [], 'error': 'Network data not available'})

    network_type = request.args.get('type', 'all')
    min_weight = int(request.args.get('min_weight', 10))
    edge_limit = int(request.args.get('edge_limit', 2000))
    county = request.args.get('county', 'All')
    city = request.args.get('city', 'All')

    filtered_edges = edges_df[
        (edges_df['network_type'] == network_type) &
        (edges_df['weight'] >= min_weight)
    ].copy()

    # Filter by geography
    if county != 'All' or city != 'All':
        geo_placekeys = set()
        for pk, geo_info in placekey_geo.items():
            if county != 'All' and geo_info.get('county_name', '') != county:
                continue
            if city != 'All' and geo_info.get('CITY', '') != city:
                continue
            geo_placekeys.add(pk)
        filtered_edges = filtered_edges[filtered_edges['source_placekey'].isin(geo_placekeys)]

    # Sort and limit
    filtered_edges = filtered_edges.sort_values('weight', ascending=False).head(edge_limit)

    edges = filtered_edges.to_dict('records')

    # Get nodes
    node_placekeys = set(filtered_edges['source_placekey'].tolist() + filtered_edges['target_placekey'].tolist())
    nodes = []
    for pk in node_placekeys:
        if pk in placekey_coords:
            info = placekey_coords[pk]
            nodes.append({
                'PLACEKEY': pk,
                'LATITUDE': info['LATITUDE'],
                'LONGITUDE': info['LONGITUDE'],
                'LOCATION_NAME': info.get('LOCATION_NAME', 'Unknown'),
                'BRAND_NAME': info.get('BRAND_NAME', 'Unknown')
            })

    return jsonify({'nodes': nodes, 'edges': edges})

@app.route('/api/top-sites')
def get_top_sites():
    if site_scores_df is None:
        return jsonify({'sites': []})

    limit = int(request.args.get('limit', 15))
    top_df = site_scores_df.nlargest(limit, 'site_score_norm')

    sites = []
    for _, row in top_df.iterrows():
        sites.append({
            'placekey': row.get('PLACEKEY', ''),
            'name': row.get('LOCATION_NAME', 'Unknown'),
            'brand': row.get('BRAND_NAME', 'Unknown'),
            'city': row.get('CITY', 'Unknown'),
            'county': row.get('county_name', 'Unknown'),
            'score': float(row.get('site_score_norm', 0)),
            'lat': row['LATITUDE'],
            'lon': row['LONGITUDE']
        })

    return jsonify({'sites': sites})

@app.route('/api/deprivation')
def get_deprivation():
    if deprivation_df is None:
        return jsonify({'cities': []})

    limit = int(request.args.get('limit', 10))
    top_df = deprivation_df.nlargest(limit, 'deprivation_score')

    cities_list = []
    for _, row in top_df.iterrows():
        cities_list.append({
            'city': row['city'],
            'county': row['county'],
            'poi_count': int(row['poi_count']),
            'score': float(row['deprivation_score']),
            'lat': row['lat'],
            'lon': row['lon']
        })

    return jsonify({'cities': cities_list})

@app.route('/api/category-stats')
def get_category_stats():
    cat_counts = df['TOP_CATEGORY'].value_counts().head(8)
    categories_list = [{'name': name, 'count': int(count)} for name, count in cat_counts.items()]
    return jsonify({'categories': categories_list})

@app.route('/api/brand-pairs')
def get_brand_pairs():
    if cooccur_df is None:
        return jsonify({'pairs': []})

    limit = int(request.args.get('limit', 10))
    top_df = cooccur_df.head(limit)

    pairs = []
    for _, row in top_df.iterrows():
        # Handle both old format (cooccurrence_count) and new format (avg_crossshop_pct, edge_count)
        if 'cooccurrence_count' in row:
            count = int(row['cooccurrence_count'])
            avg_pct = None
        else:
            count = int(row.get('edge_count', 0))
            avg_pct = float(row.get('avg_crossshop_pct', 0))

        pair_data = {
            'brand1': row['brand1'],
            'brand2': row['brand2'],
            'count': count
        }
        if avg_pct is not None:
            pair_data['avg_crossshop_pct'] = avg_pct
        pairs.append(pair_data)

    return jsonify({'pairs': pairs})

@app.route('/api/recommend')
def get_recommendations():
    brand = request.args.get('brand', '')
    limit = int(request.args.get('limit', 5))

    if not brand or site_scores_df is None:
        return jsonify({'recommendations': []})

    # Find cities where brand doesn't exist
    existing_cities = set(site_scores_df[site_scores_df['BRAND_NAME'] == brand]['CITY'].unique())
    potential_df = site_scores_df[~site_scores_df['CITY'].isin(existing_cities)].copy()

    if len(potential_df) == 0:
        return jsonify({'recommendations': []})

    # Exclude unsuitable categories
    exclude_categories = ['Gasoline Stations', 'Automotive Parts, Accessories, and Tire Stores']
    potential_df = potential_df[~potential_df['TOP_CATEGORY'].isin(exclude_categories)]

    # Exclude competitors for coffee brands
    coffee_brands = ['Starbucks', 'Dutch Bros Coffee', 'Dunkin', "Peet's Coffee", 'The Human Bean']
    coffee_competitors = ['Starbucks', 'Dutch Bros Coffee', 'Dunkin', "Peet's Coffee", 'The Human Bean']
    if brand in coffee_brands:
        potential_df = potential_df[~potential_df['BRAND_NAME'].isin(coffee_competitors)]

    if len(potential_df) == 0:
        return jsonify({'recommendations': []})

    # Prioritize locations near complementary brands (retail anchors)
    complementary_brands = ['Target', 'Kroger', 'Walmart', 'H-E-B', 'Tom Thumb', 'Albertsons', 'Costco']
    potential_df['is_complementary'] = potential_df['BRAND_NAME'].isin(complementary_brands).astype(int)

    # Sort by complementary first, then by site_score_norm
    potential_df = potential_df.sort_values(
        by=['is_complementary', 'site_score_norm'],
        ascending=[False, False]
    )

    # Get top recommendations
    top_df = potential_df.head(limit)

    recommendations = []
    for _, row in top_df.iterrows():
        recommendations.append({
            'placekey': row.get('PLACEKEY', ''),
            'name': row.get('LOCATION_NAME', 'Unknown'),
            'brand': row.get('BRAND_NAME', 'Unknown'),
            'city': row.get('CITY', 'Unknown'),
            'county': row.get('county_name', 'Unknown'),
            'score': float(row.get('site_score_norm', 0)),
            'lat': row['LATITUDE'],
            'lon': row['LONGITUDE'],
            'is_complementary': bool(row.get('is_complementary', 0))
        })

    return jsonify({'recommendations': recommendations, 'brand': brand})

@app.route('/api/gaps')
def get_gaps():
    placekey = request.args.get('placekey', '')
    radius = float(request.args.get('radius', 8047))  # Default 5 miles radius (in meters, 1 mile = 1609.34m)

    if not placekey or placekey not in placekey_to_scores:
        return jsonify({'gaps': [], 'error': 'Invalid placekey'})

    location_data = placekey_to_scores[placekey]
    location_city = location_data.get('CITY', '')
    location_brand = location_data.get('BRAND_NAME', '')
    location_lat = location_data.get('LATITUDE', 0)
    location_lon = location_data.get('LONGITUDE', 0)

    if site_scores_df is None:
        return jsonify({'gaps': [], 'location': {'name': '', 'brand': '', 'city': ''}})

    # Find nearby brands using road network distance (or haversine fallback)
    nearby_brands = set()
    nearby_count = 0
    method_used = 'road_network' if road_network is not None else 'haversine'

    # First filter by bounding box to reduce candidates (roughly 2x radius)
    lat_delta = (radius * 2) / 111000  # Approximate degrees latitude
    lon_delta = (radius * 2) / (111000 * cos(radians(location_lat)))

    candidate_df = site_scores_df[
        (site_scores_df['LATITUDE'] >= location_lat - lat_delta) &
        (site_scores_df['LATITUDE'] <= location_lat + lat_delta) &
        (site_scores_df['LONGITUDE'] >= location_lon - lon_delta) &
        (site_scores_df['LONGITUDE'] <= location_lon + lon_delta)
    ]

    for _, row in candidate_df.iterrows():
        other_lat = row['LATITUDE']
        other_lon = row['LONGITUDE']

        # Calculate distance
        if road_network is not None:
            # Use road network distance
            dist = get_road_distance_fast(location_lat, location_lon, other_lat, other_lon)
            if dist is None:
                # Fallback to haversine if no road path exists
                dist = haversine_distance(location_lat, location_lon, other_lat, other_lon)
        else:
            # Fallback to haversine distance
            dist = haversine_distance(location_lat, location_lon, other_lat, other_lon)

        if dist is not None and dist <= radius:
            nearby_brands.add(row['BRAND_NAME'])
            nearby_count += 1

    # Find missing brands based on association rules
    # Collect all antecedents (triggers) for each missing brand
    missing_brand_data = defaultdict(list)
    for antecedent, rules in brand_rules.items():
        if antecedent in nearby_brands:
            for rule in rules:
                if rule['consequent'] not in nearby_brands:
                    missing_brand_data[rule['consequent']].append({
                        'antecedent': antecedent,
                        'confidence': rule['confidence'],
                        'lift': rule['lift'],
                        'edge_count': rule.get('edge_count', 0)
                    })

    # For each missing brand, aggregate data prioritizing by edge_count
    unique_gaps = []
    for missing_brand, triggers in missing_brand_data.items():
        # Sort triggers by edge_count (descending) - more edges = more reliable
        triggers_sorted = sorted(triggers, key=lambda x: x['edge_count'], reverse=True)

        # Get top trigger (highest edge count) for primary stats
        top_trigger = triggers_sorted[0]

        # Collect top 3 "because of" reasons by edge count
        top_antecedents = [t['antecedent'] for t in triggers_sorted[:3]]
        because_of_str = ', '.join(top_antecedents)

        # Use weighted average confidence based on edge counts
        total_edges = sum(t['edge_count'] for t in triggers)
        if total_edges > 0:
            weighted_conf = sum(t['confidence'] * t['edge_count'] for t in triggers) / total_edges
        else:
            weighted_conf = top_trigger['confidence']

        unique_gaps.append({
            'missing_brand': missing_brand,
            'because_of': because_of_str,
            'confidence': weighted_conf,
            'lift': top_trigger['lift'],
            'edge_count': total_edges,
            'trigger_count': len(triggers)
        })

    # Sort by total edge count (most reliable recommendations first)
    unique_gaps = sorted(unique_gaps, key=lambda x: x['edge_count'], reverse=True)

    return jsonify({
        'gaps': unique_gaps[:10],
        'location': {
            'placekey': placekey,
            'name': location_data.get('LOCATION_NAME', ''),
            'brand': location_brand,
            'city': location_city
        },
        'analysis': {
            'radius_meters': radius,
            'nearby_locations': nearby_count,
            'nearby_brands': len(nearby_brands),
            'method': method_used
        }
    })

@app.route('/api/search')
def search_locations():
    query = request.args.get('q', '').lower()
    limit = int(request.args.get('limit', 10))

    if len(query) < 2:
        return jsonify({'results': []})

    mask = (
        df['LOCATION_NAME'].str.lower().str.contains(query, na=False) |
        df['BRAND_NAME'].str.lower().str.contains(query, na=False)
    )

    results_df = df[mask].head(limit)

    results = []
    for _, row in results_df.iterrows():
        results.append({
            'placekey': row['PLACEKEY'],
            'name': row['LOCATION_NAME'],
            'brand': row['BRAND_NAME'],
            'city': row['CITY'],
            'lat': row['LATITUDE'],
            'lon': row['LONGITUDE']
        })

    return jsonify({'results': results})

@app.route('/api/stats')
def get_stats():
    stats = {
        'nodes': f"{len(df):,}",
        'edges': '-',
        'modularity': '-',
        'clusters': '-'
    }

    if edges_df is not None:
        all_edges = edges_df[edges_df['network_type'] == 'all']
        stats['edges'] = f"{len(all_edges):,}"

    if 'phase3_node_importance' in phase_data:
        comm = phase_data['phase3_node_importance'].get('communities', {})
        stats['modularity'] = f"{comm.get('modularity', 0):.2f}"

    if 'phase4_spatial_analysis' in phase_data:
        db = phase_data['phase4_spatial_analysis'].get('dbscan', {})
        stats['clusters'] = str(db.get('num_clusters', '-'))

    return jsonify(stats)

# ============================================================
# RUN APP
# ============================================================
if __name__ == '__main__':
    print("\n" + "=" * 60)
    print("Starting DFW Site Selection Dashboard...")
    print("Open http://localhost:8053 in your browser")
    print("=" * 60)
    print("\nAPI Endpoints:")
    print("  /api/locations     - Filtered locations")
    print("  /api/site-scores   - Site score data")
    print("  /api/network       - Network edges")
    print("  /api/top-sites     - Top locations by score")
    print("  /api/deprivation   - City deprivation scores")
    print("  /api/recommend     - Site recommendations")
    print("  /api/gaps          - Gap analysis")
    print("  /api/search        - Search locations")
    print("  /api/stats         - Statistics")
    print()
    app.run(debug=False, port=8053, use_reloader=False)
