"""
Phase 4: Spatial Analysis
- Spatial Autocorrelation - Moran's I (#16)
- DBSCAN Clustering (#19)
- Spatial Outlier Detection (#20)

Analyzes geographic patterns in POI distribution and identifies
underserved areas and commercial clusters.

Usage: python phase4_spatial_analysis.py
"""

import pandas as pd
import numpy as np
from collections import Counter, defaultdict
import os
import json
import warnings
warnings.filterwarnings('ignore')

# ============================================================
# CONFIGURATION
# ============================================================
DATA_DIR = 'data'
OUTPUT_DIR = 'data/analysis'
os.makedirs(OUTPUT_DIR, exist_ok=True)

# ============================================================
# LOAD DATA
# ============================================================
print("=" * 70)
print("PHASE 4: SPATIAL ANALYSIS")
print("=" * 70)

# Load location data with importance scores
print("\nLoading data...")
locations_df = pd.read_csv(os.path.join(DATA_DIR, 'final_location_data.csv'))
importance_df = pd.read_csv(os.path.join(OUTPUT_DIR, 'node_importance_scores.csv'))

# Merge importance scores with location data
df = locations_df.merge(importance_df[['placekey', 'pagerank', 'hub_score', 'authority_score', 'community']],
                        left_on='PLACEKEY', right_on='placekey', how='left')

print(f"Loaded {len(df):,} locations with importance scores")

# ============================================================
# CONCEPT 19: DBSCAN CLUSTERING
# ============================================================
print("\n" + "=" * 70)
print("CONCEPT 19: DBSCAN SPATIAL CLUSTERING")
print("=" * 70)

from sklearn.cluster import DBSCAN
from sklearn.preprocessing import StandardScaler

print("\nClustering POIs using DBSCAN...")

# Prepare coordinates (convert to radians for haversine)
coords = df[['LATITUDE', 'LONGITUDE']].values
coords_rad = np.radians(coords)

# DBSCAN parameters
# eps in radians: 0.31 miles (~500 meters) / 3959 miles (Earth radius) ≈ 0.0000785
EPS_MILES = 0.31  # ~500 meters / 0.31 miles
eps_rad = EPS_MILES / 3959.0  # Earth radius in miles
MIN_SAMPLES = 5

print(f"Parameters: eps={EPS_MILES} miles (~500m), min_samples={MIN_SAMPLES}")

db = DBSCAN(eps=eps_rad, min_samples=MIN_SAMPLES, metric='haversine')
df['spatial_cluster'] = db.fit_predict(coords_rad)

# Analyze clusters
n_clusters = len(set(df['spatial_cluster'])) - (1 if -1 in df['spatial_cluster'].values else 0)
n_noise = (df['spatial_cluster'] == -1).sum()

print(f"\nResults:")
print(f"  Clusters found: {n_clusters}")
print(f"  Noise points (isolated POIs): {n_noise} ({n_noise/len(df)*100:.1f}%)")
print(f"  Clustered POIs: {len(df) - n_noise} ({(len(df)-n_noise)/len(df)*100:.1f}%)")

# Cluster size distribution
cluster_sizes = df[df['spatial_cluster'] != -1]['spatial_cluster'].value_counts()
print(f"\n--- Cluster Size Distribution ---")
print(f"  Largest cluster: {cluster_sizes.max()} POIs")
print(f"  Smallest cluster: {cluster_sizes.min()} POIs")
print(f"  Mean cluster size: {cluster_sizes.mean():.1f} POIs")
print(f"  Median cluster size: {cluster_sizes.median():.1f} POIs")

# Top 10 clusters
print(f"\n--- Top 10 Clusters by Size ---")
for cluster_id, size in cluster_sizes.head(10).items():
    cluster_pois = df[df['spatial_cluster'] == cluster_id]
    top_brands = cluster_pois['BRAND_NAME'].value_counts().head(3)
    brands_str = ', '.join([f"{b}" for b in top_brands.index[:3]])

    # Get cluster center
    center_lat = cluster_pois['LATITUDE'].mean()
    center_lon = cluster_pois['LONGITUDE'].mean()
    city = cluster_pois['CITY'].mode().iloc[0] if len(cluster_pois['CITY'].mode()) > 0 else 'Unknown'

    print(f"  Cluster {cluster_id}: {size} POIs in {city} - {brands_str}")

# Identify isolated POIs (noise) - potential underserved indicators
noise_pois = df[df['spatial_cluster'] == -1]
print(f"\n--- Isolated POIs (Noise) Analysis ---")
print(f"Total isolated: {len(noise_pois)}")
print(f"\nTop categories of isolated POIs:")
print(noise_pois['TOP_CATEGORY'].value_counts().head(10).to_string())

print(f"\nTop brands of isolated POIs:")
print(noise_pois['BRAND_NAME'].value_counts().head(10).to_string())

dbscan_results = {
    'n_clusters': n_clusters,
    'n_noise': int(n_noise),
    'noise_pct': float(n_noise/len(df)*100),
    'cluster_sizes': cluster_sizes.to_dict(),
    'largest_cluster': int(cluster_sizes.max()),
    'mean_cluster_size': float(cluster_sizes.mean())
}

# ============================================================
# CONCEPT 16: SPATIAL AUTOCORRELATION (Moran's I)
# ============================================================
print("\n" + "=" * 70)
print("CONCEPT 16: SPATIAL AUTOCORRELATION (Moran's I)")
print("=" * 70)

try:
    from libpysal.weights import KNN, DistanceBand
    from esda.moran import Moran, Moran_Local

    print("\nCalculating Moran's I for POI density and importance...")

    # Aggregate data to grid cells for spatial analysis
    # Create a grid-based aggregation
    GRID_SIZE = 0.01  # ~0.7 mile grid cells (0.01 degrees latitude ≈ 0.69 miles)

    df['grid_lat'] = (df['LATITUDE'] / GRID_SIZE).round() * GRID_SIZE
    df['grid_lon'] = (df['LONGITUDE'] / GRID_SIZE).round() * GRID_SIZE
    df['grid_id'] = df['grid_lat'].astype(str) + '_' + df['grid_lon'].astype(str)

    # Aggregate by grid cell
    grid_agg = df.groupby('grid_id').agg({
        'PLACEKEY': 'count',
        'pagerank': 'sum',
        'authority_score': 'sum',
        'grid_lat': 'first',
        'grid_lon': 'first'
    }).reset_index()

    grid_agg.columns = ['grid_id', 'poi_count', 'pagerank_sum', 'authority_sum', 'lat', 'lon']

    print(f"Aggregated to {len(grid_agg)} grid cells")

    # Create spatial weights using KNN
    coords_grid = grid_agg[['lat', 'lon']].values

    # KNN weights (k=8 neighbors)
    w = KNN.from_array(coords_grid, k=8)
    w.transform = 'r'  # Row-standardize

    # Calculate Moran's I for POI count
    print("\n--- Moran's I for POI Density ---")
    moran_count = Moran(grid_agg['poi_count'].values, w)

    print(f"  Moran's I: {moran_count.I:.4f}")
    print(f"  Expected I: {moran_count.EI:.4f}")
    print(f"  p-value: {moran_count.p_sim:.4f}")
    print(f"  z-score: {moran_count.z_sim:.4f}")

    if moran_count.p_sim < 0.05:
        if moran_count.I > 0:
            print(f"  Interpretation: SIGNIFICANT POSITIVE autocorrelation")
            print(f"                  POI-dense areas cluster together")
        else:
            print(f"  Interpretation: SIGNIFICANT NEGATIVE autocorrelation")
            print(f"                  POI-dense and sparse areas alternate")
    else:
        print(f"  Interpretation: No significant spatial pattern (random)")

    # Calculate Moran's I for PageRank
    print("\n--- Moran's I for PageRank (Network Importance) ---")
    moran_pagerank = Moran(grid_agg['pagerank_sum'].values, w)

    print(f"  Moran's I: {moran_pagerank.I:.4f}")
    print(f"  p-value: {moran_pagerank.p_sim:.4f}")

    if moran_pagerank.p_sim < 0.05:
        if moran_pagerank.I > 0:
            print(f"  Interpretation: Important POIs cluster spatially")
        else:
            print(f"  Interpretation: Important POIs are dispersed")

    # Local Moran's I (LISA) for hotspot detection
    print("\n--- Local Moran's I (LISA) - Hotspot Detection ---")
    lisa = Moran_Local(grid_agg['poi_count'].values, w)

    grid_agg['lisa_I'] = lisa.Is
    grid_agg['lisa_q'] = lisa.q  # Quadrant: 1=HH, 2=LH, 3=LL, 4=HL
    grid_agg['lisa_p'] = lisa.p_sim
    grid_agg['lisa_sig'] = lisa.p_sim < 0.05

    # Classify significant clusters
    def classify_lisa(row):
        if not row['lisa_sig']:
            return 'Not Significant'
        q = row['lisa_q']
        if q == 1:
            return 'High-High (Hotspot)'
        elif q == 2:
            return 'Low-High (Spatial Outlier)'
        elif q == 3:
            return 'Low-Low (Coldspot)'
        elif q == 4:
            return 'High-Low (Spatial Outlier)'
        return 'Not Significant'

    grid_agg['lisa_cluster'] = grid_agg.apply(classify_lisa, axis=1)

    lisa_summary = grid_agg['lisa_cluster'].value_counts()
    print(f"\nLISA Cluster Summary:")
    for cluster_type, count in lisa_summary.items():
        print(f"  {cluster_type}: {count}")

    moran_results = {
        'poi_density': {
            'morans_i': float(moran_count.I),
            'expected_i': float(moran_count.EI),
            'p_value': float(moran_count.p_sim),
            'z_score': float(moran_count.z_sim),
            'significant': bool(moran_count.p_sim < 0.05)
        },
        'pagerank': {
            'morans_i': float(moran_pagerank.I),
            'p_value': float(moran_pagerank.p_sim),
            'significant': bool(moran_pagerank.p_sim < 0.05)
        },
        'lisa_summary': lisa_summary.to_dict()
    }

    MORAN_AVAILABLE = True

except ImportError as e:
    print(f"\nWARNING: Spatial analysis libraries not available: {e}")
    print("Install with: pip install libpysal esda")
    print("Skipping Moran's I analysis...")
    moran_results = {'error': str(e)}
    grid_agg = None
    MORAN_AVAILABLE = False

# ============================================================
# CONCEPT 20: SPATIAL OUTLIER DETECTION
# ============================================================
print("\n" + "=" * 70)
print("CONCEPT 20: SPATIAL OUTLIER DETECTION")
print("=" * 70)

print("\nIdentifying spatial outliers and opportunity zones...")

# Method 1: From LISA (if available)
if MORAN_AVAILABLE and grid_agg is not None:
    print("\n--- LISA-based Spatial Outliers ---")

    # Low-High: Low POI density surrounded by high density = UNDERSERVED
    low_high = grid_agg[grid_agg['lisa_cluster'] == 'Low-High (Spatial Outlier)']
    print(f"Low-High outliers (underserved areas): {len(low_high)}")

    # High-Low: High POI density surrounded by low density = ISOLATED SUCCESS
    high_low = grid_agg[grid_agg['lisa_cluster'] == 'High-Low (Spatial Outlier)']
    print(f"High-Low outliers (isolated commercial areas): {len(high_low)}")

    if len(low_high) > 0:
        print(f"\n--- Top Underserved Areas (Low-High) ---")
        print("These are areas with few POIs surrounded by well-served areas:")
        for _, row in low_high.head(10).iterrows():
            # Find nearest city
            nearby = df[(abs(df['LATITUDE'] - row['lat']) < 0.02) &
                       (abs(df['LONGITUDE'] - row['lon']) < 0.02)]
            city = nearby['CITY'].mode().iloc[0] if len(nearby) > 0 and len(nearby['CITY'].mode()) > 0 else 'Unknown'
            county = nearby['county_name'].mode().iloc[0] if len(nearby) > 0 and len(nearby['county_name'].mode()) > 0 else 'Unknown'

            print(f"  Grid ({row['lat']:.3f}, {row['lon']:.3f}): {int(row['poi_count'])} POIs - near {city}, {county}")

# Method 2: POI Density-based outliers
print("\n--- POI Density Analysis by Area ---")

# Calculate POI density by city
city_density = df.groupby('CITY').agg({
    'PLACEKEY': 'count',
    'pagerank': 'mean',
    'LATITUDE': 'mean',
    'LONGITUDE': 'mean'
}).reset_index()
city_density.columns = ['city', 'poi_count', 'avg_pagerank', 'lat', 'lon']

# Merge with county
city_county = df.groupby('CITY')['county_name'].first().reset_index()
city_density = city_density.merge(city_county, left_on='city', right_on='CITY', how='left')

# Calculate z-scores for POI count
city_density['poi_zscore'] = (city_density['poi_count'] - city_density['poi_count'].mean()) / city_density['poi_count'].std()

# Find underserved cities (low POI count relative to others)
underserved_cities = city_density[city_density['poi_zscore'] < -0.5].sort_values('poi_zscore')
overserved_cities = city_density[city_density['poi_zscore'] > 1.5].sort_values('poi_zscore', ascending=False)

print(f"\n--- Potentially Underserved Cities (z-score < -0.5) ---")
for _, row in underserved_cities.head(15).iterrows():
    print(f"  {row['city']}, {row['county_name']}: {int(row['poi_count'])} POIs (z={row['poi_zscore']:.2f})")

print(f"\n--- Well-Served Cities (z-score > 1.5) ---")
for _, row in overserved_cities.head(10).iterrows():
    print(f"  {row['city']}, {row['county_name']}: {int(row['poi_count'])} POIs (z={row['poi_zscore']:.2f})")

# Method 3: Category-specific gaps
print("\n--- Category-Specific Gap Analysis ---")

# Define essential categories
essential_categories = [
    'Grocery Stores',
    'Health and Personal Care Stores',
    'Gasoline Stations',
    'Restaurants and Other Eating Places'
]

# Count by city and category
city_category = df.groupby(['CITY', 'TOP_CATEGORY']).size().unstack(fill_value=0)

# Find cities missing essential categories
print("\nCities with potential category gaps:")
for category in essential_categories:
    if category in city_category.columns:
        cities_missing = city_category[city_category[category] == 0].index.tolist()
        cities_low = city_category[(city_category[category] > 0) & (city_category[category] < 3)].index.tolist()

        if cities_missing or cities_low:
            print(f"\n  {category}:")
            if cities_missing:
                print(f"    Missing: {', '.join(cities_missing[:5])}" + (f" (+{len(cities_missing)-5} more)" if len(cities_missing) > 5 else ""))
            if cities_low:
                print(f"    Low count (1-2): {', '.join(cities_low[:5])}" + (f" (+{len(cities_low)-5} more)" if len(cities_low) > 5 else ""))

spatial_outlier_results = {
    'underserved_cities': underserved_cities[['city', 'county_name', 'poi_count', 'poi_zscore']].head(20).to_dict('records'),
    'overserved_cities': overserved_cities[['city', 'county_name', 'poi_count', 'poi_zscore']].head(10).to_dict('records')
}

# ============================================================
# SAVE RESULTS
# ============================================================
print("\n" + "=" * 70)
print("SAVING RESULTS")
print("=" * 70)

# Save all results
all_results = {
    'dbscan': dbscan_results,
    'moran': moran_results,
    'spatial_outliers': spatial_outlier_results
}

output_path = os.path.join(OUTPUT_DIR, 'phase4_spatial_analysis.json')
with open(output_path, 'w') as f:
    json.dump(all_results, f, indent=2, default=str)
print(f"Saved: {output_path}")

# Save POI data with spatial clusters
poi_spatial = df[['PLACEKEY', 'LOCATION_NAME', 'BRAND_NAME', 'TOP_CATEGORY',
                  'LATITUDE', 'LONGITUDE', 'CITY', 'county_name',
                  'spatial_cluster', 'pagerank', 'community']].copy()
poi_spatial_path = os.path.join(OUTPUT_DIR, 'poi_spatial_clusters.csv')
poi_spatial.to_csv(poi_spatial_path, index=False)
print(f"Saved: {poi_spatial_path}")

# Save grid-level analysis (if available)
if MORAN_AVAILABLE and grid_agg is not None:
    grid_path = os.path.join(OUTPUT_DIR, 'spatial_grid_analysis.csv')
    grid_agg.to_csv(grid_path, index=False)
    print(f"Saved: {grid_path}")

# Save underserved areas
underserved_path = os.path.join(OUTPUT_DIR, 'underserved_areas.csv')
underserved_cities.to_csv(underserved_path, index=False)
print(f"Saved: {underserved_path}")

# ============================================================
# SUMMARY
# ============================================================
print("\n" + "=" * 70)
print("PHASE 4 SUMMARY")
print("=" * 70)

print(f"""
DBSCAN CLUSTERING:
  Clusters found: {dbscan_results['n_clusters']}
  Isolated POIs: {dbscan_results['n_noise']} ({dbscan_results['noise_pct']:.1f}%)
  Largest cluster: {dbscan_results['largest_cluster']} POIs

SPATIAL AUTOCORRELATION (Moran's I):
  POI Density I: {moran_results.get('poi_density', {}).get('morans_i', 'N/A')}
  Significant: {moran_results.get('poi_density', {}).get('significant', 'N/A')}

SPATIAL OUTLIERS:
  Underserved cities identified: {len(underserved_cities)}
  Well-served cities: {len(overserved_cities)}
""")

print("=" * 70)
print("PHASE 4 COMPLETE")
print("=" * 70)
