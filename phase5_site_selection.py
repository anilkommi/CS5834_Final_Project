"""
Phase 5: Site Selection Model & Recommendation Engine

Combines all network and spatial metrics into a composite site score
and provides recommendations for:
1. Best locations for new businesses (by category)
2. Underserved areas with highest potential
3. Gap analysis - what's missing where

Usage: python phase5_site_selection.py
"""

import pandas as pd
import numpy as np
from collections import defaultdict
import os
import json
from math import radians, sin, cos, sqrt, atan2

# ============================================================
# CONFIGURATION
# ============================================================
DATA_DIR = 'data'
OUTPUT_DIR = 'data/analysis'
os.makedirs(OUTPUT_DIR, exist_ok=True)

# Site scoring weights
WEIGHTS = {
    'pagerank': 0.20,           # Network importance
    'authority': 0.20,          # Destination attractiveness
    'closeness': 0.15,          # Network accessibility
    'betweenness': 0.15,        # Bridge position value
    'spending_potential': 0.15, # Spending potential (eigenvector centrality)
    'traffic_potential': 0.15   # Customer flow (hub score)
}

# ============================================================
# LOAD ALL DATA
# ============================================================
print("=" * 70)
print("PHASE 5: SITE SELECTION MODEL")
print("=" * 70)

print("\nLoading all analysis data...")

# Load POI data with all scores
poi_df = pd.read_csv(os.path.join(OUTPUT_DIR, 'poi_spatial_clusters.csv'))
importance_df = pd.read_csv(os.path.join(OUTPUT_DIR, 'node_importance_scores.csv'))
centrality_df = pd.read_csv(os.path.join(OUTPUT_DIR, 'node_centrality_scores.csv'))

# Merge all POI data
df = poi_df.merge(
    importance_df[['placekey', 'hub_score', 'authority_score']],
    left_on='PLACEKEY', right_on='placekey', how='left'
)
df = df.merge(
    centrality_df[['placekey', 'betweenness_centrality', 'closeness_centrality', 'eigenvector_centrality']],
    left_on='PLACEKEY', right_on='placekey', how='left'
)

print(f"Loaded {len(df):,} POIs with all metrics")

# Load association rules
rules_df = pd.read_csv(os.path.join(OUTPUT_DIR, 'association_rules.csv'))
print(f"Loaded {len(rules_df):,} association rules")

# Load brand co-occurrence
cooccur_df = pd.read_csv(os.path.join(OUTPUT_DIR, 'brand_cooccurrence.csv'))
print(f"Loaded {len(cooccur_df):,} brand pairs")

# ============================================================
# HELPER FUNCTIONS
# ============================================================

def haversine_distance(lat1, lon1, lat2, lon2):
    """Calculate distance in miles between two coordinates"""
    R = 3959  # Earth's radius in miles
    lat1, lon1, lat2, lon2 = map(radians, [lat1, lon1, lat2, lon2])
    dlat = lat2 - lat1
    dlon = lon2 - lon1
    a = sin(dlat/2)**2 + cos(lat1) * cos(lat2) * sin(dlon/2)**2
    c = 2 * atan2(sqrt(a), sqrt(1-a))
    return R * c

def normalize_series(series):
    """Normalize a series to 0-1 range"""
    min_val = series.min()
    max_val = series.max()
    if max_val - min_val == 0:
        return series * 0
    return (series - min_val) / (max_val - min_val)

def get_nearby_pois(lat, lon, radius_miles=1.0):
    """Get POIs within radius (in miles) of a point"""
    distances = df.apply(
        lambda row: haversine_distance(lat, lon, row['LATITUDE'], row['LONGITUDE']),
        axis=1
    )
    return df[distances <= radius_miles].copy()

def get_nearby_brands(lat, lon, radius_miles=1.0):
    """Get unique brands within radius (in miles)"""
    nearby = get_nearby_pois(lat, lon, radius_miles)
    return set(nearby['BRAND_NAME'].dropna().unique())

# ============================================================
# COMPUTE COMPOSITE SITE SCORES
# ============================================================
print("\n" + "=" * 70)
print("COMPUTING COMPOSITE SITE SCORES")
print("=" * 70)

print("\nNormalizing metrics...")

# Normalize all metrics to 0-1
df['pagerank_norm'] = normalize_series(df['pagerank'].fillna(0))
df['authority_norm'] = normalize_series(df['authority_score'].fillna(0))
df['hub_norm'] = normalize_series(df['hub_score'].fillna(0))
df['closeness_norm'] = normalize_series(df['closeness_centrality'].fillna(0))
df['betweenness_norm'] = normalize_series(df['betweenness_centrality'].fillna(0))
df['eigenvector_norm'] = normalize_series(df['eigenvector_centrality'].fillna(0))

# Compute POI density score (inverse - less dense = higher opportunity)
# Count POIs in each spatial cluster
cluster_sizes = df['spatial_cluster'].value_counts()
df['cluster_size'] = df['spatial_cluster'].map(cluster_sizes).fillna(1)
df['density_score'] = 1 - normalize_series(df['cluster_size'])

# Competition score (fewer same-category nearby = higher score)
print("Computing competition scores...")
category_counts = df.groupby(['spatial_cluster', 'TOP_CATEGORY']).size().reset_index(name='category_count')
df = df.merge(category_counts, on=['spatial_cluster', 'TOP_CATEGORY'], how='left')
df['category_count'] = df['category_count'].fillna(1)
df['competition_score'] = 1 - normalize_series(df['category_count'])

# Composite site score
print("Computing composite scores...")
df['site_score'] = (
    WEIGHTS['pagerank'] * df['pagerank_norm'] +
    WEIGHTS['authority'] * df['authority_norm'] +
    WEIGHTS['closeness'] * df['closeness_norm'] +
    WEIGHTS['betweenness'] * df['betweenness_norm'] +
    WEIGHTS['traffic_potential'] * df['hub_norm'] +
    WEIGHTS['spending_potential'] * df['eigenvector_norm']
)

df['site_score_norm'] = normalize_series(df['site_score'])

print(f"\nSite scores computed for {len(df):,} locations")
print(f"Score range: {df['site_score'].min():.4f} to {df['site_score'].max():.4f}")

# ============================================================
# TOP SITES BY CATEGORY
# ============================================================
print("\n" + "=" * 70)
print("TOP SITES BY CATEGORY")
print("=" * 70)

categories = df['TOP_CATEGORY'].value_counts().head(10).index.tolist()

top_sites_by_category = {}

for category in categories:
    cat_df = df[df['TOP_CATEGORY'] == category].sort_values('site_score', ascending=False)

    print(f"\n--- {category} ---")
    print(f"{'Rank':<5} {'Location':<35} {'City':<20} {'Score':<8}")
    print("-" * 70)

    top_sites = []
    for i, (_, row) in enumerate(cat_df.head(10).iterrows(), 1):
        print(f"{i:<5} {str(row['LOCATION_NAME'])[:34]:<35} {str(row['CITY'])[:19]:<20} {row['site_score']:.4f}")
        top_sites.append({
            'rank': i,
            'location': row['LOCATION_NAME'],
            'brand': row['BRAND_NAME'],
            'city': row['CITY'],
            'county': row['county_name'],
            'score': float(row['site_score']),
            'lat': float(row['LATITUDE']),
            'lon': float(row['LONGITUDE'])
        })

    top_sites_by_category[category] = top_sites

# ============================================================
# TOP SITES OVERALL
# ============================================================
print("\n" + "=" * 70)
print("TOP 25 SITES OVERALL")
print("=" * 70)

top_overall = df.sort_values('site_score', ascending=False).head(25)

print(f"\n{'Rank':<5} {'Location':<30} {'Category':<25} {'City':<15} {'Score':<8}")
print("-" * 85)

for i, (_, row) in enumerate(top_overall.iterrows(), 1):
    cat_short = str(row['TOP_CATEGORY'])[:24] if pd.notna(row['TOP_CATEGORY']) else 'Unknown'
    print(f"{i:<5} {str(row['LOCATION_NAME'])[:29]:<30} {cat_short:<25} {str(row['CITY'])[:14]:<15} {row['site_score']:.4f}")

# ============================================================
# GAP ANALYSIS - RECOMMENDATION ENGINE
# ============================================================
print("\n" + "=" * 70)
print("GAP ANALYSIS - RECOMMENDATION ENGINE")
print("=" * 70)

def get_recommendations(lat, lon, radius_miles=1.0, top_n=10):
    """
    Get recommendations for what's missing near a location
    based on association rules
    """
    nearby_brands = get_nearby_brands(lat, lon, radius_miles)

    if not nearby_brands:
        return []

    # Find missing brands based on association rules
    recommendations = []

    for _, rule in rules_df.iterrows():
        antecedent = rule['antecedent']
        consequent = rule['consequent']
        confidence = rule['confidence']
        lift = rule['lift']

        # If antecedent is nearby but consequent is not
        if antecedent in nearby_brands and consequent not in nearby_brands:
            recommendations.append({
                'missing_brand': consequent,
                'because_of': antecedent,
                'confidence': confidence,
                'lift': lift
            })

    # Deduplicate by missing_brand, keeping highest confidence
    seen = {}
    for rec in recommendations:
        brand = rec['missing_brand']
        if brand not in seen or rec['confidence'] > seen[brand]['confidence']:
            seen[brand] = rec

    # Sort by confidence
    result = sorted(seen.values(), key=lambda x: x['confidence'], reverse=True)
    return result[:top_n]

# Demo recommendations for underserved areas
print("\n--- Recommendations for Underserved Areas ---")

# Get underserved areas from Phase 4
underserved_areas = [
    {'name': 'Waxahachie, Ellis County', 'lat': 32.410, 'lon': -96.830},
    {'name': 'Burleson, Johnson County', 'lat': 32.550, 'lon': -97.320},
    {'name': 'Cedar Hill, Dallas County', 'lat': 32.590, 'lon': -96.920},
    {'name': 'Mansfield, Ellis County', 'lat': 32.580, 'lon': -97.150},
]

for area in underserved_areas:
    print(f"\n{area['name']}:")
    recs = get_recommendations(area['lat'], area['lon'], radius_miles=2.0)

    if recs:
        for rec in recs[:5]:
            print(f"  - {rec['missing_brand']} (conf={rec['confidence']:.2f}, because {rec['because_of']} nearby)")
    else:
        print("  No specific recommendations (area may lack nearby POIs)")

# ============================================================
# SITE FINDER - BEST LOCATIONS FOR A NEW BRAND
# ============================================================
print("\n" + "=" * 70)
print("SITE FINDER - BEST LOCATIONS FOR A NEW BRAND")
print("=" * 70)

def find_best_sites_for_brand(target_brand, top_n=10, avoid_existing=True):
    """
    Find the best locations for a new store of a specific brand
    based on where complementary brands exist but target doesn't
    """
    # Get brands that frequently appear WITH target brand
    complementary = []

    for _, row in cooccur_df.iterrows():
        if row['brand1'] == target_brand:
            complementary.append((row['brand2'], row['edge_count']))
        elif row['brand2'] == target_brand:
            complementary.append((row['brand1'], row['edge_count']))

    if not complementary:
        return []

    # Sort by co-occurrence count
    complementary = sorted(complementary, key=lambda x: x[1], reverse=True)[:10]
    comp_brands = [b for b, _ in complementary]

    print(f"\nBrands that frequently appear with {target_brand}:")
    for brand, count in complementary[:5]:
        print(f"  - {brand} ({count} times)")

    # Find locations where complementary brands exist
    candidate_locations = []

    # Get existing locations of target brand
    existing_locations = set(df[df['BRAND_NAME'] == target_brand]['spatial_cluster'].unique())

    # Score each cluster
    cluster_scores = defaultdict(float)
    cluster_info = {}

    for cluster_id in df['spatial_cluster'].unique():
        if cluster_id == -1:  # Skip noise
            continue

        if avoid_existing and cluster_id in existing_locations:
            continue

        cluster_pois = df[df['spatial_cluster'] == cluster_id]
        cluster_brands = set(cluster_pois['BRAND_NAME'].unique())

        # Score based on how many complementary brands are present
        comp_score = sum(1 for b in comp_brands if b in cluster_brands)

        if comp_score > 0:
            # Get cluster info
            city = cluster_pois['CITY'].mode().iloc[0] if len(cluster_pois['CITY'].mode()) > 0 else 'Unknown'
            county = cluster_pois['county_name'].mode().iloc[0] if len(cluster_pois['county_name'].mode()) > 0 else 'Unknown'
            avg_score = cluster_pois['site_score'].mean()

            cluster_scores[cluster_id] = comp_score * avg_score
            cluster_info[cluster_id] = {
                'city': city,
                'county': county,
                'poi_count': len(cluster_pois),
                'complementary_brands': [b for b in comp_brands if b in cluster_brands],
                'avg_site_score': avg_score,
                'lat': cluster_pois['LATITUDE'].mean(),
                'lon': cluster_pois['LONGITUDE'].mean()
            }

    # Sort by score
    top_clusters = sorted(cluster_scores.items(), key=lambda x: x[1], reverse=True)[:top_n]

    results = []
    for cluster_id, score in top_clusters:
        info = cluster_info[cluster_id]
        results.append({
            'cluster_id': cluster_id,
            'score': score,
            **info
        })

    return results

# Demo: Find best sites for specific brands
demo_brands = ['Starbucks', 'Chick-fil-A', 'CVS', 'Target']

for brand in demo_brands:
    print(f"\n--- Best New Locations for {brand} ---")
    sites = find_best_sites_for_brand(brand, top_n=5)

    if sites:
        for i, site in enumerate(sites, 1):
            comp_str = ', '.join(site['complementary_brands'][:3])
            print(f"  {i}. {site['city']}, {site['county']} - {site['poi_count']} POIs")
            print(f"     Has: {comp_str}")
    else:
        print(f"  No suitable locations found (may already be everywhere)")

# ============================================================
# DEPRIVATION INDEX
# ============================================================
print("\n" + "=" * 70)
print("DEPRIVATION INDEX BY AREA")
print("=" * 70)

# Calculate deprivation score per city based on category coverage
essential_categories = {
    'Grocery Stores': 0.20,
    'Health and Personal Care Stores': 0.20,
    'Gasoline Stations': 0.15,
    'Restaurants and Other Eating Places': 0.15,
    'General Merchandise Stores, including Warehouse Clubs and Supercenters': 0.15,
    'Clothing and Clothing Accessories Stores': 0.10,
    'Sporting Goods, Hobby, Musical Instrument, and Book Stores': 0.05
}

# Count categories per city
city_category_counts = df.groupby(['CITY', 'TOP_CATEGORY']).size().unstack(fill_value=0)

# Calculate deprivation score
city_stats = df.groupby('CITY').agg({
    'PLACEKEY': 'count',
    'county_name': 'first',
    'LATITUDE': 'mean',
    'LONGITUDE': 'mean'
}).reset_index()
city_stats.columns = ['city', 'poi_count', 'county', 'lat', 'lon']

# Calculate category coverage score
def calc_deprivation(city):
    if city not in city_category_counts.index:
        return 1.0  # Max deprivation

    city_cats = city_category_counts.loc[city]
    score = 0

    for cat, weight in essential_categories.items():
        if cat in city_cats.index:
            count = city_cats[cat]
            # Score based on presence (1=has category, 0=missing)
            # Could be refined to consider count relative to population
            if count > 0:
                score += weight * min(count / 5, 1)  # Cap at 5 for full score

    return 1 - score  # Higher = more deprived

city_stats['deprivation_score'] = city_stats['city'].apply(calc_deprivation)
city_stats = city_stats.sort_values('deprivation_score', ascending=False)

print("\n--- Most Deprived Cities (lacking essential services) ---")
print(f"{'Rank':<5} {'City':<25} {'County':<20} {'POIs':<8} {'Deprivation':<12}")
print("-" * 75)

for i, (_, row) in enumerate(city_stats.head(20).iterrows(), 1):
    print(f"{i:<5} {str(row['city'])[:24]:<25} {str(row['county'])[:19]:<20} {int(row['poi_count']):<8} {row['deprivation_score']:.3f}")

print("\n--- Least Deprived Cities (well-served) ---")
for i, (_, row) in enumerate(city_stats.tail(10).iloc[::-1].iterrows(), 1):
    print(f"{i:<5} {str(row['city'])[:24]:<25} {str(row['county'])[:19]:<20} {int(row['poi_count']):<8} {row['deprivation_score']:.3f}")

# ============================================================
# SAVE RESULTS
# ============================================================
print("\n" + "=" * 70)
print("SAVING RESULTS")
print("=" * 70)

# Save POI data with scores
poi_scores_path = os.path.join(OUTPUT_DIR, 'site_scores.csv')
df.to_csv(poi_scores_path, index=False)
print(f"Saved: {poi_scores_path}")

# Save city deprivation scores
deprivation_path = os.path.join(OUTPUT_DIR, 'city_deprivation_scores.csv')
city_stats.to_csv(deprivation_path, index=False)
print(f"Saved: {deprivation_path}")

# Save top sites by category
all_results = {
    'weights': WEIGHTS,
    'top_sites_by_category': top_sites_by_category,
    'top_overall': top_overall[['LOCATION_NAME', 'BRAND_NAME', 'CITY', 'county_name', 'site_score']].head(25).to_dict('records')
}

results_path = os.path.join(OUTPUT_DIR, 'phase5_site_selection.json')
with open(results_path, 'w') as f:
    json.dump(all_results, f, indent=2, default=str)
print(f"Saved: {results_path}")

# ============================================================
# SUMMARY
# ============================================================
print("\n" + "=" * 70)
print("PHASE 5 SUMMARY")
print("=" * 70)

print(f"""
SITE SCORING:
  POIs scored: {len(df):,}
  Score range: {df['site_score'].min():.4f} to {df['site_score'].max():.4f}
  Top location: {top_overall.iloc[0]['LOCATION_NAME']} ({top_overall.iloc[0]['site_score']:.4f})

DEPRIVATION ANALYSIS:
  Cities analyzed: {len(city_stats)}
  Most deprived: {city_stats.iloc[0]['city']} ({city_stats.iloc[0]['deprivation_score']:.3f})
  Least deprived: {city_stats.iloc[-1]['city']} ({city_stats.iloc[-1]['deprivation_score']:.3f})

RECOMMENDATION ENGINE:
  Association rules: {len(rules_df):,}
  Brand pairs: {len(cooccur_df):,}

FILES SAVED:
  - site_scores.csv (all POIs with scores)
  - city_deprivation_scores.csv (deprivation by city)
  - phase5_site_selection.json (summary results)
""")

print("=" * 70)
print("PHASE 5 COMPLETE - SITE SELECTION MODEL READY")
print("=" * 70)
