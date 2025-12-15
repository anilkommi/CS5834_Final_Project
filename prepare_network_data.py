"""
Prepare Spend Patterns Data for Network Analysis
- Filters to PLACEKEYs in final_location_data.csv
- Aggregates by PLACEKEY using proper percentage calculation:
  1. Convert % to counts using RAW_NUM_CUSTOMERS
  2. Sum counts across all months
  3. Calculate final % = (total_cross_shop_count / total_customers) * 100
- Transforms cross-shopping brand names to PLACEKEYs (nearest location)

Usage: python prepare_network_data.py [--sample N] [--full]
  --sample N : Process only N rows for testing (default: 1000)
  --full     : Process all rows
"""

import pandas as pd
import numpy as np
import json
from math import radians, sin, cos, sqrt, atan2
import sys
from collections import defaultdict
import re

# ============================================================
# CONFIGURATION
# ============================================================
SAMPLE_SIZE = 1000  # Default sample size for testing

# Parse command line arguments
if '--full' in sys.argv:
    SAMPLE_SIZE = None
    print("Mode: FULL PROCESSING")
elif '--sample' in sys.argv:
    idx = sys.argv.index('--sample')
    if idx + 1 < len(sys.argv):
        SAMPLE_SIZE = int(sys.argv[idx + 1])
    print(f"Mode: SAMPLE ({SAMPLE_SIZE} rows)")
else:
    print(f"Mode: SAMPLE ({SAMPLE_SIZE} rows) - use --full for complete processing")

# Cross-shopping columns to process
CROSS_SHOPPING_COLS = [
    'RELATED_CROSS_SHOPPING_LOCAL_BRANDS_PCT',
    'RELATED_CROSS_SHOPPING_PHYSICAL_BRANDS_PCT',
    'RELATED_CROSS_SHOPPING_SAME_CATEGORY_BRANDS_PCT'
]

# Base count column for converting percentages to counts
BASE_COUNT_COL = 'RAW_NUM_CUSTOMERS'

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

def parse_json_field(value):
    """
    Safely parse JSON field.
    Handles two formats:
    1. Old format: {"brand": pct, "brand2": pct2}
    2. New format: {"key_value": [{"key": "brand", "value": pct}, ...]}
    """
    if pd.isna(value) or value == '{}' or value == '':
        return {}
    try:
        if isinstance(value, str):
            # First try parsing as-is (proper JSON with double quotes)
            try:
                parsed = json.loads(value)
            except json.JSONDecodeError:
                # If that fails, try replacing single quotes used as JSON delimiters
                fixed = re.sub(r"'(\s*[:\}\],])", r'"\1', value)  # closing quotes
                fixed = re.sub(r"([\{\[,:\s])\s*'", r'\1"', fixed)  # opening quotes
                parsed = json.loads(fixed)

            # Handle new format: {"key_value": [{"key": "brand", "value": pct}, ...]}
            if isinstance(parsed, dict) and 'key_value' in parsed:
                result = {}
                for item in parsed['key_value']:
                    if isinstance(item, dict) and 'key' in item and 'value' in item:
                        result[item['key']] = item['value']
                return result

            return parsed
        return {}
    except:
        return {}

def most_common(series):
    """Return most common non-null value"""
    non_null = series.dropna()
    if len(non_null) == 0:
        return None
    mode_result = non_null.mode()
    if len(mode_result) > 0:
        return mode_result.iloc[0]
    return non_null.iloc[0]

def aggregate_cross_shopping_with_counts(group_df, cross_shop_col):
    """
    Properly aggregate cross-shopping percentages by:
    1. Converting % to counts using RAW_NUM_CUSTOMERS
    2. Summing counts across all months
    3. Calculating final % = (total_cross_shop_count / total_customers) * 100

    Returns: JSON string with brand -> percentage (0-100, rounded to integer)
    """
    # Sum total customers across all rows for this PLACEKEY
    total_customers = group_df[BASE_COUNT_COL].sum()

    if total_customers == 0:
        return '{}'

    # Accumulate cross-shopping counts per brand
    brand_counts = defaultdict(float)

    for _, row in group_df.iterrows():
        raw_customers = row[BASE_COUNT_COL]
        if pd.isna(raw_customers) or raw_customers == 0:
            continue

        parsed = parse_json_field(row[cross_shop_col])
        for brand, pct in parsed.items():
            if isinstance(pct, (int, float)) and pct > 0:
                # Convert percentage to count: count = raw_customers * (pct / 100)
                count = raw_customers * (pct / 100.0)
                brand_counts[brand] += count

    if not brand_counts:
        return '{}'

    # Calculate final percentages: (total_count / total_customers) * 100, rounded
    result = {}
    for brand, count in brand_counts.items():
        final_pct = round((count / total_customers) * 100)
        if final_pct > 0:  # Only include non-zero percentages
            result[brand] = final_pct

    return json.dumps(result) if result else '{}'

# ============================================================
# STEP 1: LOAD REFERENCE DATA
# ============================================================
print("\n" + "=" * 60)
print("STEP 1: Loading reference data (final_location_data.csv)")
print("=" * 60)

location_df = pd.read_csv('data/final_location_data.csv')
print(f"Loaded {len(location_df):,} locations")

# Get valid PLACEKEYs
valid_placekeys = set(location_df['PLACEKEY'].dropna())
print(f"Valid PLACEKEYs: {len(valid_placekeys):,}")

# Build brand lookup: brand_name -> [(placekey, lat, lon), ...]
print("\nBuilding brand lookup...")
brand_lookup = defaultdict(list)

for _, row in location_df.iterrows():
    placekey = row['PLACEKEY']
    lat = row['LATITUDE']
    lon = row['LONGITUDE']

    if pd.notna(lat) and pd.notna(lon):
        # Add by BRAND_NAME
        if pd.notna(row['BRAND_NAME']):
            brand_lookup[row['BRAND_NAME'].lower()].append((placekey, lat, lon))

        # Add by LOCATION_NAME
        if pd.notna(row['LOCATION_NAME']):
            brand_lookup[row['LOCATION_NAME'].lower()].append((placekey, lat, lon))

print(f"Brand lookup entries: {len(brand_lookup):,}")

# ============================================================
# STEP 2: LOAD AND FILTER SPEND PATTERNS
# ============================================================
print("\n" + "=" * 60)
print("STEP 2: Loading and filtering spend patterns")
print("=" * 60)

# Load spend patterns
print("Loading filtered_spend_patterns_2024.csv...")
spend_df = pd.read_csv('data/filtered_spend_patterns_2024.csv')
print(f"Loaded {len(spend_df):,} rows")

# Filter to valid PLACEKEYs
spend_df = spend_df[spend_df['PLACEKEY'].isin(valid_placekeys)]
print(f"After filtering to valid PLACEKEYs: {len(spend_df):,} rows")

# Sample for testing
if SAMPLE_SIZE and len(spend_df) > SAMPLE_SIZE:
    spend_df = spend_df.head(SAMPLE_SIZE)
    print(f"Using sample of {len(spend_df):,} rows for testing")

# ============================================================
# STEP 3: AGGREGATE BY PLACEKEY (with proper percentage calculation)
# ============================================================
print("\n" + "=" * 60)
print("STEP 3: Aggregating by PLACEKEY (proper % calculation)")
print("=" * 60)

print(f"Aggregating {len(spend_df):,} rows...")
print("Using RAW_NUM_CUSTOMERS to convert % to counts, then recalculating %")

# First, aggregate non-cross-shopping columns using most_common
non_cross_cols = [col for col in spend_df.columns if col not in CROSS_SHOPPING_COLS and col != 'PLACEKEY']
agg_rules = {col: most_common for col in non_cross_cols}

# Group by PLACEKEY and aggregate non-cross-shopping columns
aggregated_df = spend_df.groupby('PLACEKEY', as_index=False).agg(agg_rules)
print(f"After initial aggregation: {len(aggregated_df):,} unique PLACEKEYs")

# Now properly aggregate cross-shopping columns using count-based calculation
print("\nAggregating cross-shopping columns with proper % calculation...")
total_placekeys = len(aggregated_df)

for col in CROSS_SHOPPING_COLS:
    print(f"  Processing {col}...")
    results = []

    for i, placekey in enumerate(aggregated_df['PLACEKEY']):
        if (i + 1) % 1000 == 0 or (i + 1) == total_placekeys:
            print(f"    Progress: {i + 1}/{total_placekeys} ({(i+1)/total_placekeys*100:.1f}%)", end='\r')

        # Get all rows for this PLACEKEY from original data
        group_df = spend_df[spend_df['PLACEKEY'] == placekey]

        # Aggregate using proper count-based calculation
        aggregated_json = aggregate_cross_shopping_with_counts(group_df, col)
        results.append(aggregated_json)

    aggregated_df[col] = results
    print(f"    Completed: {col}                    ")

print(f"\nAfter aggregation: {len(aggregated_df):,} unique PLACEKEYs")

# ============================================================
# STEP 4: TRANSFORM BRAND NAMES TO PLACEKEYS
# ============================================================
print("\n" + "=" * 60)
print("STEP 4: Transforming brand names to PLACEKEYs")
print("=" * 60)

def transform_cross_shopping(row, col_name):
    """Transform brand names to nearest PLACEKEYs"""
    source_placekey = row['PLACEKEY']
    source_lat = row.get('LATITUDE')
    source_lon = row.get('LONGITUDE')

    # If no source coordinates, try to get from location_df
    if pd.isna(source_lat) or pd.isna(source_lon):
        loc_match = location_df[location_df['PLACEKEY'] == source_placekey]
        if len(loc_match) > 0:
            source_lat = loc_match.iloc[0]['LATITUDE']
            source_lon = loc_match.iloc[0]['LONGITUDE']
        else:
            return '{}'

    # Parse the cross-shopping JSON
    cross_shop = parse_json_field(row[col_name])
    if not cross_shop:
        return '{}'

    # Transform each brand to nearest PLACEKEY
    transformed = {}
    for brand, count in cross_shop.items():
        brand_lower = brand.lower()

        # Skip if brand not in lookup
        if brand_lower not in brand_lookup:
            continue

        # Find nearest PLACEKEY
        candidates = brand_lookup[brand_lower]
        if not candidates:
            continue

        # Calculate distances and find nearest
        min_dist = float('inf')
        nearest_placekey = None

        for placekey, lat, lon in candidates:
            # Skip self-reference
            if placekey == source_placekey:
                continue

            # Only consider PLACEKEYs that exist in final_location_data.csv
            if placekey not in valid_placekeys:
                continue

            dist = haversine_distance(source_lat, source_lon, lat, lon)
            if dist < min_dist:
                min_dist = dist
                nearest_placekey = placekey

        if nearest_placekey:
            # If same PLACEKEY appears multiple times, sum the counts
            if nearest_placekey in transformed:
                transformed[nearest_placekey] += int(count)
            else:
                transformed[nearest_placekey] = int(count)

    return json.dumps(transformed) if transformed else '{}'

# Process each cross-shopping column
for col in CROSS_SHOPPING_COLS:
    print(f"\nProcessing {col}...")
    new_col = col + '_PLACEKEYS'

    # Process with progress
    total = len(aggregated_df)
    results = []

    for i, (idx, row) in enumerate(aggregated_df.iterrows()):
        if (i + 1) % 100 == 0 or (i + 1) == total:
            print(f"  Progress: {i + 1}/{total} ({(i+1)/total*100:.1f}%)", end='\r')
        results.append(transform_cross_shopping(row, col))

    aggregated_df[new_col] = results
    print(f"  Completed: {col}")

# ============================================================
# STEP 5: CONSOLIDATE ALL CROSS-SHOPPING DATA
# ============================================================
print("\n" + "=" * 60)
print("STEP 5: Consolidating all cross-shopping categories")
print("=" * 60)

def consolidate_cross_shopping(row):
    """
    Combine all three cross-shopping PLACEKEY columns into one.
    Uses AVERAGE instead of sum to keep values in 0-100 range.
    """
    # Track sum and count for each placekey to calculate average
    placekey_sum = {}
    placekey_count = {}

    for col in [c + '_PLACEKEYS' for c in CROSS_SHOPPING_COLS]:
        if col not in row:
            continue
        data = parse_json_field(row[col])
        for placekey, weight in data.items():
            if placekey in placekey_sum:
                placekey_sum[placekey] += int(weight)
                placekey_count[placekey] += 1
            else:
                placekey_sum[placekey] = int(weight)
                placekey_count[placekey] = 1

    # Calculate average for each placekey
    combined = {}
    for placekey in placekey_sum:
        avg_weight = round(placekey_sum[placekey] / placekey_count[placekey])
        if avg_weight > 0:
            combined[placekey] = avg_weight

    return json.dumps(combined) if combined else '{}'

print("Creating consolidated cross-shopping column...")
aggregated_df['CROSS_SHOPPING_ALL_PLACEKEYS'] = aggregated_df.apply(consolidate_cross_shopping, axis=1)

# Count non-empty
non_empty = (aggregated_df['CROSS_SHOPPING_ALL_PLACEKEYS'] != '{}').sum()
print(f"Rows with consolidated data: {non_empty:,}")

# ============================================================
# STEP 6: CREATE PRE-COMPUTED EDGE LIST
# ============================================================
print("\n" + "=" * 60)
print("STEP 6: Creating pre-computed edge list")
print("=" * 60)

def create_edge_list(df, placekey_col, edge_col, network_type):
    """Extract edges from a PLACEKEY JSON column"""
    edges = []
    for _, row in df.iterrows():
        source = row['PLACEKEY']
        data = parse_json_field(row[edge_col])
        for target, weight in data.items():
            edges.append({
                'source_placekey': source,
                'target_placekey': target,
                'weight': int(weight),
                'network_type': network_type
            })
    return edges

all_edges = []

# Process each network type
network_types = [
    ('RELATED_CROSS_SHOPPING_LOCAL_BRANDS_PCT_PLACEKEYS', 'local'),
    ('RELATED_CROSS_SHOPPING_PHYSICAL_BRANDS_PCT_PLACEKEYS', 'physical'),
    ('RELATED_CROSS_SHOPPING_SAME_CATEGORY_BRANDS_PCT_PLACEKEYS', 'same_category'),
    ('CROSS_SHOPPING_ALL_PLACEKEYS', 'all')
]

for col, net_type in network_types:
    print(f"  Extracting edges for {net_type}...")
    edges = create_edge_list(aggregated_df, 'PLACEKEY', col, net_type)
    all_edges.extend(edges)
    print(f"    Found {len(edges):,} edges")

edges_df = pd.DataFrame(all_edges)
print(f"\nTotal edges: {len(edges_df):,}")

# Create lookup dictionary once (fast)
print("Building coordinate lookup...")
coord_lookup = location_df.set_index('PLACEKEY')[['LATITUDE', 'LONGITUDE', 'LOCATION_NAME', 'BRAND_NAME']].to_dict('index')

# Add source/target coordinates using fast dictionary lookup
print("Adding coordinates to edges...")
edges_df['source_lat'] = edges_df['source_placekey'].map(lambda x: coord_lookup.get(x, {}).get('LATITUDE'))
edges_df['source_lon'] = edges_df['source_placekey'].map(lambda x: coord_lookup.get(x, {}).get('LONGITUDE'))
edges_df['target_lat'] = edges_df['target_placekey'].map(lambda x: coord_lookup.get(x, {}).get('LATITUDE'))
edges_df['target_lon'] = edges_df['target_placekey'].map(lambda x: coord_lookup.get(x, {}).get('LONGITUDE'))

# Add location names
edges_df['source_name'] = edges_df['source_placekey'].map(lambda x: coord_lookup.get(x, {}).get('LOCATION_NAME', 'Unknown'))
edges_df['target_name'] = edges_df['target_placekey'].map(lambda x: coord_lookup.get(x, {}).get('LOCATION_NAME', 'Unknown'))

# Remove edges with missing coordinates
before_count = len(edges_df)
edges_df = edges_df.dropna(subset=['source_lat', 'source_lon', 'target_lat', 'target_lon'])
print(f"Removed {before_count - len(edges_df):,} edges with missing coordinates")
print(f"Final edge count: {len(edges_df):,}")

# ============================================================
# STEP 7: SAVE OUTPUT
# ============================================================
print("\n" + "=" * 60)
print("STEP 7: Saving output")
print("=" * 60)

output_path = 'data/spend_patterns_network_ready.csv'
aggregated_df.to_csv(output_path, index=False)

print(f"\nSaved to: {output_path}")
print(f"Rows: {len(aggregated_df):,}")
print(f"Columns: {len(aggregated_df.columns)}")

# Save as parquet for faster loading (if pyarrow works)
parquet_path = 'data/spend_patterns_network_ready.parquet'
try:
    aggregated_df.to_parquet(parquet_path, index=False)
    print(f"Saved to: {parquet_path}")
except Exception as e:
    print(f"Parquet save failed (pyarrow issue): {e}")
    print("Skipping parquet, using CSV only")

# Save edges as CSV
edges_csv_path = 'data/network_edges.csv'
edges_df.to_csv(edges_csv_path, index=False)
print(f"Saved edges to: {edges_csv_path}")
print(f"Edge count: {len(edges_df):,}")

# Save edges as parquet (if pyarrow works)
edges_parquet_path = 'data/network_edges.parquet'
try:
    edges_df.to_parquet(edges_parquet_path, index=False)
    print(f"Saved edges to: {edges_parquet_path}")
except Exception as e:
    print(f"Parquet save failed: {e}")

# Summary statistics
print("\n" + "=" * 60)
print("SUMMARY")
print("=" * 60)

for col in CROSS_SHOPPING_COLS:
    new_col = col + '_PLACEKEYS'
    non_empty = (aggregated_df[new_col] != '{}').sum()
    print(f"\n{col}:")
    print(f"  Rows with data (original): {(aggregated_df[col] != '{}').sum():,}")
    print(f"  Rows with data (transformed): {non_empty:,}")

    # Sample transformed data
    sample_row = aggregated_df[aggregated_df[new_col] != '{}'].head(1)
    if len(sample_row) > 0:
        print(f"  Sample transformed: {sample_row[new_col].iloc[0][:100]}...")

# Consolidated column stats
print(f"\nCROSS_SHOPPING_ALL_PLACEKEYS (consolidated):")
non_empty = (aggregated_df['CROSS_SHOPPING_ALL_PLACEKEYS'] != '{}').sum()
print(f"  Rows with data: {non_empty:,}")
sample_row = aggregated_df[aggregated_df['CROSS_SHOPPING_ALL_PLACEKEYS'] != '{}'].head(1)
if len(sample_row) > 0:
    print(f"  Sample: {sample_row['CROSS_SHOPPING_ALL_PLACEKEYS'].iloc[0][:100]}...")

print("\n" + "=" * 60)
print("DONE")
print("=" * 60)
