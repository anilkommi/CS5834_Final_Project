"""
Extract locations from location_data.csv that match brands found in
cross-shopping columns from filtered_spend_patterns_2024.csv:
- RELATED_CROSS_SHOPPING_LOCAL_BRANDS_PCT
- RELATED_CROSS_SHOPPING_PHYSICAL_BRANDS_PCT
- RELATED_CROSS_SHOPPING_SAME_CATEGORY_BRANDS_PCT

Matches against BRAND_NAME or LOCATION_NAME columns in location_data.csv
"""

import pandas as pd
import json

# Cross-shopping columns to extract brands from
CROSS_SHOPPING_COLUMNS = [
    'RELATED_CROSS_SHOPPING_LOCAL_BRANDS_PCT',
    'RELATED_CROSS_SHOPPING_PHYSICAL_BRANDS_PCT',
    'RELATED_CROSS_SHOPPING_SAME_CATEGORY_BRANDS_PCT'
]

# ============================================================
# STEP 1: Extract all unique brand names from cross-shopping data
# ============================================================
print("Loading spend patterns data (cross-shopping columns)...")
spend_df = pd.read_csv(
    'data/filtered_spend_patterns_2024.csv',
    usecols=CROSS_SHOPPING_COLUMNS
)

print(f"Loaded {len(spend_df):,} rows")

# Extract all unique brand names from all JSON columns
all_brands = set()
brands_by_column = {}

print("\nParsing cross-shopping brand data...")
for col in CROSS_SHOPPING_COLUMNS:
    column_brands = set()
    for value in spend_df[col].dropna():
        try:
            if isinstance(value, str) and value.strip() and value != '{}':
                parsed = json.loads(value.replace("'", '"'))
                if isinstance(parsed, dict):
                    column_brands.update(parsed.keys())
        except json.JSONDecodeError:
            continue

    brands_by_column[col] = column_brands
    all_brands.update(column_brands)
    print(f"  {col}: {len(column_brands):,} unique brands")

print(f"\nTotal unique brands across all columns: {len(all_brands):,}")

print("\n--- Sample brands (first 30) ---")
for brand in sorted(all_brands)[:30]:
    print(f"  {brand}")

# ============================================================
# STEP 2: Load location data and filter by matching brands
# ============================================================
print("\n" + "=" * 70)
print("Loading location data...")
location_df = pd.read_csv('data/location_data.csv')

print(f"Loaded {len(location_df):,} locations")

# Convert to lowercase for case-insensitive matching
all_brands_lower = {b.lower() for b in all_brands}

# Match against BRAND_NAME
brand_name_match = location_df['BRAND_NAME'].fillna('').str.lower().isin(all_brands_lower)

# Match against LOCATION_NAME
location_name_match = location_df['LOCATION_NAME'].fillna('').str.lower().isin(all_brands_lower)

# Combine matches (either BRAND_NAME or LOCATION_NAME matches)
matched_locations = location_df[brand_name_match | location_name_match].copy()

print(f"\n--- Matching Results ---")
print(f"Locations matching by BRAND_NAME: {brand_name_match.sum():,}")
print(f"Locations matching by LOCATION_NAME: {location_name_match.sum():,}")
print(f"Total matched locations (union): {len(matched_locations):,}")

# Add a column to indicate match type
matched_locations['MATCH_TYPE'] = 'Unknown'
matched_locations.loc[brand_name_match[matched_locations.index], 'MATCH_TYPE'] = 'BRAND_NAME'
matched_locations.loc[location_name_match[matched_locations.index], 'MATCH_TYPE'] = 'LOCATION_NAME'
matched_locations.loc[
    brand_name_match[matched_locations.index] & location_name_match[matched_locations.index],
    'MATCH_TYPE'
] = 'BOTH'

# ============================================================
# STEP 3: Show summary of matched brands
# ============================================================
print("\n" + "=" * 70)
print("MATCHED BRANDS SUMMARY")
print("=" * 70)

print("\n--- Top 30 Matched Brand Names ---")
print(matched_locations['BRAND_NAME'].value_counts().head(30).to_string())

print("\n--- Top 30 Matched Location Names ---")
print(matched_locations['LOCATION_NAME'].value_counts().head(30).to_string())

print("\n--- Match Type Distribution ---")
print(matched_locations['MATCH_TYPE'].value_counts().to_string())

# ============================================================
# STEP 4: Save results
# ============================================================
output_path = 'data/cross_shopping_matched_locations.csv'
matched_locations.to_csv(output_path, index=False)

print(f"\n" + "=" * 70)
print(f"Saved {len(matched_locations):,} matched locations to: {output_path}")
print("=" * 70)

# Also save the list of brands found
brands_output_path = 'data/cross_shopping_brands_list.csv'
brands_list = []
for brand in sorted(all_brands):
    sources = []
    for col, col_brands in brands_by_column.items():
        if brand in col_brands:
            # Shorten column name for readability
            short_name = col.replace('RELATED_CROSS_SHOPPING_', '').replace('_PCT', '')
            sources.append(short_name)
    brands_list.append({'brand': brand, 'source_columns': ', '.join(sources)})

brands_df = pd.DataFrame(brands_list)
brands_df.to_csv(brands_output_path, index=False)
print(f"Saved {len(all_brands):,} unique brand names to: {brands_output_path}")
