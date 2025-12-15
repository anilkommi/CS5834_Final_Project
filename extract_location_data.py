"""
Extract location and business data from filtered_spend_patterns_2024.csv
Keeps one record per PLACEKEY with most common values for each property
Outputs: data/location_data.csv
"""

import pandas as pd

# Columns to extract
columns_to_extract = [
    'PLACEKEY',
    'LATITUDE',
    'LONGITUDE',
    'LOCATION_NAME',
    'BRAND_NAME',
    'BRANDS',
    'SUB_CATEGORY',
    'TOP_CATEGORY',
    'NAICS_CODE',
    'STREET_ADDRESS',
    'CITY',
    'POSTAL_CODE',
    'county_fips',
    'county_name'
]

# 9 core DFW counties to include
TARGET_COUNTIES = {
    'Dallas County',
    'Tarrant County',
    'Collin County',
    'Denton County',
    'Rockwall County',
    'Kaufman County',
    'Ellis County',
    'Johnson County',
    'Hunt County'
}

print("Loading dataset...")
df = pd.read_csv('data/filtered_spend_patterns_2024.csv', usecols=columns_to_extract)

print(f"Loaded {len(df):,} rows")
print(f"Unique PLACEKEYs: {df['PLACEKEY'].nunique():,}")

# Filter to only include 9 core DFW counties
print(f"\nFiltering to 9 core DFW counties...")
print(f"Counties before filter: {df['county_name'].nunique()}")
df = df[df['county_name'].isin(TARGET_COUNTIES)]
print(f"Counties after filter: {df['county_name'].nunique()}")
print(f"Rows after county filter: {len(df):,}")

# Function to get the most common value (mode) for a column
def most_common(series):
    """Return most common non-null value, or first value if all null"""
    non_null = series.dropna()
    if len(non_null) == 0:
        return None
    mode_result = non_null.mode()
    if len(mode_result) > 0:
        return mode_result.iloc[0]
    return non_null.iloc[0]

print("\nAggregating by PLACEKEY (keeping most common values)...")

# Group by PLACEKEY and get most common value for each column
aggregation = {col: most_common for col in columns_to_extract if col != 'PLACEKEY'}
df_unique = df.groupby('PLACEKEY', as_index=False).agg(aggregation)

# Reorder columns to match original order
df_unique = df_unique[columns_to_extract]

print(f"Reduced to {len(df_unique):,} unique locations")

# Save to new CSV
output_path = 'data/location_data.csv'
df_unique.to_csv(output_path, index=False)

print(f"\nSaved to: {output_path}")
print(f"Output file contains {len(df_unique):,} rows and {len(df_unique.columns)} columns")
