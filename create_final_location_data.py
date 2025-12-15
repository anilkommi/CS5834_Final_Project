"""
Create final_location_data.csv from location_data.csv
by excluding locations found in exclusion_list.csv
Uses PLACEKEY for comparison
"""

import pandas as pd

# ============================================================
# LOAD DATA
# ============================================================
print("Loading location data...")
location_df = pd.read_csv('data/location_data.csv')
print(f"Total locations: {len(location_df):,}")

print("Loading exclusion list...")
exclusion_df = pd.read_csv('data/exclusion_list.csv')
print(f"Exclusion list: {len(exclusion_df):,}")

# ============================================================
# EXCLUDE LOCATIONS
# ============================================================
exclusion_placekeys = set(exclusion_df['PLACEKEY'])

# Filter locations where PLACEKEY is NOT in the exclusion list
final_df = location_df[~location_df['PLACEKEY'].isin(exclusion_placekeys)].copy()

print(f"\n--- Results ---")
print(f"Total locations: {len(location_df):,}")
print(f"Excluded locations: {len(exclusion_placekeys):,}")
print(f"Final locations: {len(final_df):,}")

# ============================================================
# SAVE FINAL DATA
# ============================================================
output_path = 'data/final_location_data.csv'
final_df.to_csv(output_path, index=False)

print(f"\nSaved final location data to: {output_path}")
print(f"Contains {len(final_df):,} locations")
