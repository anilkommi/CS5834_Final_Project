"""
Create exclusion list of locations from location_data.csv
that do NOT match with cross_shopping_matched_locations.csv
Uses PLACEKEY for comparison
"""

import pandas as pd

# ============================================================
# LOAD DATA
# ============================================================
print("Loading location data...")
location_df = pd.read_csv('data/location_data.csv')
print(f"Total locations: {len(location_df):,}")

print("Loading cross-shopping matched locations...")
matched_df = pd.read_csv('data/cross_shopping_matched_locations.csv')
print(f"Matched locations: {len(matched_df):,}")

# ============================================================
# FIND EXCLUSIONS (locations NOT in matched list)
# ============================================================
matched_placekeys = set(matched_df['PLACEKEY'])

# Filter locations where PLACEKEY is NOT in the matched list
exclusion_df = location_df[~location_df['PLACEKEY'].isin(matched_placekeys)].copy()

print(f"\n--- Results ---")
print(f"Total locations: {len(location_df):,}")
print(f"Matched locations: {len(matched_placekeys):,}")
print(f"Excluded locations: {len(exclusion_df):,}")

# ============================================================
# SAVE EXCLUSION LIST
# ============================================================
output_path = 'data/exclusion_list.csv'
exclusion_df.to_csv(output_path, index=False)

print(f"\nSaved exclusion list to: {output_path}")
print(f"Contains {len(exclusion_df):,} locations not found in cross-shopping matches")
