"""
Gap Analysis Validation Script

This script performs systematic leave-one-out validation to measure
the accuracy of the gap analysis recommendations.

Methodology:
1. Sample N locations from the dataset
2. For each location:
   a. Record the brand
   b. Remove it from the dataset (in memory)
   c. Find a nearby location to run gap analysis from
   d. Run gap analysis
   e. Check if removed brand appears in top-K recommendations
3. Calculate accuracy metrics

Usage:
    python validate_gap_analysis.py
"""

import pandas as pd
import numpy as np
from math import radians, sin, cos, sqrt, atan2
from collections import defaultdict
import os
import random
import json
from datetime import datetime

# Configuration
DATA_DIR = 'data'
ANALYSIS_DIR = 'data/analysis'
OUTPUT_FILE = 'data/analysis/gap_analysis_validation.json'

# Validation parameters
SAMPLE_SIZE = 500  # Number of locations to test
RADIUS_MILES = 1.0  # Radius for gap analysis
TOP_K_VALUES = [5, 10, 20]  # Check if brand appears in top K recommendations
MIN_EDGE_COUNT_THRESHOLD = 30  # Only test brands with rules having edge_count > this
RANDOM_SEED = 42


def haversine_distance(lat1, lon1, lat2, lon2):
    """Calculate distance in miles between two coordinates"""
    R = 3959  # Earth's radius in miles
    lat1, lon1, lat2, lon2 = map(radians, [lat1, lon1, lat2, lon2])
    dlat = lat2 - lat1
    dlon = lon2 - lon1
    a = sin(dlat/2)**2 + cos(lat1) * cos(lat2) * sin(dlon/2)**2
    c = 2 * atan2(sqrt(a), sqrt(1-a))
    return R * c


def get_nearby_brands(lat, lon, radius_miles, df):
    """Get unique brands within radius_miles of a point"""
    nearby_brands = set()
    for _, row in df.iterrows():
        dist = haversine_distance(lat, lon, row['LATITUDE'], row['LONGITUDE'])
        if dist <= radius_miles and row['BRAND_NAME']:
            nearby_brands.add(row['BRAND_NAME'])
    return nearby_brands


def run_gap_analysis(lat, lon, radius_miles, df, brand_rules):
    """
    Run gap analysis for a location.
    Returns ranked recommendations for missing brands.
    """
    nearby_brands = get_nearby_brands(lat, lon, radius_miles, df)

    # Collect all recommendations with their triggers
    brand_triggers = defaultdict(list)

    for antecedent, rules in brand_rules.items():
        if antecedent in nearby_brands:
            for rule in rules:
                if rule['consequent'] not in nearby_brands:
                    brand_triggers[rule['consequent']].append({
                        'antecedent': antecedent,
                        'confidence': rule['confidence'],
                        'edge_count': rule.get('edge_count', 1),
                        'lift': rule['lift']
                    })

    # Rank recommendations by total edge_count (reliability)
    recommendations = []
    for brand, triggers in brand_triggers.items():
        total_edge_count = sum(t['edge_count'] for t in triggers)
        avg_confidence = np.mean([t['confidence'] for t in triggers])
        max_confidence = max(t['confidence'] for t in triggers)

        recommendations.append({
            'brand': brand,
            'total_edge_count': total_edge_count,
            'avg_confidence': avg_confidence,
            'max_confidence': max_confidence,
            'num_triggers': len(triggers)
        })

    # Sort by total_edge_count (primary), then by avg_confidence (secondary)
    recommendations.sort(key=lambda x: (x['total_edge_count'], x['avg_confidence']), reverse=True)

    return recommendations


def find_analysis_location(target_lat, target_lon, target_brand, target_placekey, radius_miles, df):
    """Find a nearby location to run gap analysis from (not the target itself)"""
    candidates = []
    for _, row in df.iterrows():
        if row['PLACEKEY'] == target_placekey:
            continue
        if row['BRAND_NAME'] == target_brand:
            continue
        dist = haversine_distance(target_lat, target_lon, row['LATITUDE'], row['LONGITUDE'])
        if dist <= radius_miles and dist > 0.01:  # At least 0.01 miles away
            candidates.append({
                'placekey': row['PLACEKEY'],
                'lat': row['LATITUDE'],
                'lon': row['LONGITUDE'],
                'distance': dist
            })

    if candidates:
        # Return the closest candidate
        candidates.sort(key=lambda x: x['distance'])
        return candidates[0]
    return None


def main():
    print("=" * 70)
    print("GAP ANALYSIS VALIDATION")
    print("=" * 70)
    print(f"Started: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    print()

    # Load data
    print("Loading data...")
    locations_df = pd.read_csv(os.path.join(DATA_DIR, 'final_location_data.csv'))
    print(f"  Locations: {len(locations_df):,}")

    rules_df = pd.read_csv(os.path.join(ANALYSIS_DIR, 'association_rules.csv'))
    print(f"  Association rules: {len(rules_df):,}")

    # Build brand rules lookup with edge_count
    brand_rules = defaultdict(list)
    for _, rule in rules_df.iterrows():
        brand_rules[rule['antecedent']].append({
            'consequent': rule['consequent'],
            'confidence': rule['confidence'],
            'lift': rule['lift'],
            'edge_count': rule.get('edge_count', 1)
        })

    print(f"  Brands with rules: {len(brand_rules)}")

    # Find brands that appear as consequents (can be recommended)
    consequent_brands = set(rules_df['consequent'].unique())
    print(f"  Brands that can be recommended: {len(consequent_brands)}")

    # Filter to brands with high edge_count rules
    high_confidence_consequents = set()
    for _, rule in rules_df.iterrows():
        if rule.get('edge_count', 0) >= MIN_EDGE_COUNT_THRESHOLD:
            high_confidence_consequents.add(rule['consequent'])
    print(f"  Brands with edge_count >= {MIN_EDGE_COUNT_THRESHOLD}: {len(high_confidence_consequents)}")

    # Get candidate locations for testing
    # Must: have a brand, brand must be recommendable, have coordinates
    candidates = locations_df[
        (locations_df['BRAND_NAME'].notna()) &
        (locations_df['BRAND_NAME'].isin(consequent_brands)) &
        (locations_df['LATITUDE'].notna()) &
        (locations_df['LONGITUDE'].notna())
    ].copy()

    print(f"  Candidate locations for testing: {len(candidates):,}")

    # Sample locations
    random.seed(RANDOM_SEED)
    np.random.seed(RANDOM_SEED)

    sample_size = min(SAMPLE_SIZE, len(candidates))
    sample_indices = random.sample(list(candidates.index), sample_size)
    sample_df = candidates.loc[sample_indices]

    print(f"\nValidation Parameters:")
    print(f"  Sample size: {sample_size}")
    print(f"  Radius: {RADIUS_MILES} miles")
    print(f"  Top-K values: {TOP_K_VALUES}")
    print(f"  Min edge_count threshold: {MIN_EDGE_COUNT_THRESHOLD}")
    print(f"  Random seed: {RANDOM_SEED}")
    print()

    # Run validation
    print("Running leave-one-out validation...")
    print("-" * 70)

    results = []
    skipped = {'no_analysis_loc': 0, 'already_missing': 0, 'other': 0}

    for i, (_, row) in enumerate(sample_df.iterrows()):
        if (i + 1) % 50 == 0:
            print(f"  Progress: {i + 1}/{sample_size} ({100*(i+1)/sample_size:.0f}%)")

        target_placekey = row['PLACEKEY']
        target_brand = row['BRAND_NAME']
        target_lat = row['LATITUDE']
        target_lon = row['LONGITUDE']

        # Find analysis location
        analysis_loc = find_analysis_location(
            target_lat, target_lon, target_brand, target_placekey,
            RADIUS_MILES, locations_df
        )

        if analysis_loc is None:
            skipped['no_analysis_loc'] += 1
            continue

        # Check if target brand is nearby BEFORE removal
        nearby_before = get_nearby_brands(
            analysis_loc['lat'], analysis_loc['lon'],
            RADIUS_MILES, locations_df
        )

        if target_brand not in nearby_before:
            skipped['already_missing'] += 1
            continue

        # Remove target location (in memory)
        filtered_df = locations_df[locations_df['PLACEKEY'] != target_placekey]

        # Check if target brand is still nearby after removal
        nearby_after = get_nearby_brands(
            analysis_loc['lat'], analysis_loc['lon'],
            RADIUS_MILES, filtered_df
        )

        # Run gap analysis
        recommendations = run_gap_analysis(
            analysis_loc['lat'], analysis_loc['lon'],
            RADIUS_MILES, filtered_df, brand_rules
        )

        # Check if target brand appears in recommendations
        rec_brands = [r['brand'] for r in recommendations]

        result = {
            'target_placekey': target_placekey,
            'target_brand': target_brand,
            'brand_still_nearby': target_brand in nearby_after,
            'in_recommendations': target_brand in rec_brands,
            'rank': rec_brands.index(target_brand) + 1 if target_brand in rec_brands else None,
            'total_recommendations': len(recommendations)
        }

        # Check for each top-K
        for k in TOP_K_VALUES:
            result[f'in_top_{k}'] = target_brand in rec_brands[:k]

        results.append(result)

    print(f"\nCompleted: {len(results)} tests")
    print(f"Skipped: {sum(skipped.values())} total")
    print(f"  - No nearby analysis location: {skipped['no_analysis_loc']}")
    print(f"  - Brand already missing nearby: {skipped['already_missing']}")

    # Calculate metrics
    print("\n" + "=" * 70)
    print("VALIDATION RESULTS")
    print("=" * 70)

    # Filter to cases where brand is NOT still nearby (true removal)
    true_removals = [r for r in results if not r['brand_still_nearby']]
    print(f"\nTrue removals (brand fully removed from radius): {len(true_removals)}")

    if len(true_removals) > 0:
        in_recs = sum(1 for r in true_removals if r['in_recommendations'])
        print(f"\nOverall accuracy (appears anywhere in recommendations):")
        print(f"  {in_recs}/{len(true_removals)} = {100*in_recs/len(true_removals):.1f}%")

        print(f"\nTop-K accuracy:")
        for k in TOP_K_VALUES:
            in_top_k = sum(1 for r in true_removals if r[f'in_top_{k}'])
            print(f"  Top-{k}: {in_top_k}/{len(true_removals)} = {100*in_top_k/len(true_removals):.1f}%")

        # Calculate by brand with high edge_count rules
        high_conf_results = [r for r in true_removals if r['target_brand'] in high_confidence_consequents]
        print(f"\nHigh-confidence brands (edge_count >= {MIN_EDGE_COUNT_THRESHOLD}): {len(high_conf_results)} tests")

        if len(high_conf_results) > 0:
            print(f"\nTop-K accuracy for high-confidence brands:")
            for k in TOP_K_VALUES:
                in_top_k = sum(1 for r in high_conf_results if r[f'in_top_{k}'])
                print(f"  Top-{k}: {in_top_k}/{len(high_conf_results)} = {100*in_top_k/len(high_conf_results):.1f}%")

        # Rank distribution
        ranks = [r['rank'] for r in true_removals if r['rank'] is not None]
        if ranks:
            print(f"\nRank distribution (when found):")
            print(f"  Mean rank: {np.mean(ranks):.1f}")
            print(f"  Median rank: {np.median(ranks):.1f}")
            print(f"  Min rank: {min(ranks)}")
            print(f"  Max rank: {max(ranks)}")

    # Also report on cases where brand is still nearby
    still_nearby = [r for r in results if r['brand_still_nearby']]
    print(f"\nCases where another location of same brand exists nearby: {len(still_nearby)}")

    # Save results
    output = {
        'timestamp': datetime.now().isoformat(),
        'parameters': {
            'sample_size': sample_size,
            'radius_miles': RADIUS_MILES,
            'top_k_values': TOP_K_VALUES,
            'min_edge_count_threshold': MIN_EDGE_COUNT_THRESHOLD,
            'random_seed': RANDOM_SEED
        },
        'summary': {
            'total_tests': len(results),
            'true_removals': len(true_removals),
            'skipped': skipped
        },
        'accuracy': {},
        'detailed_results': results
    }

    if len(true_removals) > 0:
        in_recs = sum(1 for r in true_removals if r['in_recommendations'])
        output['accuracy']['overall'] = round(100 * in_recs / len(true_removals), 1)

        for k in TOP_K_VALUES:
            in_top_k = sum(1 for r in true_removals if r[f'in_top_{k}'])
            output['accuracy'][f'top_{k}'] = round(100 * in_top_k / len(true_removals), 1)

        if len(high_conf_results) > 0:
            output['accuracy']['high_confidence'] = {}
            for k in TOP_K_VALUES:
                in_top_k = sum(1 for r in high_conf_results if r[f'in_top_{k}'])
                output['accuracy']['high_confidence'][f'top_{k}'] = round(100 * in_top_k / len(high_conf_results), 1)

    with open(OUTPUT_FILE, 'w') as f:
        json.dump(output, f, indent=2)

    print(f"\nResults saved to: {OUTPUT_FILE}")
    print(f"\nFinished: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")

    return output


if __name__ == '__main__':
    main()
