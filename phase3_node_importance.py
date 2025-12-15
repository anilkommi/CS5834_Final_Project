"""
Phase 3: Node Importance, Community & Association Analysis (v2)
- PageRank (#11)
- HITS Algorithm (#12)
- Community Detection - Louvain (#13)
- Clique Analysis (#14) - with sampling for large networks
- Association Mining (#18) - for gap/recommendation analysis
- SKIPPED: Clique Percolation (#15) - too slow for large networks

Usage: python phase3_node_importance_v2.py
"""

import networkx as nx
import pandas as pd
import numpy as np
from collections import Counter, defaultdict
import os
import json

# ============================================================
# CONFIGURATION
# ============================================================
DATA_DIR = 'data'
OUTPUT_DIR = 'data/analysis'
os.makedirs(OUTPUT_DIR, exist_ok=True)

# ============================================================
# LOAD NETWORK
# ============================================================
print("=" * 70)
print("PHASE 3: NODE IMPORTANCE & COMMUNITY ANALYSIS (v2)")
print("=" * 70)

print("\nLoading Cross-Shopping Network...")
G = nx.read_graphml(os.path.join(DATA_DIR, 'cross_shopping_network.graphml'))
print(f"Loaded: {G.number_of_nodes():,} nodes, {G.number_of_edges():,} edges")

# Create undirected version for community detection
G_undirected = G.to_undirected()

# Load location data for additional attributes
print("Loading location data...")
locations_df = pd.read_csv(os.path.join(DATA_DIR, 'final_location_data.csv'))
placekey_to_info = locations_df.set_index('PLACEKEY').to_dict('index')

def get_node_info(node_id):
    """Get location info for a node"""
    info = placekey_to_info.get(node_id, {})
    return {
        'placekey': node_id,
        'name': info.get('LOCATION_NAME', G.nodes[node_id].get('location_name', 'Unknown')),
        'brand': info.get('BRAND_NAME', G.nodes[node_id].get('brand_name', '')),
        'category': info.get('TOP_CATEGORY', G.nodes[node_id].get('top_category', '')),
        'sub_category': info.get('SUB_CATEGORY', ''),
        'county': info.get('county_name', G.nodes[node_id].get('county', '')),
        'city': info.get('CITY', ''),
        'lat': info.get('LATITUDE', 0),
        'lon': info.get('LONGITUDE', 0)
    }

all_results = {}

# ============================================================
# CONCEPT 11: PAGERANK
# ============================================================
print("\n" + "=" * 70)
print("CONCEPT 11: PAGERANK")
print("=" * 70)

print("\nCalculating PageRank...")
pagerank = nx.pagerank(G, alpha=0.85, weight='weight')
pagerank_sorted = sorted(pagerank.items(), key=lambda x: x[1], reverse=True)

print("\n--- Top 15 POIs by PageRank ---")
for i, (node, pr) in enumerate(pagerank_sorted[:15], 1):
    info = get_node_info(node)
    print(f"{i:>2}. {info['name'][:40]:<40} {pr:.6f}  ({info['county']})")

all_results['pagerank'] = {
    'top_50': [(get_node_info(n)['name'], float(pr)) for n, pr in pagerank_sorted[:50]]
}
print("\n[PageRank complete]")

# ============================================================
# CONCEPT 12: HITS ALGORITHM
# ============================================================
print("\n" + "=" * 70)
print("CONCEPT 12: HITS ALGORITHM")
print("=" * 70)

print("\nCalculating HITS scores...")
hubs, authorities = nx.hits(G, max_iter=100, normalized=True)

authorities_sorted = sorted(authorities.items(), key=lambda x: x[1], reverse=True)
hubs_sorted = sorted(hubs.items(), key=lambda x: x[1], reverse=True)

print("\n--- Top 10 AUTHORITIES (Destinations - customers shop TO these) ---")
for i, (node, score) in enumerate(authorities_sorted[:10], 1):
    info = get_node_info(node)
    print(f"{i:>2}. {info['name'][:40]:<40} {score:.6f}")

print("\n--- Top 10 HUBS (Origins - customers shop FROM these) ---")
for i, (node, score) in enumerate(hubs_sorted[:10], 1):
    info = get_node_info(node)
    print(f"{i:>2}. {info['name'][:40]:<40} {score:.6f}")

all_results['hits'] = {
    'top_authorities': [(get_node_info(n)['name'], float(s)) for n, s in authorities_sorted[:50]],
    'top_hubs': [(get_node_info(n)['name'], float(s)) for n, s in hubs_sorted[:50]]
}
print("\n[HITS complete]")

# ============================================================
# CONCEPT 13: COMMUNITY DETECTION (LOUVAIN)
# ============================================================
print("\n" + "=" * 70)
print("CONCEPT 13: COMMUNITY DETECTION (Louvain)")
print("=" * 70)

try:
    from community import community_louvain

    print("\nDetecting communities...")
    partition = community_louvain.best_partition(G_undirected, weight='weight', random_state=42)
    modularity = community_louvain.modularity(partition, G_undirected, weight='weight')

    # Group nodes by community
    communities = defaultdict(list)
    for node, comm_id in partition.items():
        communities[comm_id].append(node)

    comm_sizes = sorted([(c, len(nodes)) for c, nodes in communities.items()],
                        key=lambda x: x[1], reverse=True)

    print(f"\nCommunities found: {len(communities)}")
    print(f"Modularity: {modularity:.4f}")
    print(f"\n--- Top 10 Communities ---")

    for comm_id, size in comm_sizes[:10]:
        nodes = communities[comm_id]
        brands = Counter([get_node_info(n)['brand'] for n in nodes if get_node_info(n)['brand']])
        top_brands = brands.most_common(3)
        brand_str = ', '.join([f"{b}" for b, c in top_brands])
        print(f"  Community {comm_id}: {size} nodes - {brand_str}")

    all_results['communities'] = {
        'num_communities': len(communities),
        'modularity': float(modularity),
        'sizes': {str(c): s for c, s in comm_sizes}
    }

except ImportError:
    print("WARNING: python-louvain not installed")
    partition = {}
    communities = {}

print("\n[Community detection complete]")

# ============================================================
# CONCEPT 14: CLIQUE ANALYSIS (SAMPLED)
# ============================================================
print("\n" + "=" * 70)
print("CONCEPT 14: CLIQUE ANALYSIS")
print("=" * 70)

# Sample for large networks
MAX_NODES = 3000
if G_undirected.number_of_nodes() > MAX_NODES:
    print(f"\nSampling top {MAX_NODES} nodes by degree for clique analysis...")
    degree_dict = dict(G_undirected.degree())
    top_nodes = sorted(degree_dict.keys(), key=lambda x: degree_dict[x], reverse=True)[:MAX_NODES]
    G_sample = G_undirected.subgraph(top_nodes).copy()
else:
    G_sample = G_undirected

print(f"Finding cliques in graph with {G_sample.number_of_nodes()} nodes...")
cliques = list(nx.find_cliques(G_sample))
print(f"Found {len(cliques):,} maximal cliques")

# Size distribution
clique_sizes = Counter([len(c) for c in cliques])
print(f"\n--- Clique Size Distribution ---")
for size in sorted(clique_sizes.keys())[:15]:
    print(f"  Size {size}: {clique_sizes[size]:,} cliques")

# Store cliques for association mining
cliques_sorted = sorted(cliques, key=len, reverse=True)
max_size = len(cliques_sorted[0]) if cliques_sorted else 0
print(f"\nMax clique size: {max_size}")

all_results['cliques'] = {
    'total': len(cliques),
    'max_size': max_size,
    'size_distribution': {str(k): v for k, v in clique_sizes.items()}
}
print("\n[Clique analysis complete]")

# ============================================================
# CONCEPT 18: ASSOCIATION MINING (Gap Analysis)
# Using actual edge weights (cross-shopping %) instead of cliques
# ============================================================
print("\n" + "=" * 70)
print("CONCEPT 18: ASSOCIATION MINING (Edge-Weight Based)")
print("=" * 70)

print("\nBuilding brand co-occurrence from cross-shopping edges...")

# Build brand info lookup with categories
brand_to_category = {}
for node in G.nodes():
    info = get_node_info(node)
    brand = info['brand']
    if brand and brand != 'Unknown Brand':
        brand_to_category[brand] = info['category']

# Aggregate edge weights by brand pairs
# Edge weight = % of customers who cross-shop (0-100)
brand_crossshop = defaultdict(lambda: defaultdict(list))  # brand1 -> brand2 -> [weights]
brand_total_weight = defaultdict(float)  # Total outgoing weight per brand

for source, target, data in G.edges(data=True):
    source_info = get_node_info(source)
    target_info = get_node_info(target)

    source_brand = source_info['brand']
    target_brand = target_info['brand']
    weight = float(data.get('weight', 0))

    if source_brand and target_brand and source_brand != 'Unknown Brand' and target_brand != 'Unknown Brand':
        if source_brand != target_brand:  # Exclude self-loops
            brand_crossshop[source_brand][target_brand].append(weight)
            brand_total_weight[source_brand] += weight

# Calculate average cross-shopping percentage for each brand pair
brand_cooccurrence = defaultdict(lambda: defaultdict(float))
brand_edge_count = defaultdict(lambda: defaultdict(int))

for b1 in brand_crossshop:
    for b2 in brand_crossshop[b1]:
        weights = brand_crossshop[b1][b2]
        if weights:
            avg_weight = sum(weights) / len(weights)
            brand_cooccurrence[b1][b2] = avg_weight
            brand_edge_count[b1][b2] = len(weights)

print(f"Found {len(brand_cooccurrence):,} brands with cross-shopping data")

# Find frequent brand pairs (by average cross-shopping %)
print("\n--- Top 20 Brand Pairs (by avg cross-shopping %) ---")
brand_pairs = []
for b1 in brand_cooccurrence:
    for b2, avg_pct in brand_cooccurrence[b1].items():
        edge_count = brand_edge_count[b1][b2]
        if edge_count >= 3:  # Minimum 3 edges between brand pair
            brand_pairs.append((b1, b2, avg_pct, edge_count))

brand_pairs_sorted = sorted(brand_pairs, key=lambda x: x[2], reverse=True)

for b1, b2, avg_pct, count in brand_pairs_sorted[:20]:
    cat1 = brand_to_category.get(b1, 'Unknown')[:20]
    cat2 = brand_to_category.get(b2, 'Unknown')[:20]
    print(f"  {b1} -> {b2}: {avg_pct:.1f}% ({count} edges) [{cat1} -> {cat2}]")

# Build association rules using edge weights
print("\n--- Association Rules (based on cross-shopping %) ---")
print("Filtering: Different categories only, min 5 edges, min 10% avg cross-shop")

# Calculate brand frequency (how many edges originate from this brand)
brand_edge_frequency = defaultdict(int)
for b1 in brand_crossshop:
    for b2 in brand_crossshop[b1]:
        brand_edge_frequency[b1] += len(brand_crossshop[b1][b2])

total_edges = sum(brand_edge_frequency.values())

# Generate rules - only for DIFFERENT categories
rules = []
for b1 in brand_cooccurrence:
    cat1 = brand_to_category.get(b1, '')

    for b2, avg_pct in brand_cooccurrence[b1].items():
        cat2 = brand_to_category.get(b2, '')
        edge_count = brand_edge_count[b1][b2]

        # Skip same-category pairs (don't recommend another coffee shop near a coffee shop)
        if cat1 and cat2 and cat1 == cat2:
            continue

        # Minimum thresholds
        if edge_count < 5 or avg_pct < 10:
            continue

        # Confidence: average cross-shopping percentage (0-1 scale)
        confidence = avg_pct / 100.0

        # Support: fraction of all edges involving this pair
        support = edge_count / total_edges if total_edges > 0 else 0

        # Lift: how much more likely than random
        # P(B|A) / P(B) where P(B) = frequency of B as target / total targets
        b2_as_target = sum(brand_edge_count[x][b2] for x in brand_edge_count if b2 in brand_edge_count[x])
        p_b = b2_as_target / total_edges if total_edges > 0 else 0
        lift_raw = confidence / p_b if p_b > 0 else 1.0

        rules.append({
            'antecedent': b1,
            'consequent': b2,
            'antecedent_category': cat1,
            'consequent_category': cat2,
            'confidence': confidence,
            'support': support,
            'lift_raw': lift_raw,
            'avg_crossshop_pct': avg_pct,
            'edge_count': edge_count
        })

# Normalize lift to 1-10 scale using log transformation
# This preserves relative ordering while making values interpretable
import math

if rules:
    lift_values = [r['lift_raw'] for r in rules]
    min_lift = min(lift_values)
    max_lift = max(lift_values)

    # Use log scale for normalization (lift is typically log-distributed)
    log_min = math.log(max(min_lift, 1))
    log_max = math.log(max(max_lift, 1))

    for rule in rules:
        log_lift = math.log(max(rule['lift_raw'], 1))
        if log_max > log_min:
            # Normalize to 1-10 scale
            normalized = 1 + 9 * (log_lift - log_min) / (log_max - log_min)
        else:
            normalized = 5.0
        rule['lift'] = round(normalized, 1)

    print(f"\nLift normalization: raw range [{min_lift:.1f}, {max_lift:.1f}] -> normalized [1, 10]")

# Sort by confidence (most reliable associations)
rules_sorted = sorted(rules, key=lambda x: (x['confidence'], x['edge_count']), reverse=True)

print(f"\nFound {len(rules_sorted)} association rules (different categories)")
print("\nTop 20 rules by confidence:")
for rule in rules_sorted[:20]:
    print(f"  {rule['antecedent']} -> {rule['consequent']}: "
          f"conf={rule['confidence']:.0%}, lift={rule['lift']:.1f}, edges={rule['edge_count']}")

all_results['association_rules'] = {
    'total_brand_pairs': len(brand_pairs),
    'total_rules': len(rules_sorted),
    'top_pairs': [(b1, b2, avg_pct, count) for b1, b2, avg_pct, count in brand_pairs_sorted[:100]],
    'rules': rules_sorted[:200]
}

# ============================================================
# GAP ANALYSIS FUNCTION
# ============================================================
print("\n" + "=" * 70)
print("GAP ANALYSIS: Finding Missing Complementary Stores")
print("=" * 70)

def find_gaps_for_location(target_placekey, radius_neighbors=50):
    """
    Find what stores are missing near a location based on association rules
    """
    # Get brands near this location (connected in network)
    if target_placekey not in G:
        return []

    # Get neighbors (stores customers cross-shop with)
    neighbors = list(G.predecessors(target_placekey)) + list(G.successors(target_placekey))
    nearby_brands = set()
    for n in neighbors[:radius_neighbors]:
        brand = get_node_info(n)['brand']
        if brand:
            nearby_brands.add(brand)

    # Find expected brands based on rules
    recommendations = []
    for rule in rules_sorted:
        if rule['antecedent'] in nearby_brands and rule['consequent'] not in nearby_brands:
            recommendations.append({
                'missing_brand': rule['consequent'],
                'because_of': rule['antecedent'],
                'confidence': rule['confidence'],
                'lift': rule['lift']
            })

    # Deduplicate and sort by confidence
    seen = set()
    unique_recs = []
    for rec in recommendations:
        if rec['missing_brand'] not in seen:
            seen.add(rec['missing_brand'])
            unique_recs.append(rec)

    return sorted(unique_recs, key=lambda x: x['confidence'], reverse=True)[:10]

# Demo gap analysis for a few locations
print("\n--- Demo: Gap Analysis for Sample Locations ---")

sample_nodes = list(G.nodes())[:5]
for node in sample_nodes:
    info = get_node_info(node)
    print(f"\nLocation: {info['name']} ({info['brand']})")
    print(f"  City: {info['city']}, County: {info['county']}")

    gaps = find_gaps_for_location(node)
    if gaps:
        print(f"  Missing complementary stores:")
        for gap in gaps[:5]:
            print(f"    - {gap['missing_brand']} (conf={gap['confidence']:.2f}, because {gap['because_of']} nearby)")
    else:
        print(f"  No gaps identified")

# ============================================================
# SAVE RESULTS
# ============================================================
print("\n" + "=" * 70)
print("SAVING RESULTS")
print("=" * 70)

# Save JSON results
output_path = os.path.join(OUTPUT_DIR, 'phase3_node_importance.json')
with open(output_path, 'w') as f:
    json.dump(all_results, f, indent=2, default=str)
print(f"Saved: {output_path}")

# Save comprehensive node scores
print("\nCreating node importance CSV...")
importance_data = []
for node in G.nodes():
    info = get_node_info(node)
    importance_data.append({
        'placekey': node,
        'location_name': info['name'],
        'brand_name': info['brand'],
        'category': info['category'],
        'sub_category': info['sub_category'],
        'county': info['county'],
        'city': info['city'],
        'latitude': info['lat'],
        'longitude': info['lon'],
        'pagerank': pagerank.get(node, 0),
        'hub_score': hubs.get(node, 0),
        'authority_score': authorities.get(node, 0),
        'community': partition.get(node, -1)
    })

importance_df = pd.DataFrame(importance_data)
importance_csv = os.path.join(OUTPUT_DIR, 'node_importance_scores.csv')
importance_df.to_csv(importance_csv, index=False)
print(f"Saved: {importance_csv}")

# Save association rules
rules_df = pd.DataFrame(rules_sorted)
rules_csv = os.path.join(OUTPUT_DIR, 'association_rules.csv')
rules_df.to_csv(rules_csv, index=False)
print(f"Saved: {rules_csv}")

# Save brand pairs
pairs_df = pd.DataFrame(brand_pairs_sorted[:500], columns=['brand1', 'brand2', 'avg_crossshop_pct', 'edge_count'])
pairs_csv = os.path.join(OUTPUT_DIR, 'brand_cooccurrence.csv')
pairs_df.to_csv(pairs_csv, index=False)
print(f"Saved: {pairs_csv}")

# ============================================================
# SUMMARY
# ============================================================
print("\n" + "=" * 70)
print("PHASE 3 SUMMARY")
print("=" * 70)

top_pair = brand_pairs_sorted[0] if brand_pairs_sorted else ('N/A', 'N/A', 0, 0)
print(f"""
PAGERANK:
  Top location: {all_results['pagerank']['top_50'][0][0]}

HITS:
  Top Authority: {all_results['hits']['top_authorities'][0][0]}
  Top Hub: {all_results['hits']['top_hubs'][0][0]}

COMMUNITIES:
  Found: {all_results['communities']['num_communities']} communities
  Modularity: {all_results['communities']['modularity']:.4f}

CLIQUES:
  Total: {all_results['cliques']['total']:,}
  Max size: {all_results['cliques']['max_size']}

ASSOCIATION MINING (Edge-Weight Based):
  Brand pairs analyzed: {all_results['association_rules']['total_brand_pairs']:,}
  Association rules (different categories): {all_results['association_rules']['total_rules']}
  Top pair: {top_pair[0]} -> {top_pair[1]} ({top_pair[2]:.1f}% avg, {top_pair[3]} edges)
""")

print("=" * 70)
print("PHASE 3 COMPLETE")
print("=" * 70)
