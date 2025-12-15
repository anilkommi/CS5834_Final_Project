"""
Phase 2: Network Topology Analysis
Analyzes the Cross-Shopping Network structure using network science concepts:
- Connected Components (#3)
- Density (#4)
- Degree Distribution (#5)
- Clustering Coefficient (#7)
- Power Law Test (#8)
- Small World Test (#9)
- Shortest Path / Diameter (#10)
- Centrality Measures (#6)

Usage: python phase2_network_topology.py
"""

import networkx as nx
import pandas as pd
import numpy as np
from collections import Counter
import os
import json

# ============================================================
# CONFIGURATION
# ============================================================
DATA_DIR = 'data'
OUTPUT_DIR = 'data/analysis'

# Create output directory
os.makedirs(OUTPUT_DIR, exist_ok=True)

# ============================================================
# LOAD NETWORK
# ============================================================
print("=" * 70)
print("PHASE 2: NETWORK TOPOLOGY ANALYSIS")
print("=" * 70)

print("\nLoading Cross-Shopping Network...")
G = nx.read_graphml(os.path.join(DATA_DIR, 'cross_shopping_network.graphml'))
print(f"Loaded: {G.number_of_nodes():,} nodes, {G.number_of_edges():,} edges")
print(f"Directed: {G.is_directed()}")

# Convert to undirected for some analyses
G_undirected = G.to_undirected()

# ============================================================
# CONCEPT 3: CONNECTED COMPONENTS
# ============================================================
print("\n" + "=" * 70)
print("CONCEPT 3: CONNECTED COMPONENTS")
print("=" * 70)

# Weakly connected (for directed graph)
wccs = list(nx.weakly_connected_components(G))
wccs_sorted = sorted(wccs, key=len, reverse=True)

print(f"\nWeakly Connected Components: {len(wccs)}")
print(f"Largest component: {len(wccs_sorted[0]):,} nodes ({len(wccs_sorted[0])/G.number_of_nodes()*100:.1f}%)")

if len(wccs) > 1:
    print(f"Second largest: {len(wccs_sorted[1]):,} nodes")
    print(f"Isolated nodes (size=1): {sum(1 for c in wccs if len(c) == 1)}")

# Strongly connected (for directed graph)
sccs = list(nx.strongly_connected_components(G))
sccs_sorted = sorted(sccs, key=len, reverse=True)

print(f"\nStrongly Connected Components: {len(sccs)}")
print(f"Largest SCC: {len(sccs_sorted[0]):,} nodes ({len(sccs_sorted[0])/G.number_of_nodes()*100:.1f}%)")

components_results = {
    'weakly_connected': {
        'count': len(wccs),
        'largest_size': len(wccs_sorted[0]),
        'largest_pct': len(wccs_sorted[0])/G.number_of_nodes()*100,
        'size_distribution': [len(c) for c in wccs_sorted[:20]]
    },
    'strongly_connected': {
        'count': len(sccs),
        'largest_size': len(sccs_sorted[0]),
        'largest_pct': len(sccs_sorted[0])/G.number_of_nodes()*100
    }
}

# ============================================================
# CONCEPT 4: NETWORK DENSITY
# ============================================================
print("\n" + "=" * 70)
print("CONCEPT 4: NETWORK DENSITY")
print("=" * 70)

n = G.number_of_nodes()
m = G.number_of_edges()
max_edges_directed = n * (n - 1)
max_edges_undirected = n * (n - 1) / 2

density = nx.density(G)
avg_degree = 2 * m / n if n > 0 else 0

print(f"\nNodes: {n:,}")
print(f"Edges: {m:,}")
print(f"Max possible edges (directed): {max_edges_directed:,}")
print(f"Density: {density:.8f}")
print(f"Average degree: {avg_degree:.2f}")

density_results = {
    'nodes': n,
    'edges': m,
    'density': density,
    'avg_degree': avg_degree
}

# ============================================================
# CONCEPT 5: DEGREE DISTRIBUTION
# ============================================================
print("\n" + "=" * 70)
print("CONCEPT 5: DEGREE DISTRIBUTION")
print("=" * 70)

# In-degree and out-degree for directed graph
in_degrees = [d for n, d in G.in_degree()]
out_degrees = [d for n, d in G.out_degree()]
total_degrees = [d for n, d in G_undirected.degree()]

print("\n--- In-Degree Statistics ---")
print(f"Min: {min(in_degrees)}")
print(f"Max: {max(in_degrees)}")
print(f"Mean: {np.mean(in_degrees):.2f}")
print(f"Median: {np.median(in_degrees):.2f}")
print(f"Std Dev: {np.std(in_degrees):.2f}")

print("\n--- Out-Degree Statistics ---")
print(f"Min: {min(out_degrees)}")
print(f"Max: {max(out_degrees)}")
print(f"Mean: {np.mean(out_degrees):.2f}")
print(f"Median: {np.median(out_degrees):.2f}")
print(f"Std Dev: {np.std(out_degrees):.2f}")

# Top nodes by degree
in_degree_dict = dict(G.in_degree())
out_degree_dict = dict(G.out_degree())

top_in_degree = sorted(in_degree_dict.items(), key=lambda x: x[1], reverse=True)[:20]
top_out_degree = sorted(out_degree_dict.items(), key=lambda x: x[1], reverse=True)[:20]

print("\n--- Top 10 Nodes by In-Degree (Most Cross-Shopped TO) ---")
for node, deg in top_in_degree[:10]:
    name = G.nodes[node].get('location_name', 'Unknown')
    print(f"  {name}: {deg}")

print("\n--- Top 10 Nodes by Out-Degree (Most Cross-Shopping FROM) ---")
for node, deg in top_out_degree[:10]:
    name = G.nodes[node].get('location_name', 'Unknown')
    print(f"  {name}: {deg}")

degree_results = {
    'in_degree': {
        'min': int(min(in_degrees)),
        'max': int(max(in_degrees)),
        'mean': float(np.mean(in_degrees)),
        'median': float(np.median(in_degrees)),
        'std': float(np.std(in_degrees))
    },
    'out_degree': {
        'min': int(min(out_degrees)),
        'max': int(max(out_degrees)),
        'mean': float(np.mean(out_degrees)),
        'median': float(np.median(out_degrees)),
        'std': float(np.std(out_degrees))
    },
    'top_in_degree': [(G.nodes[n].get('location_name', n), d) for n, d in top_in_degree[:20]],
    'top_out_degree': [(G.nodes[n].get('location_name', n), d) for n, d in top_out_degree[:20]]
}

# ============================================================
# CONCEPT 7: CLUSTERING COEFFICIENT
# ============================================================
print("\n" + "=" * 70)
print("CONCEPT 7: CLUSTERING COEFFICIENT")
print("=" * 70)

# Use undirected graph for clustering
print("\nCalculating clustering coefficients...")
avg_clustering = nx.average_clustering(G_undirected)
transitivity = nx.transitivity(G_undirected)

print(f"Average Clustering Coefficient: {avg_clustering:.4f}")
print(f"Transitivity (Global Clustering): {transitivity:.4f}")

# Per-node clustering
node_clustering = nx.clustering(G_undirected)
high_clustering = [(n, c) for n, c in node_clustering.items() if c > 0.5]
print(f"\nNodes with high clustering (>0.5): {len(high_clustering)}")

clustering_results = {
    'average_clustering': avg_clustering,
    'transitivity': transitivity,
    'high_clustering_count': len(high_clustering)
}

# ============================================================
# CONCEPT 8: POWER LAW TEST
# ============================================================
print("\n" + "=" * 70)
print("CONCEPT 8: POWER LAW DISTRIBUTION TEST")
print("=" * 70)

try:
    import powerlaw

    # Test on total degree distribution
    degrees = [d for d in total_degrees if d > 0]
    fit = powerlaw.Fit(degrees, discrete=True, verbose=False)

    # Compare to alternatives
    R_ln, p_ln = fit.distribution_compare('power_law', 'lognormal', normalized_ratio=True)
    R_exp, p_exp = fit.distribution_compare('power_law', 'exponential', normalized_ratio=True)

    print(f"\nPower Law Fit:")
    print(f"  Alpha (exponent): {fit.alpha:.3f}")
    print(f"  xmin: {fit.xmin}")
    print(f"  Sigma (std error): {fit.sigma:.3f}")

    print(f"\nComparison Tests:")
    print(f"  vs Lognormal: R={R_ln:.3f}, p={p_ln:.4f}")
    print(f"  vs Exponential: R={R_exp:.3f}, p={p_exp:.4f}")

    is_power_law = R_ln > 0 and R_exp > 0
    print(f"\nIs Power Law: {is_power_law}")
    print(f"  (R>0 means power law is better fit)")

    power_law_results = {
        'alpha': float(fit.alpha),
        'xmin': int(fit.xmin),
        'sigma': float(fit.sigma),
        'vs_lognormal': {'R': float(R_ln), 'p': float(p_ln)},
        'vs_exponential': {'R': float(R_exp), 'p': float(p_exp)},
        'is_power_law': is_power_law
    }

except ImportError:
    print("\nWARNING: powerlaw package not installed")
    print("Install with: pip install powerlaw")
    power_law_results = {'error': 'powerlaw package not installed'}

# ============================================================
# CONCEPT 9: SMALL WORLD TEST
# ============================================================
print("\n" + "=" * 70)
print("CONCEPT 9: SMALL WORLD TEST")
print("=" * 70)

# Work with largest connected component
largest_cc = max(nx.connected_components(G_undirected), key=len)
G_cc = G_undirected.subgraph(largest_cc).copy()
n_cc = G_cc.number_of_nodes()
m_cc = G_cc.number_of_edges()

print(f"\nUsing largest connected component: {n_cc:,} nodes, {m_cc:,} edges")

# Actual metrics
C = nx.average_clustering(G_cc)

# Sample for path length (full calculation too slow for large graphs)
if n_cc > 1000:
    print("Sampling for average path length (network too large for exact calculation)...")
    sample_nodes = list(G_cc.nodes())[:500]
    path_lengths = []
    for i, source in enumerate(sample_nodes[:100]):
        lengths = nx.single_source_shortest_path_length(G_cc, source)
        path_lengths.extend(lengths.values())
    L = np.mean(path_lengths)
    print(f"  (Sampled from {len(sample_nodes)} nodes)")
else:
    L = nx.average_shortest_path_length(G_cc)

print(f"\nActual Network:")
print(f"  Clustering Coefficient (C): {C:.4f}")
print(f"  Average Path Length (L): {L:.2f}")

# Generate equivalent random graph
p = 2 * m_cc / (n_cc * (n_cc - 1))
print(f"\nGenerating random graph with p={p:.6f}...")

# Use smaller sample for random graph comparison
sample_size = min(n_cc, 2000)
G_random = nx.erdos_renyi_graph(sample_size, p)

# Ensure connected
attempts = 0
while not nx.is_connected(G_random) and attempts < 10:
    G_random = nx.erdos_renyi_graph(sample_size, p * 1.5)
    attempts += 1

if nx.is_connected(G_random):
    C_random = nx.average_clustering(G_random)
    L_random = nx.average_shortest_path_length(G_random)

    print(f"\nRandom Graph (n={sample_size}):")
    print(f"  Clustering Coefficient (C_random): {C_random:.4f}")
    print(f"  Average Path Length (L_random): {L_random:.2f}")

    # Small world coefficient
    C_ratio = C / C_random if C_random > 0 else float('inf')
    L_ratio = L / L_random if L_random > 0 else float('inf')
    sigma = C_ratio / L_ratio if L_ratio > 0 else 0

    print(f"\nSmall World Analysis:")
    print(f"  C/C_random: {C_ratio:.2f} (should be >> 1)")
    print(f"  L/L_random: {L_ratio:.2f} (should be ~ 1)")
    print(f"  Sigma (σ): {sigma:.2f} (σ > 1 indicates small-world)")
    print(f"\n  Is Small World: {sigma > 1}")

    small_world_results = {
        'C': C,
        'L': L,
        'C_random': C_random,
        'L_random': L_random,
        'C_ratio': C_ratio,
        'L_ratio': L_ratio,
        'sigma': sigma,
        'is_small_world': sigma > 1
    }
else:
    print("\nCould not generate connected random graph for comparison")
    small_world_results = {'C': C, 'L': L, 'error': 'random graph not connected'}

# ============================================================
# CONCEPT 10: SHORTEST PATH / DIAMETER
# ============================================================
print("\n" + "=" * 70)
print("CONCEPT 10: SHORTEST PATH & DIAMETER")
print("=" * 70)

print(f"\nUsing largest connected component: {n_cc:,} nodes")

if n_cc > 5000:
    print("Network too large for exact diameter calculation")
    print("Using approximation...")

    # Approximate diameter by sampling
    sample = list(G_cc.nodes())[:100]
    max_path = 0
    for node in sample:
        lengths = nx.single_source_shortest_path_length(G_cc, node)
        if lengths:
            max_path = max(max_path, max(lengths.values()))

    print(f"  Approximate diameter (lower bound): {max_path}")
    path_results = {
        'diameter_approx': max_path,
        'avg_path_length': L,
        'note': 'Approximate due to network size'
    }
else:
    diameter = nx.diameter(G_cc)
    radius = nx.radius(G_cc)
    center = list(nx.center(G_cc))[:10]

    print(f"  Diameter: {diameter}")
    print(f"  Radius: {radius}")
    print(f"  Average Path Length: {L:.2f}")
    print(f"  Center nodes: {len(center)}")

    path_results = {
        'diameter': diameter,
        'radius': radius,
        'avg_path_length': L,
        'center_nodes': center
    }

# ============================================================
# CONCEPT 6: CENTRALITY MEASURES
# ============================================================
print("\n" + "=" * 70)
print("CONCEPT 6: CENTRALITY MEASURES")
print("=" * 70)

print("\nCalculating centrality measures...")

# Degree centrality
print("  Computing degree centrality...")
degree_centrality = nx.degree_centrality(G)

# For large graphs, use approximations
if n > 5000:
    print("  Computing betweenness centrality (sampled)...")
    betweenness_centrality = nx.betweenness_centrality(G, k=min(500, n))
else:
    print("  Computing betweenness centrality...")
    betweenness_centrality = nx.betweenness_centrality(G)

print("  Computing closeness centrality...")
closeness_centrality = nx.closeness_centrality(G)

print("  Computing eigenvector centrality...")
try:
    eigenvector_centrality = nx.eigenvector_centrality(G, max_iter=1000)
except:
    try:
        eigenvector_centrality = nx.eigenvector_centrality_numpy(G)
    except:
        eigenvector_centrality = {}
        print("    WARNING: Eigenvector centrality failed to converge")

# Top nodes for each centrality
def get_top_nodes(centrality_dict, G, n=10):
    sorted_nodes = sorted(centrality_dict.items(), key=lambda x: x[1], reverse=True)[:n]
    return [(G.nodes[node].get('location_name', node), score) for node, score in sorted_nodes]

print("\n--- Top 10 by Degree Centrality ---")
for name, score in get_top_nodes(degree_centrality, G):
    print(f"  {name}: {score:.4f}")

print("\n--- Top 10 by Betweenness Centrality ---")
for name, score in get_top_nodes(betweenness_centrality, G):
    print(f"  {name}: {score:.6f}")

print("\n--- Top 10 by Closeness Centrality ---")
for name, score in get_top_nodes(closeness_centrality, G):
    print(f"  {name}: {score:.4f}")

if eigenvector_centrality:
    print("\n--- Top 10 by Eigenvector Centrality ---")
    for name, score in get_top_nodes(eigenvector_centrality, G):
        print(f"  {name}: {score:.4f}")

centrality_results = {
    'degree': get_top_nodes(degree_centrality, G, 50),
    'betweenness': get_top_nodes(betweenness_centrality, G, 50),
    'closeness': get_top_nodes(closeness_centrality, G, 50),
    'eigenvector': get_top_nodes(eigenvector_centrality, G, 50) if eigenvector_centrality else []
}

# ============================================================
# SAVE RESULTS
# ============================================================
print("\n" + "=" * 70)
print("SAVING RESULTS")
print("=" * 70)

all_results = {
    'network_info': {
        'nodes': n,
        'edges': m,
        'directed': True
    },
    'connected_components': components_results,
    'density': density_results,
    'degree_distribution': degree_results,
    'clustering': clustering_results,
    'power_law': power_law_results,
    'small_world': small_world_results,
    'paths': path_results,
    'centrality': centrality_results
}

# Save as JSON
output_path = os.path.join(OUTPUT_DIR, 'phase2_topology_analysis.json')
with open(output_path, 'w') as f:
    json.dump(all_results, f, indent=2, default=str)
print(f"Saved results to: {output_path}")

# Save centrality scores as CSV for further analysis
centrality_df = pd.DataFrame({
    'placekey': list(degree_centrality.keys()),
    'location_name': [G.nodes[n].get('location_name', '') for n in degree_centrality.keys()],
    'brand_name': [G.nodes[n].get('brand_name', '') for n in degree_centrality.keys()],
    'county': [G.nodes[n].get('county', '') for n in degree_centrality.keys()],
    'degree_centrality': list(degree_centrality.values()),
    'betweenness_centrality': [betweenness_centrality.get(n, 0) for n in degree_centrality.keys()],
    'closeness_centrality': [closeness_centrality.get(n, 0) for n in degree_centrality.keys()],
    'eigenvector_centrality': [eigenvector_centrality.get(n, 0) for n in degree_centrality.keys()] if eigenvector_centrality else [0] * len(degree_centrality)
})

centrality_csv = os.path.join(OUTPUT_DIR, 'node_centrality_scores.csv')
centrality_df.to_csv(centrality_csv, index=False)
print(f"Saved centrality scores to: {centrality_csv}")

# ============================================================
# SUMMARY
# ============================================================
print("\n" + "=" * 70)
print("PHASE 2 SUMMARY")
print("=" * 70)

print(f"""
NETWORK OVERVIEW:
  Nodes: {n:,}
  Edges: {m:,}
  Density: {density:.8f}

CONNECTED COMPONENTS:
  Weakly Connected: {len(wccs)} (largest: {len(wccs_sorted[0]):,} nodes, {components_results['weakly_connected']['largest_pct']:.1f}%)
  Strongly Connected: {len(sccs)} (largest: {len(sccs_sorted[0]):,} nodes)

DEGREE DISTRIBUTION:
  In-degree: mean={np.mean(in_degrees):.1f}, max={max(in_degrees)}
  Out-degree: mean={np.mean(out_degrees):.1f}, max={max(out_degrees)}

CLUSTERING:
  Average Clustering: {avg_clustering:.4f}
  Transitivity: {transitivity:.4f}

SMALL WORLD:
  Sigma (σ): {small_world_results.get('sigma', 'N/A')}
  Is Small World: {small_world_results.get('is_small_world', 'N/A')}

PATH ANALYSIS:
  Average Path Length: {L:.2f}
""")

print("=" * 70)
print("PHASE 2 COMPLETE")
print("=" * 70)
