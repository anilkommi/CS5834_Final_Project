"""
Build Cross-Shopping Network as NetworkX Graph and save as GraphML
Creates a directed graph from the pre-computed edge list

Usage: python build_network_graphml.py
"""

import pandas as pd
import networkx as nx
import os

# ============================================================
# LOAD DATA
# ============================================================
print("=" * 60)
print("Building Cross-Shopping Network Graph")
print("=" * 60)

DATA_DIR = 'data'

# Load edges
print("\nLoading edges...")
edges_path = os.path.join(DATA_DIR, 'network_edges.parquet')
if os.path.exists(edges_path):
    edges_df = pd.read_parquet(edges_path)
else:
    edges_df = pd.read_csv(os.path.join(DATA_DIR, 'network_edges.csv'))
print(f"Loaded {len(edges_df):,} edges")

# Load node attributes
print("\nLoading node attributes...")
nodes_path = os.path.join(DATA_DIR, 'final_location_data.parquet')
if os.path.exists(nodes_path):
    nodes_df = pd.read_parquet(nodes_path)
else:
    nodes_df = pd.read_csv(os.path.join(DATA_DIR, 'final_location_data.csv'))
print(f"Loaded {len(nodes_df):,} nodes")

# ============================================================
# BUILD GRAPHS BY NETWORK TYPE
# ============================================================

network_types = edges_df['network_type'].unique()
print(f"\nNetwork types: {list(network_types)}")

graphs = {}

for net_type in network_types:
    print(f"\n--- Building {net_type} network ---")

    # Filter edges for this network type
    type_edges = edges_df[edges_df['network_type'] == net_type]

    # Create directed graph
    G = nx.DiGraph()

    # Add nodes with attributes
    node_placekeys = set(type_edges['source_placekey'].tolist() +
                         type_edges['target_placekey'].tolist())

    for pk in node_placekeys:
        node_data = nodes_df[nodes_df['PLACEKEY'] == pk]
        if len(node_data) > 0:
            row = node_data.iloc[0]
            G.add_node(pk,
                       latitude=float(row['LATITUDE']) if pd.notna(row['LATITUDE']) else 0.0,
                       longitude=float(row['LONGITUDE']) if pd.notna(row['LONGITUDE']) else 0.0,
                       location_name=str(row['LOCATION_NAME']) if pd.notna(row['LOCATION_NAME']) else '',
                       brand_name=str(row['BRAND_NAME']) if pd.notna(row['BRAND_NAME']) else '',
                       top_category=str(row['TOP_CATEGORY']) if pd.notna(row['TOP_CATEGORY']) else '',
                       sub_category=str(row['SUB_CATEGORY']) if pd.notna(row['SUB_CATEGORY']) else '',
                       city=str(row['CITY']) if pd.notna(row['CITY']) else '',
                       county=str(row['county_name']) if pd.notna(row['county_name']) else '')
        else:
            G.add_node(pk)

    # Add edges with weights
    for _, edge in type_edges.iterrows():
        G.add_edge(
            edge['source_placekey'],
            edge['target_placekey'],
            weight=int(edge['weight'])
        )

    print(f"  Nodes: {G.number_of_nodes():,}")
    print(f"  Edges: {G.number_of_edges():,}")

    graphs[net_type] = G

# ============================================================
# SAVE GRAPHS AS GRAPHML
# ============================================================
print("\n" + "=" * 60)
print("Saving networks as GraphML...")
print("=" * 60)

for net_type, G in graphs.items():
    filename = f"cross_shopping_network_{net_type}.graphml"
    filepath = os.path.join(DATA_DIR, filename)
    nx.write_graphml(G, filepath)
    print(f"Saved: {filepath}")

# Also save combined "all" network separately for easy access
if 'all' in graphs:
    main_path = os.path.join(DATA_DIR, 'cross_shopping_network.graphml')
    nx.write_graphml(graphs['all'], main_path)
    print(f"Saved main network: {main_path}")

# ============================================================
# BASIC NETWORK STATISTICS
# ============================================================
print("\n" + "=" * 60)
print("NETWORK STATISTICS")
print("=" * 60)

for net_type, G in graphs.items():
    print(f"\n--- {net_type} ---")
    print(f"  Nodes: {G.number_of_nodes():,}")
    print(f"  Edges: {G.number_of_edges():,}")
    print(f"  Density: {nx.density(G):.6f}")

    # Degree statistics
    in_degrees = [d for n, d in G.in_degree()]
    out_degrees = [d for n, d in G.out_degree()]

    print(f"  Avg in-degree: {sum(in_degrees)/len(in_degrees):.2f}")
    print(f"  Avg out-degree: {sum(out_degrees)/len(out_degrees):.2f}")
    print(f"  Max in-degree: {max(in_degrees)}")
    print(f"  Max out-degree: {max(out_degrees)}")

    # Weakly connected components
    if G.number_of_nodes() > 0:
        wcc = list(nx.weakly_connected_components(G))
        largest_wcc = max(wcc, key=len)
        print(f"  Weakly connected components: {len(wcc)}")
        print(f"  Largest component size: {len(largest_wcc):,} ({len(largest_wcc)/G.number_of_nodes()*100:.1f}%)")

print("\n" + "=" * 60)
print("PHASE 1 COMPLETE - Networks saved as GraphML")
print("=" * 60)
