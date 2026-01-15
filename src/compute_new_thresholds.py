"""
Compute projection metrics for additional thresholds (T=7, T=13, T=15)
"""

import time
from pathlib import Path
import pandas as pd
import numpy as np

from analysis import (
    load_ratings, build_bipartite_graph, build_igraph_bipartite, compute_metrics_igraph
)


def compute_threshold_metrics(proj_base, T, verbose=True):
    if verbose: print(f"\nProcessing T={T}")

    g_T = proj_base.copy()
    g_T.delete_edges(np.where(np.array(g_T.es['weight']) < T)[0].tolist())
    g_T.delete_vertices(np.where(np.array(g_T.degree()) == 0)[0].tolist())

    if verbose: print(f"  {g_T.vcount():,} nodes, {g_T.ecount():,} edges")

    metrics = compute_metrics_igraph(g_T, verbose=verbose)
    metrics['threshold'] = T
    return metrics


def main():
    NEW_THRESHOLDS = [7, 13, 15]

    base_dir = Path(__file__).parent.parent
    data_dir = base_dir / 'data'
    data_output_dir = base_dir / 'outputs' / 'data'

    print(f"\nComputing metrics for T={NEW_THRESHOLDS}")

    ratings_df = load_ratings(data_dir / 'ratings.dat')
    B = build_bipartite_graph(ratings_df)
    g_bipartite, _, _ = build_igraph_bipartite(B)

    proj_base = g_bipartite.bipartite_projection(which=0, multiplicity=True)
    print(f"Base projection: {proj_base.vcount():,} nodes, {proj_base.ecount():,} edges")

    new_metrics = [compute_threshold_metrics(proj_base, T) for T in NEW_THRESHOLDS]

    existing_path = data_output_dir / 'projection_metrics.csv'
    if existing_path.exists():
        existing_df = pd.read_csv(existing_path)
        existing_df = existing_df[~existing_df['threshold'].isin(NEW_THRESHOLDS)]
        combined_df = pd.concat([existing_df, pd.DataFrame(new_metrics)], ignore_index=True)
        combined_df = combined_df.sort_values('threshold').reset_index(drop=True)
        combined_df.to_csv(existing_path, index=False)
        print(f"\nUpdated: {existing_path}")

    return new_metrics


if __name__ == '__main__':
    main()
