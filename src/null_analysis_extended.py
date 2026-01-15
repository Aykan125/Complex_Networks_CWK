"""
Null model analysis for additional thresholds (T=3, T=7, T=13, T=15)
"""

import time
from pathlib import Path
import pandas as pd
import numpy as np

from analysis import (
    load_ratings, build_bipartite_graph, build_igraph_bipartite,
    generate_null_bipartite, verify_null_graph, analyze_null_surrogate, aggregate_null_results
)


def run_null_ensemble_extended(g_bipartite, thresholds, n_surrogates=30, seed=42, verbose=True):
    import random

    base_dir = Path(__file__).parent.parent
    data_output_dir = base_dir / 'outputs' / 'data'
    data_output_dir.mkdir(parents=True, exist_ok=True)

    random.seed(seed)
    all_results = []
    total_start = time.time()

    if verbose: print(f"\nNull Model Ensemble: {n_surrogates} surrogates, T={thresholds}")

    for i in range(n_surrogates):
        if verbose: print(f"\nSurrogate {i+1}/{n_surrogates}")

        g_null = generate_null_bipartite(g_bipartite, n_swaps_factor=10, seed=seed+i)
        if i == 0: verify_null_graph(g_bipartite, g_null, verbose=verbose)

        metrics = analyze_null_surrogate(g_null, thresholds=thresholds, verbose=verbose)
        for T, m in metrics.items():
            all_results.append({'surrogate_id': i, 'threshold': T, **m})

        df_temp = pd.DataFrame(all_results)
        df_temp.to_csv(data_output_dir / 'null_ensemble_extended_partial.csv', index=False)

        elapsed = time.time() - total_start
        remaining = (elapsed / (i + 1)) * (n_surrogates - i - 1)
        if verbose: print(f"  Elapsed: {elapsed/60:.1f}min | Remaining: {remaining/60:.1f}min")

    df = pd.DataFrame(all_results)
    df.to_csv(data_output_dir / 'null_ensemble_extended.csv', index=False)

    partial_path = data_output_dir / 'null_ensemble_extended_partial.csv'
    if partial_path.exists(): partial_path.unlink()

    if verbose: print(f"\nTotal time: {(time.time()-total_start)/60:.1f} minutes")
    return df


def main():
    NEW_THRESHOLDS = [3, 7, 13, 15]

    base_dir = Path(__file__).parent.parent
    data_dir = base_dir / 'data'
    data_output_dir = base_dir / 'outputs' / 'data'

    print(f"\nNull Model Analysis: T={NEW_THRESHOLDS}")

    ratings_df = load_ratings(data_dir / 'ratings.dat')
    B = build_bipartite_graph(ratings_df)
    g_bipartite, _, _ = build_igraph_bipartite(B)

    print(f"Bipartite graph: {g_bipartite.vcount():,} nodes, {g_bipartite.ecount():,} edges")

    null_df = run_null_ensemble_extended(g_bipartite, NEW_THRESHOLDS, n_surrogates=30, seed=42)
    null_summary_new = aggregate_null_results(null_df)

    existing_summary_path = data_output_dir / 'null_ensemble_summary.csv'
    if existing_summary_path.exists():
        null_summary_old = pd.read_csv(existing_summary_path)
        null_summary_old = null_summary_old[~null_summary_old['threshold'].isin(NEW_THRESHOLDS)]
        null_summary_combined = pd.concat([null_summary_old, null_summary_new], ignore_index=True)
        null_summary_combined = null_summary_combined.sort_values('threshold').reset_index(drop=True)
        null_summary_combined.to_csv(data_output_dir / 'null_ensemble_summary_combined.csv', index=False)

    # Generate statistical comparison
    real_metrics_path = data_output_dir / 'projection_metrics.csv'
    if real_metrics_path.exists() and existing_summary_path.exists():
        real_df = pd.read_csv(real_metrics_path)
        comparison_rows = []

        for _, null_row in null_summary_combined.iterrows():
            T = int(null_row['threshold'])
            real_row = real_df[real_df['threshold'] == T]
            if len(real_row) == 0: continue

            real_c = real_row['global_clustering'].values[0]
            null_mean, null_std = null_row['global_clustering_mean'], null_row['global_clustering_std']

            comparison_rows.append({
                'threshold': T, 'real_clustering': real_c,
                'null_mean': null_mean, 'null_std': null_std,
                'excess_pct': ((real_c - null_mean) / null_mean) * 100,
                'z_score': (real_c - null_mean) / null_std,
                'significant': abs((real_c - null_mean) / null_std) > 1.96
            })

        comparison_df = pd.DataFrame(comparison_rows).sort_values('threshold')
        comparison_df.to_csv(data_output_dir / 'statistical_comparison.csv', index=False)

    return null_df, null_summary_new


if __name__ == '__main__':
    main()
