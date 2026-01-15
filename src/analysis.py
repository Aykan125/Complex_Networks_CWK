"""
Bipartite Projection Analysis for MovieLens 1M
"""

import networkx as nx
from networkx.algorithms import bipartite
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from collections import Counter
from pathlib import Path
import igraph as ig
import time
import random


def load_ratings(filepath):
    return pd.read_csv(
        filepath, sep='::', engine='python',
        names=['user_id', 'movie_id', 'rating', 'timestamp'],
        dtype={'user_id': int, 'movie_id': int, 'rating': float, 'timestamp': int}
    )


def build_bipartite_graph(ratings_df):
    G = nx.Graph()
    users = ratings_df['user_id'].unique()
    movies = ratings_df['movie_id'].unique()

    G.add_nodes_from([(f'u_{uid}', {'bipartite': 0}) for uid in users])
    G.add_nodes_from([(f'm_{mid}', {'bipartite': 1}) for mid in movies])
    G.add_edges_from([(f'u_{row.user_id}', f'm_{row.movie_id}') for row in ratings_df.itertuples()])

    return G


def get_node_sets(G):
    user_nodes = {n for n, d in G.nodes(data=True) if d['bipartite'] == 0}
    movie_nodes = {n for n, d in G.nodes(data=True) if d['bipartite'] == 1}
    return user_nodes, movie_nodes


def compute_bipartite_stats(G):
    user_nodes, movie_nodes = get_node_sets(G)
    n_users, n_movies = len(user_nodes), len(movie_nodes)
    n_edges = G.number_of_edges()

    user_degrees = [G.degree(n) for n in user_nodes]
    movie_degrees = [G.degree(n) for n in movie_nodes]

    return {
        'n_users': n_users, 'n_movies': n_movies, 'n_edges': n_edges,
        'density': n_edges / (n_users * n_movies),
        'mean_user_degree': np.mean(user_degrees),
        'mean_movie_degree': np.mean(movie_degrees),
        'max_user_degree': max(user_degrees), 'max_movie_degree': max(movie_degrees),
        'min_user_degree': min(user_degrees), 'min_movie_degree': min(movie_degrees),
        'is_bipartite': bipartite.is_bipartite(G),
        'n_selfloops': nx.number_of_selfloops(G),
        'is_connected': nx.is_connected(G),
    }


def print_stats(stats):
    print("\n" + "=" * 45)
    print("        Bipartite Network Statistics")
    print("=" * 45)
    print(f"Users (|U|):           {stats['n_users']:,}")
    print(f"Movies (|V|):          {stats['n_movies']:,}")
    print(f"Edges (|E|):           {stats['n_edges']:,}")
    print(f"Bipartite density:     {stats['density']:.2%}")
    print("-" * 45)
    print(f"Mean user degree:      {stats['mean_user_degree']:.1f}")
    print(f"Mean movie degree:     {stats['mean_movie_degree']:.1f}")
    print(f"Max user degree:       {stats['max_user_degree']:,}")
    print(f"Max movie degree:      {stats['max_movie_degree']:,}")
    print("-" * 45)
    print(f"Is bipartite:          {stats['is_bipartite']}")
    print(f"Is connected:          {stats['is_connected']}")
    print("=" * 45 + "\n")


def export_bipartite_degrees(G, output_dir):
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    user_nodes, movie_nodes = get_node_sets(G)

    user_data = [(n, G.degree(n)) for n in sorted(user_nodes)]
    pd.DataFrame(user_data, columns=['node_id', 'degree']).to_csv(output_dir / 'bipartite_user_degrees.csv', index=False)

    movie_data = [(n, G.degree(n)) for n in sorted(movie_nodes)]
    pd.DataFrame(movie_data, columns=['node_id', 'degree']).to_csv(output_dir / 'bipartite_movie_degrees.csv', index=False)

    user_freq = pd.DataFrame(sorted(Counter([d for _, d in user_data]).items()), columns=['degree', 'count'])
    user_freq.to_csv(output_dir / 'bipartite_user_degree_freq.csv', index=False)

    movie_freq = pd.DataFrame(sorted(Counter([d for _, d in movie_data]).items()), columns=['degree', 'count'])
    movie_freq.to_csv(output_dir / 'bipartite_movie_degree_freq.csv', index=False)


def plot_degree_distributions(G, output_dir):
    output_dir = Path(output_dir)
    user_nodes, movie_nodes = get_node_sets(G)

    for nodes, color, label, filename in [
        (user_nodes, 'blue', 'User', 'fig1a_user_degree_dist.png'),
        (movie_nodes, 'orange', 'Movie', 'fig1b_movie_degree_dist.png')
    ]:
        degrees = [G.degree(n) for n in nodes]
        deg_counts = Counter(degrees)

        fig, ax = plt.subplots(figsize=(8, 6))
        ax.scatter(sorted(deg_counts.keys()), [deg_counts[d] for d in sorted(deg_counts.keys())],
                   alpha=0.6, s=20, edgecolors='none', color=color)
        ax.set_xscale('log')
        ax.set_yscale('log')
        ax.set_xlabel('Degree k', fontsize=12)
        ax.set_ylabel('Count', fontsize=12)
        ax.set_title(f'{label} Degree Distribution', fontsize=14)
        ax.grid(True, alpha=0.3)
        plt.tight_layout()
        fig.savefig(output_dir / filename, dpi=150)
        plt.close(fig)


def build_igraph_bipartite(B):
    user_nodes, movie_nodes = get_node_sets(B)
    user_list, movie_list = sorted(user_nodes), sorted(movie_nodes)

    user_to_idx = {u: i for i, u in enumerate(user_list)}
    movie_to_idx = {m: i + len(user_list) for i, m in enumerate(movie_list)}

    edges = []
    for u, m in B.edges():
        if u in user_to_idx:
            edges.append((user_to_idx[u], movie_to_idx[m]))
        else:
            edges.append((user_to_idx[m], movie_to_idx[u]))

    g = ig.Graph(n=len(user_list) + len(movie_list), edges=edges)
    g.vs['type'] = [False] * len(user_list) + [True] * len(movie_list)
    g.vs['name'] = user_list + movie_list
    return g, user_list, movie_list


def compute_metrics_igraph(g, verbose=True):
    n_nodes, n_edges = g.vcount(), g.ecount()
    if n_nodes == 0:
        return {'n_nodes': 0, 'n_edges': 0, 'density': 0, 'global_clustering': 0,
                'avg_local_clustering': 0, 'assortativity': None, 'avg_path_length': None,
                'n_components': 0, 'giant_component_size': 0}

    density = g.density()
    if verbose: print(f"    [1/5] Density: {density:.4f}")

    if verbose: print(f"    [2/5] Computing global clustering...", end=" ", flush=True)
    t0 = time.time()
    global_clustering = g.transitivity_undirected()
    if verbose: print(f"done ({time.time()-t0:.1f}s)")

    if verbose: print(f"    [3/5] Computing avg local clustering...", end=" ", flush=True)
    t0 = time.time()
    if density > 0.3 and n_nodes > 3000:
        random.seed(42)
        sample_nodes = random.sample(range(n_nodes), min(1000, n_nodes))
        local_cc = g.transitivity_local_undirected(vertices=sample_nodes, mode='zero')
        avg_local_clustering = np.mean([c for c in local_cc if c is not None])
    else:
        avg_local_clustering = g.transitivity_avglocal_undirected(mode='zero')
    if verbose: print(f"done ({time.time()-t0:.1f}s)")

    if verbose: print(f"    [4/5] Computing assortativity...", end=" ", flush=True)
    t0 = time.time()
    try:
        assortativity = g.assortativity_degree(directed=False)
    except:
        assortativity = None
    if verbose: print(f"done ({time.time()-t0:.1f}s)")

    components = g.connected_components()
    n_components = len(components)
    giant_component_size = max(len(c) for c in components)

    if verbose: print(f"    [5/5] Computing avg path length...", end=" ", flush=True)
    t0 = time.time()
    n_samples = 50 if density > 0.5 else (100 if density > 0.2 else 200)
    random.seed(42)

    if n_components == 1 and n_nodes > 1000:
        sample_sources = random.sample(range(n_nodes), min(n_samples, n_nodes))
        all_distances = g.distances(source=sample_sources)
        path_lengths = [d for row in all_distances for d in row if 0 < d < float('inf')]
        avg_path_length = np.mean(path_lengths) if path_lengths else float('inf')
    elif n_components == 1:
        avg_path_length = g.average_path_length()
    else:
        gc = g.subgraph(max(components, key=len))
        avg_path_length = gc.average_path_length() if gc.vcount() <= 1000 else np.mean(
            [d for row in gc.distances(source=random.sample(range(gc.vcount()), min(n_samples, gc.vcount())))
             for d in row if 0 < d < float('inf')])
    if verbose: print(f"done ({time.time()-t0:.1f}s)")

    return {
        'n_nodes': n_nodes, 'n_edges': n_edges, 'density': density,
        'global_clustering': global_clustering, 'avg_local_clustering': avg_local_clustering,
        'assortativity': assortativity, 'avg_path_length': avg_path_length,
        'n_components': n_components, 'giant_component_size': giant_component_size
    }


def analyze_all_thresholds(B, thresholds=[1, 2, 3, 5, 10], verbose=True):
    total_start = time.time()

    if verbose: print("\n[STEP 1/3] Converting to igraph format...", end=" ", flush=True)
    t0 = time.time()
    g_bipartite, user_list, movie_list = build_igraph_bipartite(B)
    if verbose: print(f"done ({time.time()-t0:.1f}s)")

    if verbose: print("\n[STEP 2/3] Projecting to user-user network...")
    t0 = time.time()
    proj_base = g_bipartite.bipartite_projection(which=0, multiplicity=True)
    if verbose: print(f"  Projection complete in {time.time()-t0:.1f}s")

    if verbose: print(f"\n[STEP 3/3] Analyzing {len(thresholds)} thresholds...")

    results, graphs = [], {}
    for i, T in enumerate(thresholds):
        if verbose: print(f"\nThreshold T={T} ({i+1}/{len(thresholds)})")

        if T == 1:
            g_T = proj_base.copy()
        else:
            g_T = proj_base.copy()
            weights = np.array(g_T.es['weight'])
            g_T.delete_edges(np.where(weights < T)[0].tolist())
            g_T.delete_vertices(np.where(np.array(g_T.degree()) == 0)[0].tolist())

        graphs[T] = g_T
        metrics = compute_metrics_igraph(g_T, verbose=verbose)
        metrics['threshold'] = T
        results.append(metrics)

    df = pd.DataFrame(results)[['threshold', 'n_nodes', 'n_edges', 'density', 'global_clustering',
                                 'avg_local_clustering', 'assortativity', 'avg_path_length',
                                 'n_components', 'giant_component_size']]

    if verbose: print(f"\nTotal time: {time.time()-total_start:.1f}s")
    return df, graphs


def export_projection_degrees(graphs, output_dir):
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    for T, g in graphs.items():
        if g.vcount() == 0: continue
        names = g.vs['name'] if 'name' in g.vs.attributes() else list(range(g.vcount()))
        degrees = g.degree()

        pd.DataFrame({'node_id': names, 'degree': degrees}).to_csv(
            output_dir / f'projection_degrees_T{T}.csv', index=False)
        pd.DataFrame(sorted(Counter(degrees).items()), columns=['degree', 'count']).to_csv(
            output_dir / f'projection_degree_freq_T{T}.csv', index=False)


def plot_projection_degree_dist(g, T, output_dir):
    output_dir = Path(output_dir)
    degrees = g.degree()
    if not degrees: return

    deg_counts = Counter(degrees)
    fig, ax = plt.subplots(figsize=(8, 6))
    ax.scatter(sorted(deg_counts.keys()), [deg_counts[d] for d in sorted(deg_counts.keys())],
               alpha=0.6, s=20, edgecolors='none', color='green')
    ax.set_xscale('log')
    ax.set_yscale('log')
    ax.set_xlabel('Degree k', fontsize=12)
    ax.set_ylabel('Count', fontsize=12)
    ax.set_title(f'User-User Projection Degree Distribution (T={T})', fontsize=14)
    ax.grid(True, alpha=0.3)
    plt.tight_layout()
    fig.savefig(output_dir / f'fig2_projection_degree_T{T}.png', dpi=150)
    plt.close(fig)


def generate_null_bipartite(g_bipartite, n_swaps_factor=10, seed=None):
    if seed is not None: random.seed(seed)

    types = g_bipartite.vs['type']
    n_attempts = n_swaps_factor * g_bipartite.ecount()

    edge_list, adj_set = [], set()
    for e in g_bipartite.es:
        u, m = e.tuple
        if types[u]: u, m = m, u
        edge_list.append((u, m))
        adj_set.add((u, m))

    for _ in range(n_attempts):
        if len(edge_list) < 2: break
        i1, i2 = random.sample(range(len(edge_list)), 2)
        u1, m1 = edge_list[i1]
        u2, m2 = edge_list[i2]

        if u1 == u2 or m1 == m2: continue
        if (u1, m2) in adj_set or (u2, m1) in adj_set: continue

        adj_set.remove((u1, m1))
        adj_set.remove((u2, m2))
        adj_set.add((u1, m2))
        adj_set.add((u2, m1))
        edge_list[i1] = (u1, m2)
        edge_list[i2] = (u2, m1)

    g_new = ig.Graph(n=g_bipartite.vcount(), edges=edge_list)
    g_new.vs['type'] = types
    g_new.vs['name'] = g_bipartite.vs['name']
    return g_new


def verify_null_graph(g_original, g_null, verbose=True):
    user_mask = [not v['type'] for v in g_original.vs]
    movie_mask = [v['type'] for v in g_original.vs]

    orig_user_deg = sorted([g_original.degree(i) for i, is_user in enumerate(user_mask) if is_user])
    orig_movie_deg = sorted([g_original.degree(i) for i, is_movie in enumerate(movie_mask) if is_movie])
    null_user_deg = sorted([g_null.degree(i) for i, is_user in enumerate(user_mask) if is_user])
    null_movie_deg = sorted([g_null.degree(i) for i, is_movie in enumerate(movie_mask) if is_movie])

    all_pass = (orig_user_deg == null_user_deg and orig_movie_deg == null_movie_deg and
                g_original.ecount() == g_null.ecount())

    if verbose:
        print(f"  Verification: edges={g_null.ecount()}, user_deg={'MATCH' if orig_user_deg == null_user_deg else 'MISMATCH'}")
    return all_pass


def analyze_null_surrogate(g_null_bipartite, thresholds=[5, 10], verbose=False):
    proj_base = g_null_bipartite.bipartite_projection(which=0, multiplicity=True)
    results = {}

    for T in thresholds:
        if T == 1:
            g_T = proj_base.copy()
        else:
            g_T = proj_base.copy()
            g_T.delete_edges(np.where(np.array(g_T.es['weight']) < T)[0].tolist())
            g_T.delete_vertices(np.where(np.array(g_T.degree()) == 0)[0].tolist())

        results[T] = {
            'n_nodes': g_T.vcount(), 'n_edges': g_T.ecount(),
            'density': g_T.density() if g_T.vcount() > 1 else 0,
            'global_clustering': g_T.transitivity_undirected() if g_T.vcount() > 2 else 0,
            'n_components': len(g_T.connected_components())
        }
        if verbose: print(f"    T={T}: C={results[T]['global_clustering']:.4f}")

    return results


def run_null_ensemble(g_bipartite, n_surrogates=30, thresholds=[5, 10], seed=42, verbose=True):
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

    df = pd.DataFrame(all_results)
    df.to_csv(data_output_dir / 'null_ensemble_raw.csv', index=False)

    if verbose: print(f"\nTotal time: {(time.time()-total_start)/60:.1f} minutes")
    return df


def aggregate_null_results(null_df):
    agg = null_df.groupby('threshold').agg({
        'n_nodes': ['mean', 'std'], 'n_edges': ['mean', 'std'],
        'density': ['mean', 'std'], 'global_clustering': ['mean', 'std'],
        'n_components': ['mean', 'std']
    })
    agg.columns = ['_'.join(col) for col in agg.columns]
    agg = agg.reset_index()
    agg['n_surrogates'] = null_df.groupby('threshold').size().values
    return agg


def main():
    base_dir = Path(__file__).parent.parent
    data_dir = base_dir / 'Data'
    output_dir = base_dir / 'outputs' / 'figures'
    output_dir.mkdir(parents=True, exist_ok=True)

    print("\nPhase 1: Loading data and building bipartite graph...")
    ratings_df = load_ratings(data_dir / 'ratings.dat')
    G = build_bipartite_graph(ratings_df)

    stats = compute_bipartite_stats(G)
    print_stats(stats)
    plot_degree_distributions(G, output_dir)

    print("\nPhase 1 complete!")
    return G, ratings_df, stats


def main_phase2(B=None):
    base_dir = Path(__file__).parent.parent
    data_dir = base_dir / 'Data'
    output_dir = base_dir / 'outputs' / 'figures'
    data_output_dir = base_dir / 'outputs' / 'data'
    output_dir.mkdir(parents=True, exist_ok=True)
    data_output_dir.mkdir(parents=True, exist_ok=True)

    print("\nPhase 2: User-User Projection Analysis")

    if B is None:
        ratings_df = load_ratings(data_dir / 'ratings.dat')
        B = build_bipartite_graph(ratings_df)

    df, graphs = analyze_all_thresholds(B, [1, 2, 3, 5, 10], verbose=True)
    df.to_csv(data_output_dir / 'projection_metrics.csv', index=False)

    for T, g_T in graphs.items():
        plot_projection_degree_dist(g_T, T, output_dir)

    print("\nPhase 2 complete!")
    return df, graphs


def main_phase3(g_bipartite=None, n_surrogates=30, thresholds=[5, 10]):
    base_dir = Path(__file__).parent.parent
    data_dir = base_dir / 'Data'
    data_output_dir = base_dir / 'outputs' / 'data'

    print("\nPhase 3: Null Model Analysis")

    if g_bipartite is None:
        ratings_df = load_ratings(data_dir / 'ratings.dat')
        B = build_bipartite_graph(ratings_df)
        g_bipartite, _, _ = build_igraph_bipartite(B)

    null_df = run_null_ensemble(g_bipartite, n_surrogates, thresholds, seed=42, verbose=True)
    null_summary = aggregate_null_results(null_df)
    null_summary.to_csv(data_output_dir / 'null_ensemble_summary.csv', index=False)

    print("\nPhase 3 complete!")
    return null_df, null_summary


if __name__ == '__main__':
    G, ratings_df, stats = main()
