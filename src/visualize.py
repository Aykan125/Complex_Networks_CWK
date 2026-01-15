"""
Generate figures for the report.
"""

import pandas as pd
import matplotlib.pyplot as plt
from pathlib import Path


def plot_clustering_vs_threshold(projection_df, null_df, output_path):
    fig, ax = plt.subplots(figsize=(8, 6))

    ax.plot(projection_df['threshold'], projection_df['global_clustering'],
            'b-o', label='Observed', markersize=8, linewidth=2)

    ax.errorbar(null_df['threshold'], null_df['global_clustering_mean'],
                yerr=null_df['global_clustering_std'], fmt='rs',
                label='BiCM Null (mean +/- std)', markersize=10, capsize=5,
                capthick=2, elinewidth=2)

    ax.set_xlabel('Edge-Weight Threshold T', fontsize=12)
    ax.set_ylabel('Global Clustering Coefficient', fontsize=12)
    ax.set_title('Clustering Coefficient vs Threshold', fontsize=14)
    ax.legend(fontsize=11)
    ax.grid(True, alpha=0.3)
    ax.set_xticks(projection_df['threshold'])

    plt.tight_layout()
    fig.savefig(output_path, dpi=150)
    plt.close()


def plot_excess_clustering(comparison_df, output_path):
    fig, ax = plt.subplots(figsize=(6, 5))

    colors = ['#d62728' if x < 0 else '#2ca02c' for x in comparison_df['excess_pct']]
    bars = ax.bar(comparison_df['threshold'].astype(str), comparison_df['excess_pct'],
                  color=colors, edgecolor='black', linewidth=1)

    ax.axhline(y=0, color='k', linestyle='-', linewidth=0.8)

    for bar, val in zip(bars, comparison_df['excess_pct']):
        height = bar.get_height()
        ax.annotate(f'{val:.2f}%', xy=(bar.get_x() + bar.get_width() / 2, height),
                    xytext=(0, -12 if height < 0 else 3), textcoords="offset points",
                    ha='center', va='top' if height < 0 else 'bottom',
                    fontsize=11, fontweight='bold')

    ax.set_xlabel('Threshold T', fontsize=12)
    ax.set_ylabel('Excess Clustering (%)', fontsize=12)
    ax.set_title('Excess Clustering Relative to Null Model', fontsize=14)
    ax.grid(True, alpha=0.3, axis='y')
    ax.set_ylim(min(comparison_df['excess_pct']) * 1.3, max(0.5, max(comparison_df['excess_pct']) * 1.3))

    plt.tight_layout()
    fig.savefig(output_path, dpi=150)
    plt.close()


def main():
    base_dir = Path(__file__).parent.parent
    data_dir = base_dir / 'outputs' / 'data'
    fig_dir = base_dir / 'outputs' / 'figures'

    print("\nGenerating figures...")

    projection_df = pd.read_csv(data_dir / 'projection_metrics.csv')

    combined_null_path = data_dir / 'null_ensemble_summary_combined.csv'
    null_df = pd.read_csv(combined_null_path if combined_null_path.exists()
                          else data_dir / 'null_ensemble_summary.csv')

    comparison_df = pd.read_csv(data_dir / 'statistical_comparison.csv')

    plot_clustering_vs_threshold(projection_df, null_df, fig_dir / 'fig2_clustering_vs_threshold.png')
    plot_excess_clustering(comparison_df, fig_dir / 'fig4_excess_clustering.png')

    print("Done!")


if __name__ == '__main__':
    main()
