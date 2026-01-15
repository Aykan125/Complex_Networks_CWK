#!/usr/bin/env python3
"""
Generate null distribution histogram figure.
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

df_raw = pd.read_csv('outputs/data/null_ensemble_raw.csv')

threshold = 5
df_t = df_raw[df_raw['threshold'] == threshold]
null_values = df_t['global_clustering'].values
observed = 0.8231

null_mean = null_values.mean()
null_std = null_values.std()
z_score = (observed - null_mean) / null_std

fig, ax = plt.subplots(figsize=(8, 5))

n, bins, patches = ax.hist(null_values, bins=12, color='steelblue', alpha=0.7,
                            edgecolor='black', linewidth=0.5)

ax.axvline(x=observed, color='crimson', linestyle='--', linewidth=2.5,
           label=f'Observed (C = {observed:.4f})')
ax.axvline(x=null_mean, color='darkblue', linestyle='-', linewidth=1.5,
           label=f'Null mean (u = {null_mean:.4f})')
ax.axvspan(null_mean - null_std, null_mean + null_std, alpha=0.2, color='blue',
           label=f'+/-1s (s = {null_std:.4f})')

ax.set_xlabel('Global Clustering Coefficient', fontsize=12)
ax.set_ylabel('Frequency (out of 30 surrogates)', fontsize=12)
ax.set_title(f'Null Distribution at T={threshold}: Observed Value Falls {abs(z_score):.1f}s Below Mean', fontsize=11)

ax.annotate(f'Z = {z_score:.1f}', xy=(observed, max(n)*0.8),
            xytext=(observed - 0.006, max(n)*0.9), fontsize=11, color='crimson',
            fontweight='bold', arrowprops=dict(arrowstyle='->', color='crimson', lw=1.5))

ax.legend(loc='upper left', fontsize=9)
ax.set_xlim(observed - 0.003, null_values.max() + 0.003)
ax.grid(axis='y', alpha=0.3)

plt.tight_layout()
plt.savefig('outputs/figures/fig3_null_distribution_histogram.png', dpi=150, bbox_inches='tight')
plt.close()
