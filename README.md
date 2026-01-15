# Clustering in Bipartite Projections

Analysis code for COMP0123 Complex Networks coursework: investigating whether clustering in user-user projections of a movie-rating network can be explained by degree heterogeneity alone.

## Research Questions

1. To what extent is the high clustering coefficient observed in user-user projections explained by degree heterogeneity alone?
2. How does the difference between observed clustering and null-model expectations vary with edge-weight threshold?

## Repository Structure

```
├── src/
│   ├── analysis.py                  # Main analysis: data loading, projection, metrics
│   ├── compute_new_thresholds.py    # Compute metrics for additional thresholds
│   ├── null_analysis_extended.py    # BiCM null model ensemble generation
│   ├── visualize.py                 # Visualization functions
│   ├── generate_hook_figure.py      # Figure 1: bipartite → projection schematic
│   └── generate_null_histogram.py   # Figure 4: null distribution histogram
├── data/
│   ├── ratings.dat                  # MovieLens 1M ratings
│   ├── movies.dat                   # Movie metadata
│   └── users.dat                    # User metadata
├── outputs/
│   ├── figures/                     # Generated figures (PNG)
│   └── data/                        # Output CSVs (metrics, null ensemble results)
└── README.md
```

## Dataset

MovieLens 1M dataset (Harper & Konstan, 2015):
- 6,040 users
- 3,706 movies
- 1,000,209 ratings

## Requirements

- Python 3.10+
- igraph 0.10+
- NumPy 1.24+
- Pandas 2.0+
- Matplotlib 3.7+

## Usage

```bash
# Run main analysis (builds bipartite graph, creates projections, computes metrics)
python src/analysis.py

# Generate null model ensemble
python src/null_analysis_extended.py

# Generate figures
python src/generate_hook_figure.py
python src/generate_null_histogram.py
```

## Key Findings

- Observed clustering is **lower** than BiCM null model predictions (1.5-2% deficit)
- This deficit is consistent across all six thresholds examined (T=3 to T=15)
- Degree heterogeneity explains ~98% of observed clustering

## References

Harper, F. M. and Konstan, J. A. (2015). The MovieLens Datasets: History and Context. *ACM Transactions on Interactive Intelligent Systems*, 5(4), 19:1-19:19.

Saracco, F., et al. (2017). Inferring monopartite projections of bipartite networks: An entropy-based approach. *New Journal of Physics*, 19(5), 053022.
