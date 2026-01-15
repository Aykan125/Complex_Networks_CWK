#!/usr/bin/env python3
"""
Generate bipartite to projection schematic figure.
"""

import matplotlib.pyplot as plt
import matplotlib.patches as mpatches

fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 5))

# Left panel: Bipartite network
users = {'Alice': (0.2, 0.8), 'Bob': (0.2, 0.5), 'Carol': (0.2, 0.2)}
movies = {'M1': (0.8, 0.85), 'M2': (0.8, 0.6), 'M3': (0.8, 0.35), 'M4': (0.8, 0.1)}

bipartite_edges = [
    ('Alice', 'M1'), ('Alice', 'M2'),
    ('Bob', 'M1'), ('Bob', 'M2'), ('Bob', 'M3'),
    ('Carol', 'M2'), ('Carol', 'M3'), ('Carol', 'M4'),
]

for user, movie in bipartite_edges:
    ux, uy = users[user]
    mx, my = movies[movie]
    ax1.plot([ux, mx], [uy, my], 'gray', linewidth=1.5, alpha=0.6, zorder=1)

for name, (x, y) in users.items():
    circle = plt.Circle((x, y), 0.06, color='steelblue', ec='darkblue', linewidth=2, zorder=2)
    ax1.add_patch(circle)
    ax1.text(x - 0.12, y, name, fontsize=10, ha='right', va='center', fontweight='bold')

for name, (x, y) in movies.items():
    square = mpatches.FancyBboxPatch((x - 0.05, y - 0.05), 0.1, 0.1,
                                      boxstyle="round,pad=0.01", facecolor='coral',
                                      edgecolor='darkred', linewidth=2, zorder=2)
    ax1.add_patch(square)
    ax1.text(x + 0.12, y, name, fontsize=10, ha='left', va='center')

ax1.text(0.2, 1.0, 'Users', fontsize=12, ha='center', fontweight='bold', color='steelblue')
ax1.text(0.8, 1.0, 'Movies', fontsize=12, ha='center', fontweight='bold', color='coral')
ax1.set_title('Bipartite Network\n(Users rate Movies)', fontsize=13, fontweight='bold', pad=10)
ax1.set_xlim(-0.05, 1.05)
ax1.set_ylim(-0.05, 1.1)
ax1.set_aspect('equal')
ax1.axis('off')

# Right panel: User-user projection
proj_users = {'Alice': (0.5, 0.85), 'Bob': (0.2, 0.3), 'Carol': (0.8, 0.3)}
proj_edges = [('Alice', 'Bob', 2), ('Alice', 'Carol', 1), ('Bob', 'Carol', 2)]

for u1, u2, weight in proj_edges:
    x1, y1 = proj_users[u1]
    x2, y2 = proj_users[u2]
    ax2.plot([x1, x2], [y1, y2], 'gray', linewidth=2 + weight * 1.5, alpha=0.7, zorder=1)
    mx, my = (x1 + x2) / 2, (y1 + y2) / 2
    if u1 == 'Alice' and u2 == 'Bob': mx -= 0.08
    elif u1 == 'Alice' and u2 == 'Carol': mx += 0.08
    else: my -= 0.08
    ax2.text(mx, my, f'w={weight}', fontsize=9, ha='center', va='center',
             bbox=dict(boxstyle='round', facecolor='white', edgecolor='gray', alpha=0.8))

for name, (x, y) in proj_users.items():
    circle = plt.Circle((x, y), 0.08, color='steelblue', ec='darkblue', linewidth=2, zorder=2)
    ax2.add_patch(circle)
    if name == 'Alice':
        ax2.text(x, y + 0.15, name, fontsize=11, ha='center', va='bottom', fontweight='bold')
    elif name == 'Bob':
        ax2.text(x - 0.12, y, name, fontsize=11, ha='right', va='center', fontweight='bold')
    else:
        ax2.text(x + 0.12, y, name, fontsize=11, ha='left', va='center', fontweight='bold')

ax2.text(0.5, 0.02, 'Edge weight = shared movies\nTriangle forms because all three\nshare at least one movie (M2)',
         fontsize=9, ha='center', va='bottom', style='italic',
         bbox=dict(boxstyle='round', facecolor='lightyellow', edgecolor='orange', alpha=0.9))

ax2.set_title('User-User Projection\n(Connected if shared movies >= T)', fontsize=13, fontweight='bold', pad=10)
ax2.set_xlim(-0.05, 1.05)
ax2.set_ylim(-0.1, 1.1)
ax2.set_aspect('equal')
ax2.axis('off')

fig.text(0.5, 0.5, '->', fontsize=40, ha='center', va='center', fontweight='bold', transform=fig.transFigure)
fig.suptitle('From Bipartite Ratings to User Similarity Network', fontsize=14, fontweight='bold', y=0.98)

plt.tight_layout(rect=[0, 0, 1, 0.95])
plt.savefig('outputs/figures/fig0_hook_bipartite_projection.png', dpi=150, bbox_inches='tight', facecolor='white')
plt.close()
