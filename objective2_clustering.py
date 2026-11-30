"""Objective 2: shared player-season features and clustering comparison.

Run from the repository root:
    python objective2_clustering.py

Dependencies: pandas, numpy, scikit-learn, matplotlib
Outputs: clustering_results/objective2/
"""
from pathlib import Path
import numpy as np
from scipy.cluster.hierarchy import linkage, cut_tree
from scipy.spatial.distance import cdist
from sklearn.metrics import pairwise_distances
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score
from sklearn.preprocessing import StandardScaler

DATA = Path('data/games_details_cleaned.csv')
OUT = Path('clustering_results/objective2')
OUT.mkdir(parents=True, exist_ok=True)
MIN_GAMES = 10
KS = range(2, 11)
SEED = 42

columns = ['PLAYER_ID', 'PLAYER_NAME', 'SEASON', 'GAME_ID', 'MIN', 'PTS',
           'AST', 'REB', 'OREB', 'DREB', 'STL', 'BLK', 'FGM', 'FGA',
           'FG3M', 'FG3A', 'FTM', 'FTA']
df = pd.read_csv(DATA, usecols=columns, low_memory=False)
for col in columns:
    if col not in ['PLAYER_ID', 'PLAYER_NAME', 'SEASON', 'GAME_ID']:
        df[col] = pd.to_numeric(df[col], errors='coerce')
# Cleaned dataset should already contain decimal minutes; exclude invalid minutes.
df = df[df['MIN'].gt(0)].copy()
keys = ['PLAYER_ID', 'PLAYER_NAME', 'SEASON']
agg = {'GAME_ID': 'nunique', 'MIN': 'sum'}
for stat in ['PTS', 'AST', 'REB', 'OREB', 'DREB', 'STL', 'BLK',
             'FGM', 'FGA', 'FG3M', 'FG3A', 'FTM', 'FTA']:
    agg[stat] = 'sum'
players = df.groupby(keys, as_index=False).agg(agg).rename(columns={'GAME_ID': 'games', 'MIN': 'minutes'})
players = players[players['games'] >= MIN_GAMES].copy()

# Weighted (totals) vs unweighted (per-game percentage) comparison.
# Only average percentages for games with an attempt; no-attempt games are undefined, not 0%.
for made, attempted, label in [('FGM', 'FGA', 'fg'), ('FG3M', 'FG3A', 'fg3'), ('FTM', 'FTA', 'ft')]:
    players[label + '_pct_total'] = players[made].div(players[attempted].replace(0, np.nan))
    df[label + '_pct_game'] = df[made].div(df[attempted].replace(0, np.nan))
    averages = df.groupby(keys)[label + '_pct_game'].mean().rename(label + '_pct_game_avg')
    players = players.merge(averages.reset_index(), on=keys, how='left')
    players[label + '_pct_difference'] = players[label + '_pct_game_avg'] - players[label + '_pct_total']

# Preserve original six-feature baseline (per-game means and zero-filled percentages).
for stat in ['PTS', 'AST', 'REB']:
    players[stat.lower() + '_pg'] = players[stat] / players['games']
for label in ['fg', 'fg3', 'ft']:
    players[label + '_pct_baseline'] = players[label + '_pct_total'].fillna(0)

# New features: per-36-min rates and shot-attempt rates.
for stat in ['PTS', 'AST', 'REB', 'OREB', 'DREB', 'STL', 'BLK', 'FG3A', 'FGA', 'FTA']:
    players[stat.lower() + '_p36'] = 36 * players[stat] / players['minutes']
players['three_point_attempt_rate'] = players['FG3A'].div(players['FGA'].replace(0, np.nan)).fillna(0)

# For improved model, use pooled shooting rates as neutral estimates for zero attempts.
# Attempt volume is included separately, so a no-attempt player is not treated as a 0% shooter.
for made, attempted, label in [('FGM', 'FGA', 'fg'), ('FG3M', 'FG3A', 'fg3'), ('FTM', 'FTA', 'ft')]:
    pool = players[made].sum() / players[attempted].sum()
    players[label + '_pct_improved'] = players[label + '_pct_total'].fillna(pool)

baseline = ['pts_pg', 'ast_pg', 'reb_pg', 'fg_pct_baseline', 'fg3_pct_baseline', 'ft_pct_baseline']
improved = ['pts_p36', 'ast_p36', 'oreb_p36', 'dreb_p36', 'stl_p36', 'blk_p36',
            'fg_pct_improved', 'fg3_pct_improved', 'ft_pct_improved',
            'fg3a_p36', 'three_point_attempt_rate']

# Show how different the two percentage calculations are.
percent_report = []
for label in ['fg', 'fg3', 'ft']:
    sub = players[[label + '_pct_total', label + '_pct_game_avg']].dropna()
    percent_report.append({'stat': label.upper(), 'player_seasons_compared': len(sub),
                           'mean_absolute_difference_percentage_points':
                           100 * (sub.iloc[:, 0] - sub.iloc[:, 1]).abs().mean(),
                           'max_absolute_difference_percentage_points':
                           100 * (sub.iloc[:, 0] - sub.iloc[:, 1]).abs().max()})
pd.DataFrame(percent_report).to_csv(OUT / 'shooting_percentage_comparison.csv', index=False)
players.to_csv(OUT / 'player_season_features.csv', index=False)

# Adapted from Lucas's manual K-means implementation; multiple restarts
# reduce sensitivity to random initialization.
def manual_kmeans(X, k, seed=42, n_init=10, max_iterations=300):
    rng = np.random.default_rng(seed)
    best = None
    for _ in range(n_init):
        centers = X[rng.choice(len(X), k, replace=False)].copy()
        for iteration in range(max_iterations):
            labels = cdist(X, centers).argmin(axis=1)
            new = np.array([X[labels == j].mean(axis=0) if (labels == j).any()
                            else centers[j] for j in range(k)])
            converged = np.allclose(centers, new)
            centers = new
            if converged:
                break
        labels = cdist(X, centers).argmin(axis=1)
        inertia = ((X - centers[labels]) ** 2).sum()
        if best is None or inertia < best[1]:
            best = (labels, inertia)
    return best

# Use the same observations and evaluation sample for every experiment.
players = players.replace([np.inf, -np.inf], np.nan).dropna(subset=baseline + improved).reset_index(drop=True)
if len(players) < 3:
    raise ValueError('At least three eligible player-seasons are required.')
ks = range(2, min(11, len(players)))
sample = np.random.RandomState(SEED).permutation(len(players))[:5000]
results = []
final_labels = {}
from sklearn.metrics import adjusted_rand_score
for feature_name, features in [('baseline', baseline), ('improved', improved)]:
    X = StandardScaler().fit_transform(players[features])
    methods = ['sklearn_kmeans'] if feature_name == 'baseline' else ['sklearn_kmeans', 'manual_kmeans', 'hierarchical_ward']
    # Cache distances once per feature space, not once per algorithm or k.
    distances = pairwise_distances(X[sample])
    np.fill_diagonal(distances, 0)
    tree = linkage(X, method='ward') if feature_name == 'improved' else None
    for method in methods:
        best = None
        for k in ks:
            if method == 'sklearn_kmeans':
                model = KMeans(n_clusters=k, n_init=10, random_state=SEED).fit(X)
                labels, inertia = model.labels_, model.inertia_
            elif method == 'manual_kmeans':
                labels, inertia = manual_kmeans(X, k, SEED)
            else:
                labels = cut_tree(tree, n_clusters=[k]).ravel()
                inertia = sum(((X[labels == j] - X[labels == j].mean(axis=0)) ** 2).sum() for j in np.unique(labels))
            sampled_labels = labels[sample]
            score = silhouette_score(distances, sampled_labels, metric='precomputed') if 1 < len(np.unique(sampled_labels)) < len(sample) else np.nan
            row = dict(features=feature_name, method=method, k=k, actual_clusters=len(np.unique(labels)), silhouette=score, inertia=inertia, player_seasons=len(X))
            results.append(row)
            print(f'{feature_name} {method} k={k}: silhouette={score:.3f}, inertia={inertia:.1f}', flush=True)
            if np.isfinite(score) and (best is None or score > best[0]):
                best = (score, k, labels.copy())
        if best is None:
            raise ValueError(f'No valid clustering for {feature_name} {method}')
        score, k, labels = best
        name = f'{feature_name}_{method}'
        final_labels[name] = labels
        players[name] = labels
        summary = players.groupby(name)[features + ['games']].mean().round(3)
        summary.insert(0, 'player_seasons', players.groupby(name).size())
        summary.to_csv(OUT / f'{name}_summary.csv')
        examples = []
        for j in np.unique(labels):
            indices = np.flatnonzero(labels == j)
            center = X[indices].mean(axis=0)
            nearest = indices[np.argsort(np.linalg.norm(X[indices] - center, axis=1))[:10]]
            examples.append(players.iloc[nearest][keys + [name] + features])
        pd.concat(examples).to_csv(OUT / f'{name}_representatives.csv', index=False)
        print(f'BEST {name}: k={k}, silhouette={score:.3f}\n{summary.to_string()}\n')
    del distances, tree

# Lucas's SVD-based PCA, shared axes for the three improved-model plots.
X = StandardScaler().fit_transform(players[improved])
U, S, Vt = np.linalg.svd(X - X.mean(axis=0), full_matrices=False)
coords = U[:, :2] * S[:2]
ratio = S**2 / (S**2).sum()
players['PCA1'], players['PCA2'] = coords.T
print(f'PCA first two components explain {ratio[:2].sum():.1%} of variance')
for name, labels in final_labels.items():
    if not name.startswith('improved_'):
        continue
    plt.figure(figsize=(9, 6))
    for j in np.unique(labels):
        mask = labels == j
        plt.scatter(coords[mask, 0], coords[mask, 1], s=8, alpha=.45, label=f'Cluster {j}')
    plt.xlabel(f'PC1 ({ratio[0]:.1%})')
    plt.ylabel(f'PC2 ({ratio[1]:.1%})')
    plt.title(name.replace('_', ' ').title())
    plt.legend()
    plt.tight_layout()
    plt.savefig(OUT / f'{name}_pca.png', dpi=160)
    plt.close()
metrics = pd.DataFrame(results)
metrics.to_csv(OUT / 'model_comparison.csv', index=False)
best_rows = metrics.loc[metrics.groupby(['features', 'method'])['silhouette'].idxmax()]
best_rows.to_csv(OUT / 'best_models.csv', index=False)
plt.figure(figsize=(9, 5))
for (feature_name, method), group in metrics.groupby(['features', 'method']):
    plt.plot(group.k, group.silhouette, marker='o', label=f'{feature_name} / {method}')
plt.xlabel('K'); plt.ylabel('Silhouette score'); plt.legend(); plt.tight_layout()
plt.savefig(OUT / 'silhouette_comparison.png', dpi=160); plt.close()
players.to_csv(OUT / 'player_season_clusters.csv', index=False)
print('\nFINAL COMPARISON\n', best_rows.to_string(index=False))
print('\nSHOOTING PERCENTAGE COMPARISON\n', pd.DataFrame(percent_report).round(3).to_string(index=False))
print('\nManual vs sklearn adjusted Rand index:', adjusted_rand_score(final_labels['improved_manual_kmeans'], final_labels['improved_sklearn_kmeans']))
print(f'Outputs: {OUT.resolve()}')
