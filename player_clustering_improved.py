"""Objective 2: compare shooting-percentage methods and player-style K-means features.

Run from the repository root:
    python player_clustering_improved.py

Dependencies: pandas, numpy, scikit-learn, matplotlib
Outputs: clustering_results/improved/
"""
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score
from sklearn.preprocessing import StandardScaler

DATA = Path('data/games_details_cleaned.csv')
OUT = Path('clustering_results/improved')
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

results = []
for name, features in [('baseline', baseline), ('improved', improved)]:
    subset = players.dropna(subset=features).copy()
    X = StandardScaler().fit_transform(subset[features])
    for k in KS:
        model = KMeans(n_clusters=k, n_init=10, random_state=SEED)
        labels = model.fit_predict(X)
        silhouette = silhouette_score(X, labels, sample_size=min(5000, len(X)), random_state=SEED)
        results.append({'model': name, 'k': k, 'inertia': model.inertia_,
                        'silhouette': silhouette, 'player_seasons': len(subset)})
        print(f'{name:8s} k={k}: silhouette={silhouette:.3f}, inertia={model.inertia_:.1f}')
    model_rows = [r for r in results if r['model'] == name]
    best = max(model_rows, key=lambda r: r['silhouette'])
    labels = KMeans(n_clusters=best['k'], n_init=10, random_state=SEED).fit_predict(X)
    subset['cluster'] = labels
    subset.to_csv(OUT / f'{name}_player_clusters.csv', index=False)
    summary = subset.groupby('cluster')[features + ['games']].mean().round(3)
    summary.insert(0, 'player_seasons', subset.groupby('cluster').size())
    summary.to_csv(OUT / f'{name}_cluster_summary.csv')
    print(f'\n{name.upper()} best k={best["k"]}, silhouette={best["silhouette"]:.3f}')
    print(summary.to_string(), '\n')

metrics = pd.DataFrame(results)
metrics.to_csv(OUT / 'model_comparison.csv', index=False)
for metric in ['silhouette', 'inertia']:
    plt.figure(figsize=(7, 4))
    for name, grp in metrics.groupby('model'):
        plt.plot(grp['k'], grp[metric], marker='o', label=name)
    plt.xlabel('Number of clusters (k)')
    plt.ylabel(metric.capitalize())
    plt.title(f'K-means {metric}: baseline vs improved')
    plt.legend()
    plt.tight_layout()
    plt.savefig(OUT / f'{metric}_comparison.png', dpi=160)
    plt.close()

print('\nSHOOTING PERCENTAGE METHOD COMPARISON (percentage points)')
print(pd.DataFrame(percent_report).round(3).to_string(index=False))
print(f'\nFiles saved to {OUT.resolve()}')
