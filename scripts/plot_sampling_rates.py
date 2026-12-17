"""
Plots of a sampled data set: the gas-phase composition range (scatter plots) and heat maps of
the CO and CH4 net formation rates.

    python scripts/plot_sampling_rates.py
    python scripts/plot_sampling_rates.py --rates results/ML_data/rates_coverages_1230.csv

Heat-map cells show the median net production rate of all points in the cell. The rates change
sign, so the color scale is a signed log: sign(r) * log10(|r| / r_min) for |r| > r_min, else 0.
Red is net formation, blue net consumption, gray |r| <= r_min. Cells with fewer than
--min-count points are left empty.
"""

import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.colors import LinearSegmentedColormap, TwoSlopeNorm

REPO_ROOT = Path(__file__).resolve().parents[1]

POINT = '#257de0'
INK = '#333333'
MUTED = '#8a8a8a'
# diverging blue <-> gray <-> red
DIVERGING = LinearSegmentedColormap.from_list(
    'blue_gray_red', ['#0e3d7e', '#338ced', '#b6d5f8', '#efefef', '#f6b7b2', '#ec4647', '#8f1d1e'])
DIVERGING.set_bad('white')

plt.rcParams.update({
    'font.size': 12, 'axes.labelsize': 13, 'axes.titlesize': 13,
    'axes.edgecolor': MUTED, 'axes.labelcolor': INK, 'xtick.color': INK, 'ytick.color': INK,
    'axes.spines.top': False, 'axes.spines.right': False,
    'xtick.direction': 'in', 'ytick.direction': 'in',
})


def parse_args():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--rates', type=Path, default=REPO_ROOT / 'results' / 'ML_data' / 'rates_coverages_1230_test1024.csv')
    p.add_argument('--out-dir', type=Path, default=REPO_ROOT / 'results' / 'sobol_methanation' / 'plots')
    p.add_argument('--bins', type=int, default=10, help='bins per heat-map axis')
    p.add_argument('--min-count', type=int, default=3, help='fewest points for a heat-map cell to be shown')
    p.add_argument('--r-min', type=float, default=1e-12, help='|rate| treated as zero in the color scale [kmol/m2/s]')
    return p.parse_args()


def scatter(ax, x, y, xlabel, ylabel, logx=False, logy=False):
    ax.scatter(x, y, s=6, color=POINT, alpha=0.6, linewidths=0, rasterized=True)
    ax.set_xlabel(xlabel)
    ax.set_ylabel(ylabel)
    if logx:
        ax.set_xscale('log')
    if logy:
        ax.set_yscale('log')


def plot_composition(d, out_dir):
    T = d['T (C)']
    fig, axes = plt.subplots(2, 4, figsize=(19, 9), constrained_layout=True)
    panels = [('x_H2', 'H$_2$', False), ('x_CO2', 'CO$_2$', False), ('x_CH4', 'CH$_4$', False),
              ('x_CO', 'CO', True), ('x_H2O', 'H$_2$O', False), ('x_Ar', 'Ar', False)]
    for ax, (col, label, log) in zip(axes.flat, panels):
        scatter(ax, T, d[col], 'Temperature (°C)', f'{label} mole fraction', logy=log)

    ax = axes.flat[6]
    scatter(ax, d['x_CO2'], d['x_H2'], 'CO$_2$ mole fraction', 'H$_2$ mole fraction')
    x_max, y_max = d['x_CO2'].max() * 1.05, d['x_H2'].max() * 1.05
    for r in (0.5, 4, 8):
        x_end = min(x_max, y_max / r)   # where the line leaves the axes
        ax.plot([0, x_end], [0, r * x_end], color=MUTED, lw=1, ls='--')
        ax.annotate(f'H$_2$/CO$_2$ = {r:g}', (x_end, r * x_end), color=INK, fontsize=10,
                    xytext=(-6, -4), textcoords='offset points', ha='right', va='top',
                    bbox=dict(boxstyle='round,pad=0.2', fc='white', ec='none', alpha=0.85))
    ax.set_xlim(0, x_max)
    ax.set_ylim(0, y_max)

    scatter(axes.flat[7], d['x_CO'], d['x_CH4'], 'CO mole fraction', 'CH$_4$ mole fraction', logx=True)

    fig.suptitle(f'Sampled gas compositions ({len(d)} points, 3 bar)', color=INK, fontsize=15)
    fig.savefig(out_dir / 'sampled_compositions.png', dpi=200)
    plt.close(fig)


def signed_log(r, r_min):
    a = np.abs(r)
    return np.where(a > r_min, np.sign(r) * np.log10(np.maximum(a, r_min) / r_min), 0.0)


def binned_median(x, y, z, x_edges, y_edges, min_count):
    ix = np.clip(np.digitize(x, x_edges) - 1, 0, len(x_edges) - 2)
    iy = np.clip(np.digitize(y, y_edges) - 1, 0, len(y_edges) - 2)
    grid = np.full((len(y_edges) - 1, len(x_edges) - 1), np.nan)
    count = np.zeros_like(grid)
    for (j, i), vals in pd.Series(z).groupby([iy, ix]):
        count[j, i] = len(vals)
        if len(vals) >= min_count:
            grid[j, i] = np.median(vals)
    return grid, count


def plot_heatmaps(d, args, out_dir):
    T = d['T (C)'].values
    ratio = (d['x_H2'] / d['x_CO2']).values
    x_co = d['x_CO'].values

    t_edges = np.linspace(200, 500, args.bins + 1)
    y_axes = [
        ('local H$_2$/CO$_2$', ratio, np.logspace(np.log10(np.quantile(ratio, 0.01)), np.log10(np.quantile(ratio, 0.99)), args.bins + 1)),
        ('CO mole fraction', x_co, np.logspace(np.log10(np.quantile(x_co, 0.01)), np.log10(np.quantile(x_co, 0.99)), args.bins + 1)),
    ]
    rates = [('prod_CO(5)', 'CO'), ('prod_CH4(1)', 'CH$_4$')]

    z = {col: signed_log(d[col].values, args.r_min) for col, _ in rates}
    vmax = max(np.nanmax(np.abs(v)) for v in z.values())
    norm = TwoSlopeNorm(vmin=-vmax, vcenter=0.0, vmax=vmax)

    fig, axes = plt.subplots(2, 2, figsize=(14, 11), constrained_layout=True)
    for row, (col, label) in enumerate(rates):
        for c, (ylabel, yv, y_edges) in enumerate(y_axes):
            ax = axes[row, c]
            grid, count = binned_median(T, yv, z[col], t_edges, y_edges, args.min_count)
            mesh = ax.pcolormesh(t_edges, y_edges, np.ma.masked_invalid(grid), cmap=DIVERGING, norm=norm,
                                 edgecolors='white', linewidth=1.5)
            ax.set_yscale('log')
            ax.set_xlabel('Temperature (°C)')
            ax.set_ylabel(ylabel)
            ax.set_title(f'{label} net formation rate, median per cell', color=INK)
            for s in ('top', 'right'):
                ax.spines[s].set_visible(False)

    ticks = np.arange(-np.floor(vmax), np.floor(vmax) + 1, 2)
    cb = fig.colorbar(mesh, ax=axes, shrink=0.6, ticks=ticks)
    cb.ax.set_yticklabels([('0' if t == 0 else f'{"−" if t < 0 else ""}10$^{{{int(abs(t) + np.log10(args.r_min))}}}$')
                           for t in ticks])
    cb.set_label('net formation rate (kmol m$^{-2}$ s$^{-1}$)\nred: formed · blue: consumed · gray: |r| ≤ '
                 f'{args.r_min:.0e}', color=INK)
    fig.suptitle(f'CO and CH$_4$ net formation rates, steady-state coverages ({len(d)} points; '
                 f'empty cells < {args.min_count} points)', color=INK, fontsize=15)
    fig.savefig(out_dir / 'rate_heatmaps.png', dpi=200)
    plt.close(fig)


def plot_ch4(d, args, out_dir):
    """CH4 against CO and H2: mole fractions (top) and CH4 net formation rate (bottom), colored by T."""
    T = d['T (C)']
    seq = LinearSegmentedColormap.from_list('blue_seq', ['#cce3fd', '#6aabf1', '#257de0', '#1757ac', '#0e3d7e'])
    fig, axes = plt.subplots(2, 2, figsize=(14, 11), constrained_layout=True)
    panels = [
        (axes[0, 0], d['x_CO'], d['x_CH4'], 'CO mole fraction', 'CH$_4$ mole fraction', True, False),
        (axes[0, 1], d['x_CH4'], d['x_H2'], 'CH$_4$ mole fraction', 'H$_2$ mole fraction', False, False),
        (axes[1, 0], d['x_CO'], d['prod_CH4(1)'], 'CO mole fraction', 'CH$_4$ net formation rate (kmol m$^{-2}$ s$^{-1}$)', True, True),
        (axes[1, 1], d['x_H2'], d['prod_CH4(1)'], 'H$_2$ mole fraction', 'CH$_4$ net formation rate (kmol m$^{-2}$ s$^{-1}$)', False, True),
    ]
    for ax, x, y, xl, yl, logx, rate in panels:
        sc = ax.scatter(x, y, c=T, cmap=seq, vmin=200, vmax=500, s=10, alpha=0.85, linewidths=0, rasterized=True)
        ax.set_xlabel(xl)
        ax.set_ylabel(yl)
        if logx:
            ax.set_xscale('log')
        if rate:
            ax.set_yscale('symlog', linthresh=args.r_min)
            r = d['prod_CH4(1)']
            ax.set_ylim(-3 * max(-r.min(), args.r_min), 3 * max(r.max(), args.r_min))
            ax.axhline(0, color=MUTED, lw=1)
            ax.text(0.02, 0.02, f'linear for |r| < {args.r_min:.0e}; below 0: CH$_4$ consumed',
                    transform=ax.transAxes, color=MUTED, fontsize=10)
    cb = fig.colorbar(sc, ax=axes, shrink=0.6)
    cb.set_label('Temperature (°C)', color=INK)
    fig.suptitle(f'CH$_4$ against CO and H$_2$ ({len(d)} points, 3 bar)', color=INK, fontsize=15)
    fig.savefig(out_dir / 'ch4_vs_co_h2.png', dpi=200)
    plt.close(fig)


def main():
    args = parse_args()
    args.out_dir.mkdir(parents=True, exist_ok=True)
    d = pd.read_csv(args.rates)
    plot_composition(d, args.out_dir)
    plot_heatmaps(d, args, args.out_dir)
    plot_ch4(d, args, args.out_dir)
    print(f'plots written to {args.out_dir}')


if __name__ == '__main__':
    main()
