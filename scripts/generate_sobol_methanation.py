"""
Sobol sampling of gas states along CO2 methanation reactors.

Each point is built in three steps from one 8-dimensional Sobol point:

1. A feed: temperature, CO2 mole fraction and H2/CO2 ratio, with Ar as the balance.
2. A reactor state reached from that feed: a CO2 conversion X and a CO selectivity 1 - S,
   turned into a composition with the stoichiometry of

       CO2 +  H2 <=> CO  +  H2O        (RWGS,      fraction 1 - S of the converted CO2)
       CO2 + 4H2 <=> CH4 + 2H2O        (Sabatier,  fraction S)

   X is capped below the value at which H2 runs out, so H2 stays positive.
   The CO selectivity is sampled log-uniformly over a low range, so most points lie on the
   methanation side with little CO, as on Ni.
3. Off-balance noise: independent amounts of CO, CH4 and H2O are added, so the data also
   covers states that are not reachable from a pure CO2/H2 feed (e.g. co-fed CH4 or H2O).
   The added CO is sampled log-uniformly over a small range, so the low-CO states in which the
   surface switches from nearly free of CO* to CO*-covered are resolved.

C2H6 is kept as a column of zeros so the output works with calc_rates_coverages.py.
"""

import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.stats import qmc

REPO_ROOT = Path(__file__).resolve().parents[1]

SPECIES = ['H2', 'CO2', 'CH4', 'CO', 'H2O', 'C2H6', 'Ar']


def parse_args():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--log2-points', type=int, default=10, help='generate 2**N points (default 10 -> 1024)')
    p.add_argument('--seed', type=int, default=42, help='seed of the Owen scrambling of the Sobol sequence')
    p.add_argument('--temperature', type=float, nargs=2, default=[200.0, 500.0], help='T range in C')
    p.add_argument('--x-co2-feed', type=float, nargs=2, default=[0.10, 0.30], help='feed CO2 mole fraction range')
    p.add_argument('--h2-co2-ratio', type=float, nargs=2, default=[0.5, 8.0], help='feed H2/CO2 range (sampled uniformly)')
    p.add_argument('--co-selectivity', type=float, nargs=2, default=[1e-3, 0.3],
                   help='CO selectivity range of the converted CO2 (sampled log-uniformly)')
    p.add_argument('--co-noise', type=float, nargs=2, default=[1e-6, 1e-2],
                   help='range of the CO mole fraction added on top of the stoichiometric state (log-uniform)')
    p.add_argument('--noise-max', type=float, default=0.05,
                   help='max mole fraction of CH4 and H2O each added on top of the stoichiometric state (uniform)')
    p.add_argument('--out-dir', type=Path, default=REPO_ROOT / 'results' / 'sobol_methanation')
    return p.parse_args()


def sample(args):
    # scrambled, so no point sits on the corner of the unit cube; 2**m points keep the balance property
    sobol = qmc.Sobol(d=8, scramble=True, seed=args.seed)
    u = sobol.random_base2(m=args.log2_points)

    # 1. feed

    T = args.temperature[0] + u[:, 0] * (args.temperature[1] - args.temperature[0])

    ratio = args.h2_co2_ratio[0] + u[:, 1] * (args.h2_co2_ratio[1] - args.h2_co2_ratio[0])

    # the upper CO2 bound shrinks at high H2/CO2 so that CO2 + H2 <= 1 (Ar >= 0)
    x_lo = args.x_co2_feed[0]
    x_hi = np.minimum(args.x_co2_feed[1], 1.0 / (1.0 + ratio))
    if np.any(x_hi < x_lo):
        raise ValueError('feed CO2 range and H2/CO2 range leave no room for some points')
    x_co2_feed = x_lo + u[:, 2] * (x_hi - x_lo)
    x_h2_feed = ratio * x_co2_feed
    x_ar_feed = 1.0 - x_co2_feed - x_h2_feed

    # 2. conversion and selectivity, per mole of feed

    s_lo, s_hi = np.log(args.co_selectivity)
    S = 1.0 - np.exp(s_lo + u[:, 3] * (s_hi - s_lo))   # CH4 selectivity
    X_max = 0.99 * np.minimum(1.0, ratio / (1.0 + 3.0 * S))   # H2 consumed per CO2 converted: 1 + 3S
    X = u[:, 4] * X_max

    conv = x_co2_feed * X
    n = {
        'CO2': x_co2_feed - conv,
        'H2': x_h2_feed - conv * (1.0 + 3.0 * S),
        'CO': conv * (1.0 - S),
        'CH4': conv * S,
        'H2O': conv * (1.0 + S),
        'C2H6': np.zeros_like(T),
        'Ar': x_ar_feed,
    }
    total = sum(n.values())
    x = {s: v / total for s, v in n.items()}

    # 3. off-balance noise, then renormalize

    c_lo, c_hi = np.log(args.co_noise)
    x['CO'] = x['CO'] + np.exp(c_lo + u[:, 5] * (c_hi - c_lo))
    for k, s in enumerate(['CH4', 'H2O']):
        x[s] = x[s] + args.noise_max * u[:, 6 + k]
    total = sum(x.values())
    x = {s: v / total for s, v in x.items()}

    df = pd.DataFrame({'Temperature': T, **{s: x[s] for s in SPECIES}})
    df['feed_x_CO2'] = x_co2_feed
    df['feed_H2_CO2_ratio'] = ratio
    df['feed_x_Ar'] = x_ar_feed
    df['CO2_conversion'] = X
    df['CH4_selectivity'] = S
    return df


def plot(df, out_dir):
    fig, axes = plt.subplots(2, 4, figsize=(20, 9))
    for ax, s in zip(axes.flat, ['H2', 'CO2', 'CH4', 'CO', 'H2O', 'Ar']):
        ax.plot(df['Temperature'], df[s], 'o', ms=2)
        if s == 'CO':
            ax.set_yscale('log')
        ax.set_xlabel('Temperature (°C)')
        ax.set_ylabel(f'{s} mole fraction')
    ax = axes.flat[6]
    ax.plot(df['feed_H2_CO2_ratio'], df['feed_x_CO2'], 'o', ms=2)
    ax.set_xlabel('feed H2/CO2')
    ax.set_ylabel('feed CO2 mole fraction')
    ax = axes.flat[7]
    ax.plot(df['CO2_conversion'], 1.0 - df['CH4_selectivity'], 'o', ms=2)
    ax.set_yscale('log')
    ax.set_xlabel('CO2 conversion')
    ax.set_ylabel('CO selectivity')
    fig.tight_layout()
    fig.savefig(out_dir / 'sobol_parameter_space.png', dpi=200)


def main():
    args = parse_args()
    args.out_dir.mkdir(parents=True, exist_ok=True)

    df = sample(args)

    comp = df[SPECIES]
    assert np.allclose(comp.sum(axis=1), 1.0) and (comp.values >= 0).all()

    df.to_csv(args.out_dir / 'sobol_points.csv', index=False, float_format='%.6e')
    plot(df, args.out_dir)

    print(f'{len(df)} points written to {args.out_dir / "sobol_points.csv"}')
    print(df[['Temperature'] + SPECIES + ['CO2_conversion', 'CH4_selectivity']].describe().T[['min', 'mean', 'max']])


if __name__ == '__main__':
    main()
