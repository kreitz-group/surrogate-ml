"""
Test a trained +/- ExpNet on the 24 experimental conditions as simulated with mechanism 4758
(methanation-model results/NiSiO2_24_conditions.h5, the 'experimental_sim' dataset) and plot
the predicted vs. simulated profile of every experiment, with the measured profile on top.

Typical use: the model trained on the 200 generated profiles (default), to see how well what
it learned from the Latin-hypercube conditions carries over to the real operating points.
The generated conditions are isothermal, while here the measured T(z) is imposed, so this
also tests the model on axial temperature gradients.

Any trained model can be tested:
  - a model trained on 'experimental' or 'experimental_sim': each experiment is labelled with
    its train / val / test split from split.json (the condition names exp_<n> are shared).
  - any other model (e.g. trained on 'generated'): every experiment is labelled "unseen".

The model is integrated with dopri8 from each experiment's measured inlet (z = 0 row), at its
pressure and measured T(z), exactly as the Cantera simulation was. Written to <out>/
(default: <run_dir>/eval_experimental_sim/):

    profiles/exp_<n>.png    one plot per experiment: CH4, CO2, CO, H2O (left) and H2 (right);
                            model as lines, Cantera (mech. 4758) as circles, measurement as crosses
    condition_errors.csv    per experiment: series, split, T, p, inlet, CO2 conversion (Cantera,
                            model, measured), outlet relative error vs. Cantera and vs. the
                            measurement per species, mean absolute profile error vs. Cantera
    metrics.csv             per group (all, each series, each split) and species: mean / median
                            outlet relative error vs. Cantera and vs. the measurement
    predictions.csv         simulated and predicted mole fractions at every axial point
    parity_outlet.png       predicted vs. simulated outlet mole fractions, by series
    error_vs_T.png          outlet relative error vs. Cantera over temperature, by series

Relative outlet errors blow up where a mole fraction is close to zero (CO2 and CO near full
conversion, e.g. exp_15; CH4 and H2O at the lowest temperatures), so read them next to the
profile plots. The "vs. measurement" errors mix model error with the mismatch between
mechanism 4758 and the experiments; compare them with the Cantera-vs-measurement error
(also in condition_errors.csv) before blaming the model.

Examples:
    python scripts/evaluate_expnet_experimental_sim.py                                   # generated/laptop_1seed
    python scripts/evaluate_expnet_experimental_sim.py results/expnet/generated/paper
    python scripts/evaluate_expnet_experimental_sim.py results/expnet/generated/paper/seed_3/model.pt
"""

import argparse
import json
import sys
from pathlib import Path

import matplotlib
import numpy as np
import pandas as pd
import torch
from matplotlib.lines import Line2D

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT))
sys.path.insert(0, str(REPO_ROOT / 'scripts'))

from expnet import data as D  # noqa: E402
from expnet.reactor import mole_fractions  # noqa: E402
from expnet.train import load_model  # noqa: E402
from evaluate_expnet_generated import (  # noqa: E402
    ERROR_SPECIES, LABELS, MINOR_SPECIES, find_run_files, style)

DEFAULT_RUN = REPO_ROOT / 'results' / 'expnet' / 'generated' / 'laptop_1seed'

# experiment series of the Küchen data (H2/CO2 ratio, pressure)
SERIES = [
    (range(0, 7), 'exp 0-6: H$_2$/CO$_2$ 4.1, 2 bar'),
    (range(7, 11), 'exp 7-10: H$_2$/CO$_2$ 5.4, 2 bar'),
    (range(11, 16), 'exp 11-15: H$_2$/CO$_2$ 9.4, 2 bar'),
    (range(16, 20), 'exp 16-19: H$_2$/CO$_2$ 5.0, 2 bar'),
    (range(20, 24), 'exp 20-23: H$_2$/CO$_2$ 3.8, 5 bar'),
]
SERIES_SHORT = ['exp 0-6', 'exp 7-10', 'exp 11-15', 'exp 16-19', 'exp 20-23']


def series_of(name):
    n = int(name.split('_')[1])
    for k, (members, _) in enumerate(SERIES):
        if n in members:
            return k
    raise ValueError(f'{name} is in no series')


def co2_conversion(y_in, y_out):
    """1 - F_CO2,out / F_CO2,in, using N2 as the inert reference (no total-flow needed)."""
    i_co2, i_n2 = D.SPECIES.index('CO2'), D.SPECIES.index('N2')
    return 1.0 - (y_out[..., i_co2] / y_out[..., i_n2]) / (y_in[..., i_co2] / y_in[..., i_n2])


def parse_args():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('model', type=Path, nargs='?', default=DEFAULT_RUN,
                   help='run folder (uses its best_model.pt) or a model .pt file '
                        f'(default: {DEFAULT_RUN.relative_to(REPO_ROOT)})')
    p.add_argument('--data-root', type=Path, default=D.DEFAULT_DATA_ROOT, help='path to the methanation-model repo')
    p.add_argument('--mechanism', type=int, default=4758)
    p.add_argument('--out', type=Path, default=None, help='output folder (default: <run_dir>/eval_experimental_sim)')
    p.add_argument('--no-measured', action='store_true', help='leave the measured profiles out of the plots')
    p.add_argument('--no-profiles', action='store_true', help='skip the 24 per-experiment plots')
    p.add_argument('--show', action='store_true', help='plt.show() the summary plots at the end')
    return p.parse_args()


def main():
    args = parse_args()
    if not args.show:
        matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    style(plt)

    model_file, run_dir = find_run_files(args.model)
    cfg = json.loads((run_dir / 'config.json').read_text()) if run_dir else {}
    out_dir = (args.out or (run_dir or model_file.parent) / 'eval_experimental_sim').resolve()
    out_dir.mkdir(parents=True, exist_ok=True)

    # the 24-condition datasets share the names exp_<n>, so their splits apply here
    split_of = {}
    trained_on = cfg.get('dataset', 'unknown')
    if trained_on in ('experimental', 'experimental_sim') and (run_dir / 'split.json').exists():
        split = json.loads((run_dir / 'split.json').read_text())
        split_of = {name: s for s, names in split.items() for name in names}

    reactor = D.Reactor()
    sim = D.load_experimental_sim(args.data_root, reactor, mechanism=args.mechanism, obs_stride=1)
    meas = D.load_experimental(args.data_root, reactor)
    meas = meas.subset([meas.names.index(name) for name in sim.names])   # same experiments, same order
    pfr, ckpt = load_model(model_file)
    print(f'Model {model_file} (trained on: {trained_on}, seed {ckpt.get("seed")}, '
          f'{ckpt["n_parameters"]} parameters)')
    print(f'Testing on {len(sim)} experimental conditions simulated with mechanism {args.mechanism} '
          f'({sim.z_obs.numel()} axial points) and on the {meas.z_obs.numel()} measured points')

    rtol, atol = cfg.get('rtol', 1e-6), cfg.get('atol', 1e-10)
    with torch.no_grad():
        y_pred = mole_fractions(pfr.solve(sim, method='dopri8', rtol=rtol, atol=atol)).numpy()
        y_pred_m = mole_fractions(pfr.solve(meas, method='dopri8', rtol=rtol, atol=atol)).numpy()
    y_sim = sim.y_obs.numpy()
    y_meas = meas.y_obs.numpy()
    z_mm = sim.z_obs.numpy() * 1e3
    z_meas_mm = meas.z_obs.numpy() * 1e3
    names = sim.names

    if not np.isfinite(y_pred).all():
        bad = [names[b] for b in range(len(sim)) if not np.isfinite(y_pred[b]).all()]
        print(f'Warning: non-finite predictions for {bad}')

    splits = np.array([split_of.get(name, 'unseen') for name in names])
    series = np.array([series_of(name) for name in names])
    T_C = sim.T.numpy() - 273.15
    p_bar = sim.P_atm.numpy() * 1.01325
    x_in = (sim.n_in / sim.n_in.sum(dim=1, keepdim=True)).numpy()

    # Cantera's last tank sits at 45.2 mm, the last measurement at 43 mm: compare each with its own
    idx = [D.SPECIES.index(sp) for sp in ERROR_SPECIES]
    rel_out = np.abs(y_pred[:, -1, idx] - y_sim[:, -1, idx]) / np.abs(y_sim[:, -1, idx])
    rel_out_meas = np.abs(y_pred_m[:, -1, idx] - y_meas[:, -1, idx]) / np.abs(y_meas[:, -1, idx])
    mae_prof = np.mean(np.abs(y_pred[:, :, idx] - y_sim[:, :, idx]), axis=1)
    # mechanism 4758 vs. the measurement at the last measured point (how good the reference is)
    y_sim_at_meas = np.stack([[np.interp(z_meas_mm[-1], z_mm, y_sim[b, :, i]) for i in idx]
                              for b in range(len(sim))])
    rel_sim_meas = np.abs(y_sim_at_meas - y_meas[:, -1, idx]) / np.abs(y_meas[:, -1, idx])

    # ---- per experiment
    cond = pd.DataFrame({'condition': names, 'series': [SERIES_SHORT[s] for s in series], 'split': splits,
                         'T_in_C': T_C[:, 0], 'T_max_C': T_C.max(axis=1), 'p_bar': p_bar})
    for sp in ['H2', 'CO2', 'N2']:
        cond[f'y_{sp}_in'] = x_in[:, D.SPECIES.index(sp)]
    cond['H2_CO2_in'] = cond['y_H2_in'] / cond['y_CO2_in']
    cond['X_CO2_cantera'] = co2_conversion(x_in, y_sim[:, -1])
    cond['X_CO2_model'] = co2_conversion(x_in, y_pred[:, -1])
    cond['X_CO2_measured'] = co2_conversion(x_in, y_meas[:, -1])
    for k, sp in enumerate(ERROR_SPECIES):
        cond[f'outlet_rel_err_{sp}'] = rel_out[:, k]
    cond['outlet_rel_err_mean'] = rel_out.mean(axis=1)
    for k, sp in enumerate(ERROR_SPECIES):
        cond[f'profile_mae_{sp}'] = mae_prof[:, k]
    for k, sp in enumerate(ERROR_SPECIES):
        cond[f'meas_rel_err_model_{sp}'] = rel_out_meas[:, k]
    for k, sp in enumerate(ERROR_SPECIES):
        cond[f'meas_rel_err_cantera_{sp}'] = rel_sim_meas[:, k]
    cond.to_csv(out_dir / 'condition_errors.csv', index=False)

    # ---- per group
    groups = [('all', np.ones(len(sim), bool))]
    groups += [(SERIES_SHORT[s], series == s) for s in range(len(SERIES))]
    groups += [(s, splits == s) for s in ['train', 'val', 'test'] if (splits == s).any()]
    rows = []
    for g_name, m in groups:
        if not m.any():
            continue
        for k, sp in enumerate(ERROR_SPECIES):
            rows.append({'group': g_name, 'n_conditions': int(m.sum()), 'species': sp,
                         'outlet_mean_rel_err': rel_out[m, k].mean(),
                         'outlet_median_rel_err': np.median(rel_out[m, k]),
                         'profile_mean_abs_err': mae_prof[m, k].mean(),
                         'meas_mean_rel_err_model': rel_out_meas[m, k].mean(),
                         'meas_mean_rel_err_cantera': rel_sim_meas[m, k].mean()})
    metrics = pd.DataFrame(rows)
    metrics.to_csv(out_dir / 'metrics.csv', index=False)

    print('\nMean outlet relative error vs. Cantera (%), by group:')
    table = metrics.pivot(index='group', columns='species', values='outlet_mean_rel_err')
    table = (100 * table.loc[[g for g, m in groups if m.any()], ERROR_SPECIES])
    print(table.round(1).to_string())
    print('\nMean outlet relative error vs. measurement (%), all experiments:')
    print(f'  model:   ' + ',  '.join(f'{sp} {100 * rel_out_meas[:, k].mean():.1f}'
                                      for k, sp in enumerate(ERROR_SPECIES)))
    print(f'  Cantera: ' + ',  '.join(f'{sp} {100 * rel_sim_meas[:, k].mean():.1f}'
                                      for k, sp in enumerate(ERROR_SPECIES)))
    print('\nLargest outlet relative error vs. Cantera per species:')
    for sp in ERROR_SPECIES:
        w = cond.sort_values(f'outlet_rel_err_{sp}', ascending=False).head(3)
        print(f'  {sp:4s} ' + ',  '.join(f'{r.condition} {100 * r[f"outlet_rel_err_{sp}"]:.1f}%'
                                          for _, r in w.iterrows()))

    # ---- predictions table
    B, O, _ = y_sim.shape
    pred = pd.DataFrame({'condition': np.repeat(names, O), 'split': np.repeat(splits, O),
                         'z_mm': np.tile(z_mm, B)})
    for sp in D.SPECIES:
        i = D.SPECIES.index(sp)
        pred[f'y_{sp}_sim'] = y_sim[:, :, i].ravel()
        pred[f'y_{sp}_pred'] = y_pred[:, :, i].ravel()
    pred.to_csv(out_dir / 'predictions.csv', index=False)

    series_colors = [f'C{s}' for s in range(len(SERIES))]
    series_handles = [Line2D([], [], color=series_colors[s], ls='none', marker='o', mec='k', label=SERIES_SHORT[s])
                      for s in range(len(SERIES)) if (series == s).any()]

    # ---- outlet parity
    fig, axes = plt.subplots(1, len(ERROR_SPECIES), figsize=(4.2 * len(ERROR_SPECIES), 4.4))
    for ax, sp in zip(axes, ERROR_SPECIES):
        i = D.SPECIES.index(sp)
        ax.scatter(y_sim[:, -1, i], y_pred[:, -1, i], s=30, c=[series_colors[s] for s in series],
                   edgecolors='k', linewidths=0.5)
        lo = np.nanmin([y_sim[:, -1, i].min(), np.nanmin(y_pred[:, -1, i])])
        hi = np.nanmax([y_sim[:, -1, i].max(), np.nanmax(y_pred[:, -1, i])])
        ax.plot([lo, hi], [lo, hi], 'k-', lw=1)
        ax.plot([lo, hi], [1.2 * lo, 1.2 * hi], 'k--', lw=0.8)
        ax.plot([lo, hi], [0.8 * lo, 0.8 * hi], 'k--', lw=0.8)
        ax.set_title(LABELS[sp], fontsize=16)
        ax.set_xlabel(r'Cantera $y_\mathrm{out}$')
    axes[0].set_ylabel(r'+/- ExpNet $y_\mathrm{out}$')
    axes[0].legend(handles=series_handles, fontsize=10)
    fig.tight_layout()
    fig.savefig(out_dir / 'parity_outlet.png', dpi=150)

    # ---- error over temperature, by series
    fig, axes = plt.subplots(1, len(ERROR_SPECIES), figsize=(4.2 * len(ERROR_SPECIES), 4.4), sharey=False)
    for ax, (k, sp) in zip(axes, enumerate(ERROR_SPECIES)):
        for s in range(len(SERIES)):
            m = series == s
            if m.any():
                order = np.argsort(T_C[m, 0])
                ax.plot(T_C[m, 0][order], 100 * rel_out[m, k][order], 'o-', color=series_colors[s],
                        mec='k', lw=1)
        ax.set_title(LABELS[sp], fontsize=16)
        ax.set_xlabel(r'$T_\mathrm{in}$ (°C)')
    axes[0].set_ylabel('outlet rel. error vs. Cantera (%)')
    axes[0].legend(handles=series_handles, fontsize=10)
    fig.tight_layout()
    fig.savefig(out_dir / 'error_vs_T.png', dpi=150)

    # ---- one profile plot per experiment
    if not args.no_profiles:
        prof_dir = out_dir / 'profiles'
        prof_dir.mkdir(exist_ok=True)
        for old in prof_dir.glob('*.png'):
            old.unlink()
        stride = max(1, len(z_mm) // 20)   # 201 simulated points; show about 20 markers
        source_handles = [
            Line2D([], [], color='k', ls='-', lw=2, label='+/- ExpNet model'),
            Line2D([], [], color='k', ls='none', marker='o', mfc='none', mew=1.5,
                   label=f'Cantera (mech. {args.mechanism})'),
        ]
        if not args.no_measured:
            source_handles.append(Line2D([], [], color='k', ls='none', marker='x', mew=1.5, label='experiment'))
        for b, name in enumerate(names):
            fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 5), gridspec_kw={'width_ratios': [2, 1]})
            species_handles = []
            for k, sp in enumerate(MINOR_SPECIES + ['H2']):
                i = D.SPECIES.index(sp)
                ax = ax2 if sp == 'H2' else ax1
                color = f'C{k}'
                ax.plot(z_mm, y_pred[b, :, i], '-', color=color, lw=2)
                ax.plot(z_mm[::stride], y_sim[b, ::stride, i], 'o', color=color, mfc='none', mew=1.5)
                if not args.no_measured:
                    ax.plot(z_meas_mm, y_meas[b, :, i], 'x', color=color, mew=1.5, ms=7)
                species_handles.append(Line2D([], [], color=color, lw=6, label=LABELS[sp]))
            for ax in (ax1, ax2):
                ax.set_xlabel('z (mm)')
            ax1.set_ylabel('mole fraction')
            ax1.legend(handles=species_handles[:-1], fontsize=11, loc='best')
            ax2.legend(handles=species_handles[-1:] + source_handles, fontsize=10, loc='best')
            r = cond.iloc[b]
            fig.suptitle(
                f'{name} ({splits[b]}, {SERIES_SHORT[series[b]]}):  T {T_C[b].min():.0f}-{T_C[b].max():.0f} °C,  '
                f'{p_bar[b]:.1f} bar,  H$_2$/CO$_2$ = {r.H2_CO2_in:.1f},  X$_{{CO_2}}$ Cantera/model/exp. = '
                f'{100 * r.X_CO2_cantera:.0f}/{100 * r.X_CO2_model:.0f}/{100 * r.X_CO2_measured:.0f}%'
                f'\noutlet relative error vs. Cantera:  ' + ',  '.join(
                    f'{LABELS[sp]} {100 * rel_out[b, k]:.1f}%' for k, sp in enumerate(ERROR_SPECIES)),
                fontsize=12)
            fig.tight_layout()
            fig.savefig(prof_dir / f'{name}.png', dpi=120)
            plt.close(fig)
        print(f'\nWrote {len(names)} profile plots to {prof_dir}')

    print(f'Wrote evaluation to {out_dir}')
    if args.show:
        plt.show()


if __name__ == '__main__':
    main()
