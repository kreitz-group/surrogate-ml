"""
Reactor profile data read from the methanation-model repo.

Ni/SiO2 profile reactor (Küchen), z in m, one reactor geometry for all conditions:

    generated     results/NiSiO2_generated_conditions_mechanism_4758.h5
                  200 isothermal conditions simulated with the best-fit mechanism 4758
                  (inlets in data/NiSiO2_generated_conditions.csv), 201 axial points each.
    experimental  data/Kuchen_Experimental_data/exp_{0..23}_data.csv
                  24 measured profiles with a measured axial temperature profile.
    experimental_sim  results/NiSiO2_24_conditions.h5, group exp_<n>_on_NiSiO2/mechanism_4758
                  mechanism 4758 simulated at the 24 experimental conditions (measured inlet
                  and measured T(z) imposed), 201 axial points each. Same condition names
                  (exp_<n>) as 'experimental', so the same --split-seed gives the same split.

Ni/Al2O3 catalytic plate reactor, 100 series (Hernandez), 26 experiments exp_101..exp_127
(no 103). Catalyst mass, coated length and flow differ between experiments, so z is the
normalized position along the catalyst, zeta = (x - x_0) / (x_end - x_0), and every condition
carries its own catalyst area:
    series100_sim  results/100_series_simulation_results_2/Exp_<n>.0/mechanism_303_output.csv
                  the overall best-fit mechanism of the '_2' runs (find_best_matches.csv there),
                  201 axial points each. The mass-distribution runs are not used.
    series100_experimental  data/NI_ALO Experimental Data/exp_<n>_data.csv
                  the measured profiles, 21-74 points each at experiment-specific positions
                  (observation mask). Same condition names (exp_<n>) as series100_sim.

Ni/Al2O3, all series 100-500 in one dataset (66 experiments, same files, same plate reactor
model: the Cantera templates of the five series are identical):
    al2o3_experimental  data/NI_ALO Experimental Data/exp_{1..5}xx_data.csv
                  100: CO2 feed (26), 200: CO2 + ~20% CH4 (5), 300: CO2 + 0.5-18% CH4, less Ar (7),
                  400: CO feed, CO2 < 0.5% (17), 500: mixed CO/CO2 feed (11). 17-74 points each.
                  split_conditions splits each series on its own (see there), so the 100 series
                  gets the same train / val / test as series100_experimental.

All are turned into a ProfileData: inlet molar flows, pressure, a temperature profile T(z),
the catalyst area per unit z, and the observed mole fractions at the measured axial positions.

The reactor constants mirror the methanation-model Cantera models (Ni/SiO2:
scripts/methanation_on_NI_SIO/modeling/Simulation_Methods.py; Ni/Al2O3: the 100 series
template.profile_simulation_at_first_point), so the learned source terms have the same units
and basis as Cantera's surface net production rates for that reactor model (mol per m^2 of Ni
per s).
"""

import math
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import pandas as pd
import torch

# gas species carried in the reactor state; the reactive ones come first, the last slot is the
# inert: N2 for Ni/SiO2, Ar for the Ni/Al2O3 datasets (named in ProfileData.meta['inert'])
SPECIES = ['CH4', 'CO2', 'CO', 'H2', 'H2O', 'N2']
REACTIVE = ['CH4', 'CO2', 'CO', 'H2', 'H2O']
INERT = 'N2'

# names used by the mechanism / HDF5 profile columns
MECH_NAMES = {'CH4': 'CH4(1)', 'CO2': 'CO2(2)', 'CO': 'CO(5)', 'H2': 'H2(4)', 'H2O': 'H2O(3)', 'N2': 'N2'}

DEFAULT_DATA_ROOT = Path('/home/austin/methanation-model')

ONE_ATM = 101325.0  # Pa
R_GAS = 8.314462618  # J / mol / K


@dataclass(frozen=True)
class Reactor:
    """Profile reactor geometry and loading, as in Simulation_Methods.profile_simulation."""

    d_reactor: float = 4e-3  # m
    d_capillary: float = 0.7e-3  # m
    length: float = 45e-3  # m
    ghsv: float = 8850.0  # 1/h at STP
    ni_specific_area: float = 14.0  # m^2 Ni / g catalyst
    cat_mass: float = 0.4  # g
    porosity: float = 0.4
    n_cstr: int = 201  # Cantera's CSTR chain (only used to place the generated profile points)

    @property
    def area(self):
        return math.pi / 4.0 * (self.d_reactor ** 2 - self.d_capillary ** 2)

    @property
    def total_molar_flow(self):
        """mol/s. Cantera sets the mass flow from the STP volume flow at 273 K and 1 atm."""
        vdot = self.ghsv * self.area * self.length / 3600.0
        return ONE_ATM * vdot / (R_GAS * 273.0)

    @property
    def cat_area_per_length(self):
        """m^2 Ni per m of bed. Cantera scales the catalyst area by the porosity (rvol = A dz eps)."""
        return self.ni_specific_area * self.cat_mass * self.porosity / self.length


@dataclass
class ProfileData:
    """
    The reactor solves dn/dz = a_cat * s along z, from the inlet n_in at z = 0. For the Ni/SiO2
    data z is in m and a_cat in m^2 Ni per m; for the Ni/Al2O3 data z is the normalized position
    along the catalyst (0 to 1) and a_cat the total Ni area in m^2.
    """

    names: list  # condition labels
    n_in: torch.Tensor  # (B, S) inlet molar flows [mol/s], order SPECIES
    P_atm: torch.Tensor  # (B,) pressure [atm]
    z_T: torch.Tensor  # (K,) positions of the temperature profile, shared
    T: torch.Tensor  # (B, K) temperature profile [K]
    z_obs: torch.Tensor  # (O,) observed positions, shared, increasing, > 0
    y_obs: torch.Tensor  # (B, O, S) observed mole fractions (NaN where mask is False)
    a_cat: torch.Tensor  # (B,) Ni area per unit z
    mask: torch.Tensor = None  # (B, O) bool, True where observed; None = every point observed
    z_start: torch.Tensor = None  # (B,) physical position of z = 0 [m]; None = 0
    z_scale: torch.Tensor = None  # (B,) metres per unit z; None = z is already in m
    meta: dict = field(default_factory=dict)

    def __len__(self):
        return len(self.names)

    def subset(self, idx):
        idx = list(idx)
        t = torch.as_tensor(idx, dtype=torch.long)
        pick = lambda x: None if x is None else x[t]
        return ProfileData([self.names[i] for i in idx], self.n_in[t], self.P_atm[t], self.z_T,
                           self.T[t], self.z_obs, self.y_obs[t], self.a_cat[t], pick(self.mask),
                           pick(self.z_start), pick(self.z_scale), dict(self.meta))

    def to(self, device=None, dtype=None):
        conv = lambda x: None if x is None else x.to(device=device, dtype=dtype)
        mask = None if self.mask is None else self.mask.to(device=device)
        return ProfileData(self.names, conv(self.n_in), conv(self.P_atm), conv(self.z_T), conv(self.T),
                           conv(self.z_obs), conv(self.y_obs), conv(self.a_cat), mask,
                           conv(self.z_start), conv(self.z_scale), dict(self.meta))

    def observed(self):
        """(B, O) bool mask of the observed points (all True without a mask)."""
        if self.mask is None:
            return torch.ones(self.y_obs.shape[:2], dtype=torch.bool, device=self.y_obs.device)
        return self.mask

    def last_index(self):
        """(B,) index into z_obs of each condition's last observed point (its outlet)."""
        m = self.observed()
        O = m.shape[1]
        return O - 1 - torch.flip(m, dims=[1]).int().argmax(dim=1)

    def outlet(self, y=None):
        """(B, S) values of y (default y_obs, shape (B, O, S)) at each condition's last observed point."""
        y = self.y_obs if y is None else y
        y = torch.as_tensor(y)
        return y[torch.arange(len(self)), self.last_index().to(y.device)]

    def z_mm(self):
        """(B, O) physical axial positions of z_obs in mm."""
        z = self.z_obs.reshape(1, -1).expand(len(self), -1)
        if self.z_scale is not None:
            z = z * self.z_scale.reshape(-1, 1)
        if self.z_start is not None:
            z = z + self.z_start.reshape(-1, 1)
        return z * 1e3


def _as_tensor(x):
    return torch.as_tensor(np.asarray(x, dtype=np.float64))


def _inlet_flows(x_in, reactor):
    x_in = np.asarray(x_in, dtype=np.float64)
    x_in = x_in / x_in.sum(axis=-1, keepdims=True)
    return x_in * reactor.total_molar_flow


def _read_profile(ds, key):
    """Mole fractions (201, S) of one Cantera CSTR-chain profile stored in the HDF5 files."""
    prof = pd.DataFrame(ds[:], columns=list(ds.attrs['columns']))
    y = prof[[MECH_NAMES[s] for s in SPECIES]].to_numpy()
    return y / y.sum(axis=1, keepdims=True)


def _cstr_positions(n_points, reactor):
    """Tank n's outlet sits at (n + 1) L/200 in plug-flow terms (Cantera writes it at n L/200)."""
    dz = reactor.length / (reactor.n_cstr - 1)
    return (np.arange(n_points) + 1) * dz


def _stride_keep(n_points, obs_stride):
    return np.unique(np.r_[np.arange(obs_stride - 1, n_points, obs_stride), n_points - 1])


def load_generated(data_root=DEFAULT_DATA_ROOT, reactor=Reactor(), mechanism=4758, obs_stride=1):
    """
    Profiles of the best-fit mechanism at the 200 generated conditions.

    The Cantera run feeds the composition in NiSiO2_generated_conditions.csv into a chain of
    201 CSTRs of length L/200 and records the outlet of tank n at 'Distance' n L/200. The
    outlet of tank n sits at (n + 1) L/200 in plug-flow terms, which is where it is placed here.
    """

    data_root = Path(data_root)
    cond = pd.read_csv(data_root / 'data' / 'NiSiO2_generated_conditions.csv')
    h5_file = data_root / 'results' / f'NiSiO2_generated_conditions_mechanism_{mechanism}.h5'

    import h5py

    names, x_in, P_atm, T, y_obs = [], [], [], [], []
    n_points = None

    with h5py.File(h5_file, 'r') as f:
        for _, row in cond.iterrows():
            key = f'condition_{int(row["condition"])}/mechanism_{mechanism}'
            if key not in f:  # failed simulations are missing from the file
                continue

            y = _read_profile(f[key], key)
            if n_points is None:
                n_points = len(y)
            elif len(y) != n_points:
                raise ValueError(f'{key} has {len(y)} points, expected {n_points}')
            y_obs.append(y)

            names.append(f'condition_{int(row["condition"])}')
            x_in.append(row[SPECIES].to_numpy(dtype=float))
            P_atm.append(row['p'] * 1e5 / ONE_ATM)
            T.append(float(row['Temp']))

    z_all = _cstr_positions(n_points, reactor)
    keep = _stride_keep(n_points, obs_stride)

    T = np.asarray(T)
    return ProfileData(
        names=names,
        n_in=_as_tensor(_inlet_flows(np.asarray(x_in), reactor)),
        P_atm=_as_tensor(P_atm),
        z_T=_as_tensor([0.0, z_all[-1]]),
        T=_as_tensor(np.stack([T, T], axis=1)),
        z_obs=_as_tensor(z_all[keep]),
        y_obs=_as_tensor(np.stack(y_obs)[:, keep, :]),
        a_cat=_as_tensor(np.full(len(names), reactor.cat_area_per_length)),
        meta={'dataset': 'generated', 'mechanism': mechanism, 'obs_stride': obs_stride, 'inert': 'N2'},
    )


def load_experimental(data_root=DEFAULT_DATA_ROOT, reactor=Reactor(), n_experiments=24):
    """
    The 24 Küchen profiles. As in the Cantera simulations of these experiments, the measured
    composition at z = 0 is the inlet, and the measured temperature profile is imposed.
    """

    data_dir = Path(data_root) / 'data' / 'Kuchen_Experimental_data'

    names, x_in, P_atm, T, y_obs = [], [], [], [], []
    z_ref = None

    for n in range(n_experiments):
        df = pd.read_csv(data_dir / f'exp_{n}_data.csv').sort_values('z')
        z = df['z'].to_numpy(dtype=float) * 1e-3

        if z_ref is None:
            z_ref = z
        elif not np.allclose(z, z_ref):
            raise ValueError(f'exp_{n} is measured at different positions than exp_0')

        y = df[SPECIES].to_numpy(dtype=float)
        y = y / y.sum(axis=1, keepdims=True)

        names.append(f'exp_{n}')
        x_in.append(y[0])
        y_obs.append(y[1:])
        P_atm.append(df['p'].iloc[0] * 1e5 / ONE_ATM)
        T.append(df['Temp'].to_numpy(dtype=float))

    return ProfileData(
        names=names,
        n_in=_as_tensor(_inlet_flows(np.asarray(x_in), reactor)),
        P_atm=_as_tensor(P_atm),
        z_T=_as_tensor(z_ref),
        T=_as_tensor(np.stack(T)),
        z_obs=_as_tensor(z_ref[1:]),
        y_obs=_as_tensor(np.stack(y_obs)),
        a_cat=_as_tensor(np.full(len(names), reactor.cat_area_per_length)),
        meta={'dataset': 'experimental', 'inert': 'N2'},
    )


def load_experimental_sim(data_root=DEFAULT_DATA_ROOT, reactor=Reactor(), mechanism=4758, obs_stride=1,
                          n_experiments=24):
    """
    Mechanism 4758 simulated at the 24 Küchen conditions (simulate_5000_mechanisms_24_conditions.py).

    The simulation feeds the measured z = 0 composition into the 201-CSTR chain and sets each
    tank to the measured temperature interpolated at its position, so the inlet and T(z) here are
    taken from the experimental files exactly as in load_experimental. Only the observations
    differ: noise-free simulated profiles at 201 points instead of 23 measured points.
    """

    data_root = Path(data_root)
    exp_dir = data_root / 'data' / 'Kuchen_Experimental_data'
    h5_file = data_root / 'results' / 'NiSiO2_24_conditions.h5'

    import h5py

    names, x_in, P_atm, T, y_obs = [], [], [], [], []
    z_ref, n_points = None, None

    with h5py.File(h5_file, 'r') as f:
        for n in range(n_experiments):
            key = f'exp_{n}_on_NiSiO2/mechanism_{mechanism}'
            if key not in f:  # failed simulations are missing from the file
                print(f'Warning: {key} not in {h5_file.name}, skipping exp_{n}')
                continue

            y = _read_profile(f[key], key)
            if n_points is None:
                n_points = len(y)
            elif len(y) != n_points:
                raise ValueError(f'{key} has {len(y)} points, expected {n_points}')

            df = pd.read_csv(exp_dir / f'exp_{n}_data.csv').sort_values('z')
            z = df['z'].to_numpy(dtype=float) * 1e-3
            if z_ref is None:
                z_ref = z
            elif not np.allclose(z, z_ref):
                raise ValueError(f'exp_{n} is measured at different positions than exp_0')

            names.append(f'exp_{n}')
            x_in.append(df[SPECIES].to_numpy(dtype=float)[0])
            P_atm.append(df['p'].iloc[0] * 1e5 / ONE_ATM)
            T.append(df['Temp'].to_numpy(dtype=float))
            y_obs.append(y)

    keep = _stride_keep(n_points, obs_stride)
    return ProfileData(
        names=names,
        n_in=_as_tensor(_inlet_flows(np.asarray(x_in), reactor)),
        P_atm=_as_tensor(P_atm),
        z_T=_as_tensor(z_ref),
        T=_as_tensor(np.stack(T)),
        z_obs=_as_tensor(_cstr_positions(n_points, reactor)[keep]),
        y_obs=_as_tensor(np.stack(y_obs)[:, keep, :]),
        a_cat=_as_tensor(np.full(len(names), reactor.cat_area_per_length)),
        meta={'dataset': 'experimental_sim', 'mechanism': mechanism, 'obs_stride': obs_stride, 'inert': 'N2'},
    )


# ---------------------------------------------------------------------------------------------
# Ni/Al2O3 catalytic plate reactor, 100 series
# ---------------------------------------------------------------------------------------------

SERIES100_DIR = Path('data') / 'NI_ALO Experimental Data'
SERIES100_SIM_DIR = Path('results') / '100_series_simulation_results_2'
SERIES100_MECHANISM = 303  # lowest summed WMAPE in results/100_series_simulation_results_2/find_best_matches.csv

# mass-fraction columns of the experimental files (H2O* is computed by the experimenters, not measured)
SERIES100_Y_COLUMNS = {'CH4': 'Y(2) CH4', 'CO2': 'Y(4) CO2', 'CO': 'Y(3) CO', 'H2': 'Y(1) H2',
                       'H2O': 'Y(5) H2O*', 'N2': ' Ar'}
# mechanism column of each SPECIES slot in the Ni/Al2O3 simulations (Ar in the inert slot)
SERIES100_MECH_NAMES = {**MECH_NAMES, 'N2': 'Ar'}
# molar masses [g/mol] of the SPECIES slots for the Ni/Al2O3 data (inert slot = Ar)
SERIES100_MW = {'CH4': 16.04246, 'CO2': 44.0095, 'CO': 28.0101, 'H2': 2.01588, 'H2O': 18.01528, 'N2': 39.948}


@dataclass(frozen=True)
class PlateReactor:
    """
    Constants of the 100 series Cantera model (template.profile_simulation_at_first_point).

    The simulation starts at the first measured point, feeding its measured composition, and
    spreads the whole catalyst mass evenly from there to 'End Point [m]' (porosity 1, no
    mass-distribution correction). Per condition, from the experimental file:
        total molar flow  = 'Flow Rate [mln/min]' at T_std, P_std (Cantera sets the mass flow
                            from the gas density at 273 K and 1e5 Pa)
        Ni area           = ni_specific_area * 'Cat Mass [mg]'
        coated length     = 'End Point [m]' - first 'X-position [m]'
    """

    ni_specific_area: float = 23.1  # m^2 Ni / g catalyst
    T_std: float = 273.0  # K
    P_std: float = 1e5  # Pa
    n_cstr: int = 201

    def total_molar_flow(self, flow_mln_min):
        """mol/s"""
        return flow_mln_min * 1e-6 / 60.0 * self.P_std / (R_GAS * self.T_std)

    def ni_area(self, cat_mass_mg):
        """m^2"""
        return self.ni_specific_area * cat_mass_mg * 1e-3


def _mass_to_mole(Y):
    """Mole fractions (..., S) from mass fractions in SPECIES order (inert slot = Ar)."""
    x = np.asarray(Y, dtype=np.float64) / np.array([SERIES100_MW[s] for s in SPECIES])
    return x / x.sum(axis=-1, keepdims=True)


AL2O3_SERIES = (1, 2, 3, 4, 5)  # hundreds digit of the experiment numbers, 100-500 series


def al2o3_experiments(data_root=DEFAULT_DATA_ROOT, series=AL2O3_SERIES):
    """Experiment numbers of the given Ni/Al2O3 series (e.g. (1,) = 101-127), from the files present."""
    files = (Path(data_root) / SERIES100_DIR).glob('exp_[0-9][0-9][0-9]_data.csv')
    return sorted(n for n in (int(f.name.split('_')[1]) for f in files) if n // 100 in series)


def series100_experiments(data_root=DEFAULT_DATA_ROOT):
    """Experiment numbers of the 100 series, from the files present (101-127, there is no 103)."""
    return al2o3_experiments(data_root, series=(1,))


def series_of(name):
    """Series (hundreds digit) of a Ni/Al2O3 condition name 'exp_<n>', e.g. 4 for exp_412."""
    return int(name.split('_')[1]) // 100


def _series100_condition(data_root, n, plate):
    """Experimental file of exp_<n> (sorted by position) and its reactor quantities."""
    df = pd.read_csv(Path(data_root) / SERIES100_DIR / f'exp_{n}_data.csv').sort_values('X-position [m]')
    row = df.iloc[0]
    x = df['X-position [m]'].to_numpy(dtype=float)
    x_end = float(row['End Point [m]'])
    y = _mass_to_mole(df[[SERIES100_Y_COLUMNS[s] for s in SPECIES]].to_numpy(dtype=float))
    return df, {
        'x': x,
        'x0': x[0],
        'length': x_end - x[0],
        'y': y,  # measured mole fractions, first row = inlet of the model
        'n_in': y[0] * plate.total_molar_flow(float(row['Flow Rate [mln/min]'])),
        'A': plate.ni_area(float(row['Cat Mass [mg]'])),
        'T': float(row['Tcat [K]']),
        'P_atm': float(row['Press [barabs]']) * 1e5 / ONE_ATM,
    }


def _series100_profile(conds, names, T, keep_z, y_obs, mask, meta):
    T = np.asarray(T)
    return ProfileData(
        names=names,
        n_in=_as_tensor(np.stack([c['n_in'] for c in conds])),
        P_atm=_as_tensor([c['P_atm'] for c in conds]),
        z_T=_as_tensor([0.0, keep_z[-1]]),
        T=_as_tensor(np.stack([T, T], axis=1)),
        z_obs=_as_tensor(keep_z),
        y_obs=_as_tensor(y_obs),
        a_cat=_as_tensor([c['A'] for c in conds]),
        mask=None if mask is None else torch.as_tensor(mask),
        z_start=_as_tensor([c['x0'] for c in conds]),
        z_scale=_as_tensor([c['length'] for c in conds]),
        meta={**meta, 'inert': 'Ar', 'z': 'normalized position along the catalyst'},
    )


def load_series100_sim(data_root=DEFAULT_DATA_ROOT, plate=PlateReactor(), mechanism=SERIES100_MECHANISM,
                       obs_stride=1):
    """
    A mechanism (default the best fit, 303) simulated at the 26 Ni/Al2O3 100-series conditions,
    from the '_2' runs (Simulate_5000_mechanisms_100_series_2.py, isothermal at Tcat).

    The CSTR chain records tank n at x_0 + n L/200 (L = coated length); its outlet sits at
    zeta = (n + 1)/200 in plug-flow terms, which is where it is placed here (as for Ni/SiO2).
    The inlet is the measured composition at x_0, as fed to the simulation.
    """

    data_root = Path(data_root)
    names, conds, T, y_obs = [], [], [], []
    n_points = None

    for n in series100_experiments(data_root):
        sim_file = data_root / SERIES100_SIM_DIR / f'Exp_{n}.0' / f'mechanism_{mechanism}_output.csv'
        if not sim_file.exists():  # failed simulations have no output file
            print(f'Warning: {sim_file} not found, skipping exp_{n}')
            continue

        _, c = _series100_condition(data_root, n, plate)
        sim = pd.read_csv(sim_file)
        if n_points is None:
            n_points = len(sim)
        elif len(sim) != n_points:
            raise ValueError(f'{sim_file} has {len(sim)} points, expected {n_points}')

        # check the reading of the simulation's geometry: tank n at x_0 + n L / (n_cstr - 1)
        dist = sim['Distance (mm)'].to_numpy() * 1e-3
        expected = c['x0'] + np.arange(n_points) * c['length'] / (plate.n_cstr - 1)
        if not np.allclose(dist, expected, atol=1e-9):
            raise ValueError(f'{sim_file}: positions do not match the experimental file')

        names.append(f'exp_{n}')
        conds.append(c)
        T.append(c['T'])
        y_obs.append(_mass_to_mole(sim[[SERIES100_MECH_NAMES[s] for s in SPECIES]].to_numpy(dtype=float)))

    z_all = (np.arange(n_points) + 1) / (plate.n_cstr - 1)
    keep = _stride_keep(n_points, obs_stride)
    return _series100_profile(conds, names, T, z_all[keep], np.stack(y_obs)[:, keep, :], None,
                              {'dataset': 'series100_sim', 'mechanism': mechanism, 'obs_stride': obs_stride})


def load_series100_experimental(data_root=DEFAULT_DATA_ROOT, plate=PlateReactor()):
    """The 26 measured Ni/Al2O3 100-series profiles (see load_al2o3_experimental)."""
    return load_al2o3_experimental(data_root, plate, series=(1,), dataset='series100_experimental')


def load_al2o3_experimental(data_root=DEFAULT_DATA_ROOT, plate=PlateReactor(), series=AL2O3_SERIES,
                            dataset='al2o3_experimental'):
    """
    Measured Ni/Al2O3 profiles of the given series (default all, 100-500). As in the '_2'
    simulations, the first measured point is the inlet (zeta = 0) and the catalyst spans it to
    'End Point [m]' (zeta = 1, which is the last measured point in every file). The experiments
    are measured at different positions, so z_obs is the union of all of them and the mask marks
    each condition's own points.
    """

    names, conds, T = [], [], []
    for n in al2o3_experiments(data_root, series):
        _, c = _series100_condition(data_root, n, plate)
        c['zeta'] = (c['x'][1:] - c['x0']) / c['length']
        names.append(f'exp_{n}')
        conds.append(c)
        T.append(c['T'])

    z_union = np.unique(np.round(np.concatenate([c['zeta'] for c in conds]), 12))
    y_obs = np.full((len(conds), len(z_union), len(SPECIES)), np.nan)
    mask = np.zeros((len(conds), len(z_union)), dtype=bool)
    for b, c in enumerate(conds):
        k = np.searchsorted(z_union, np.round(c['zeta'], 12))
        y_obs[b, k] = c['y'][1:]
        mask[b, k] = True

    meta = {'dataset': dataset}
    if len(series) > 1:
        meta.update(series=list(series), split_by='series')
    return _series100_profile(conds, names, T, z_union, y_obs, mask, meta)


# ---------------------------------------------------------------------------------------------

DATASETS = ['generated', 'experimental', 'experimental_sim', 'series100_sim', 'series100_experimental',
            'al2o3_experimental']
SIO2_DATASETS = ['generated', 'experimental', 'experimental_sim']
AL2O3_DATASETS = ['series100_sim', 'series100_experimental', 'al2o3_experimental']
EXPERIMENTAL_DATASETS = ['experimental', 'series100_experimental', 'al2o3_experimental']


def load(dataset, data_root=DEFAULT_DATA_ROOT, reactor=Reactor(), obs_stride=1):
    """
    Load a dataset by name. obs_stride (every n-th axial point) only applies to the simulated ones.
    reactor (the Ni/SiO2 geometry) is ignored by the Ni/Al2O3 datasets, which take theirs from the files.
    """
    if dataset == 'generated':
        return load_generated(data_root, reactor, obs_stride=obs_stride)
    if dataset == 'experimental':
        return load_experimental(data_root, reactor)
    if dataset == 'experimental_sim':
        return load_experimental_sim(data_root, reactor, obs_stride=obs_stride)
    if dataset == 'series100_sim':
        return load_series100_sim(data_root, obs_stride=obs_stride)
    if dataset == 'series100_experimental':
        return load_series100_experimental(data_root)
    if dataset == 'al2o3_experimental':
        return load_al2o3_experimental(data_root)
    raise ValueError(f'unknown dataset {dataset!r}')


def split_indices(n, fractions=(0.6, 0.2, 0.2), seed=0):
    """Random split of the conditions (not of the axial points) into train / val / test."""
    perm = np.random.default_rng(seed).permutation(n)
    n_train = int(round(fractions[0] * n))
    n_val = int(round(fractions[1] * n))
    return (sorted(perm[:n_train].tolist()), sorted(perm[n_train:n_train + n_val].tolist()),
            sorted(perm[n_train + n_val:].tolist()))


def split_conditions(data, fractions=(0.6, 0.2, 0.2), seed=0):
    """
    Train / val / test indices of a ProfileData. Single-series datasets: split_indices. Datasets
    with meta['split_by'] == 'series' (al2o3_experimental): every series is split on its own with
    split_indices and the same seed, so each series is represented in train, val and test in the
    proportions given, and a series gets the split it would get as a dataset of its own (the 100
    series part equals the series100_experimental split).
    """
    if data.meta.get('split_by') != 'series':
        return split_indices(len(data), fractions, seed)

    groups = np.array([series_of(name) for name in data.names])
    out = ([], [], [])
    for g in sorted(set(groups.tolist())):
        members = np.flatnonzero(groups == g)
        for part, idx in zip(out, split_indices(len(members), fractions, seed)):
            part.extend(members[idx].tolist())
    return tuple(sorted(part) for part in out)
