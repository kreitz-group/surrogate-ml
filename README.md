# surrogate-ml

Repo for the generation of the kinetic data for a surrogate microkinetic model using ML.

Steady-state surface coverages and reaction rates for CO2 methanation are computed with Cantera (mechanism `File_1230`) across a Sobol sampled space of gas states along a methanation reactor: CO2/H2/Ar feeds, CO2 conversion and CH4 selectivity, plus small off-balance amounts of CO, CH4 and H2O.

The repo also contains a +/- ExpNet neural kinetic model (Döppel et al. 2026) trained directly on profile-reactor data from the `methanation-model` repo: the Ni/SiO2 profile reactor and the Ni/Al2O3 catalytic plate reactor (the 100 series, or all series 100-500 in one model). See [Neural kinetics from reactor profiles](#neural-kinetics-from-reactor-profiles---expnet).

## Repository overview

```text
surrogate-ml/
|-- data/
|   `-- mechanism_files/
|       |-- File_1230/                       mechanism used for the current data set
|       |   |-- chem.yaml                   mechanism without coverage dependence
|       |   |-- chem_covdep.yaml            coverage-dependent mechanism (Cantera 2.6 syntax)
|       |   `-- chem_covdep_formatted.yaml  same, formatted for Cantera 4.0 (used by the scripts)
|       `-- File_303/                        mechanism of the earlier data set
|           |-- chem_covdep.yaml
|           `-- chem_covdep_formatted.yaml
|-- results/
|   |-- sobol_methanation/
|   |   |-- sobol_points.csv                sampled gas states (2^16 points)
|   |   |-- sobol_parameter_space.png       overview of the sampled parameters
|   |   |-- plots/                          composition scatter plots and rate heat maps
|   |   `-- test1024/                       the 1024-point test set and its plots
|   |-- ML_data/
|   |   |-- rates_coverages_1230.csv.gz     simulation output / ML training data (File_1230)
|   |   `-- rates_coverages.csv.gz          earlier data set (File_303, CO2/H2/Ar feeds only)
|   `-- expnet/                             trained +/- ExpNet runs (see below)
|-- expnet/                                 +/- ExpNet package (model, reactor, data, training)
|-- scripts/
|   |-- generate_sobol_methanation.py
|   |-- calc_rates_coverages.py
|   |-- plot_sampling_rates.py
|   |-- generate_sobol_dirichlet.py         earlier, broad Dirichlet sampling of the compositions
|   |-- train_expnet.py
|   |-- evaluate_expnet.py
|   |-- evaluate_expnet_generated.py
|   |-- evaluate_expnet_experimental_sim.py
|   |-- run_expnet_all.sh
|   `-- expnet_cantera_source_terms.py
|-- environment.yaml
|-- LICENSE
`-- README.md
```

All paths in the scripts are resolved relative to the repository root, so the scripts can be run from any directory. The `results/` subdirectories are created by the scripts when they are run.

## Environment setup

The scripts are written in Python and rely on Cantera. The recommended way to reproduce the software environment for this repository is with the provided Conda environment file.

Create the environment with:

```bash
conda env create -f environment.yaml
```

Then activate it:

```bash
conda activate ct-4.0
```

The environment name is defined by the `name:` field inside `environment.yaml`.

This project uses a developer version of Cantera: Cantera 4.0. After creating and activating the Conda environment, Cantera should be compiled from source and installed into that environment by following the official Cantera documentation:

- [Cantera installation guide](https://cantera.org/dev/develop/index.html)

## Workflow

### 1. Generate the gas states

```bash
python scripts/generate_sobol_methanation.py                  # 2^10 = 1024 points, for a quick test
python scripts/generate_sobol_methanation.py --log2-points 16 # 2^16 = 65,536 points, the full data set
```

The points are taken from an 8-dimensional, Owen-scrambled Sobol sequence (`scipy.stats.qmc.Sobol`, seed 42). The sequence is low-discrepancy in its 8 coordinates, not in the mole fractions, which follow from them as below. The first 2^10 points of the full set are the 1024-point test set. Each point is built in three steps:

1. **Feed.** Temperature, feed CO2 mole fraction and feed H2/CO2 ratio, with Ar as the balance. At high H2/CO2 the upper CO2 bound shrinks to 1/(1 + H2/CO2) so that the feed sums to 1; most feeds with 20-30% CO2 therefore have a low H2/CO2.
2. **Reactor state.** A CO2 conversion X and a CO selectivity 1 - S are turned into a composition with the stoichiometry of RWGS (CO2 + H2 -> CO + H2O, fraction 1 - S of the converted CO2) and Sabatier (CO2 + 4 H2 -> CH4 + 2 H2O, fraction S). X is capped at 99% of the value at which H2 runs out. The CO selectivity is sampled log-uniformly over a low range, so most states lie on the methanation side with little CO, as on Ni.
3. **Off-balance noise.** CO, CH4 and H2O are added independently and the mixture is renormalized, so the data also covers states not reachable from a pure CO2/H2 feed. The added CO is sampled log-uniformly, which resolves the low-CO states in which the surface switches from nearly free of CO* to CO*-covered.

| Parameter | Range | Sampling | Option |
|---|---|---|---|
| Temperature | 200 – 500 °C | uniform | `--temperature` |
| Feed CO2 mole fraction | 0.10 – 0.30 (upper bound 1/(1 + H2/CO2)) | uniform | `--x-co2-feed` |
| Feed H2/CO2 | 0.5 – 8 | uniform | `--h2-co2-ratio` |
| CO2 conversion | 0 – 0.99 X_max | uniform | |
| CO selectivity | 0.001 – 0.3 | log-uniform | `--co-selectivity` |
| Added CO | 1e-6 – 1e-2 | log-uniform | `--co-noise` |
| Added CH4, added H2O | 0 – 0.05 each | uniform | `--noise-max` |
| C2H6 | 0 | — | |

The pressure (3 bar) is set in the simulations, step 2 below. C2H6 is kept as a column of zeros, as it is rarely observed in methanation; the two ethane C-C cleavage reactions are also commented out of `File_1230/chem_covdep.yaml` because of their energetics.

The points are written to `results/sobol_methanation/sobol_points.csv` with columns `Temperature`, `H2`, `CO2`, `CH4`, `CO`, `H2O`, `C2H6`, `Ar` (mole fractions), and the sampled `feed_x_CO2`, `feed_H2_CO2_ratio`, `feed_x_Ar`, `CO2_conversion` and `CH4_selectivity`. An overview plot is saved alongside.

The earlier sampler, `scripts/generate_sobol_dirichlet.py`, draws all seven mole fractions from a symmetric Dirichlet(0.3) distribution over the whole composition simplex at 220-300 °C, and writes to `results/sobol_dirichlet/`. It covers a much broader space than is relevant for methanation.

### 2. Run the microkinetic simulations

```bash
python scripts/calc_rates_coverages.py
```

For each sampled point, the surface phase of the mechanism (`--mechanism`, default `1230`, i.e. `data/mechanism_files/File_1230/chem_covdep_formatted.yaml`) is set to the given temperature and gas composition at 3 bar and advanced to steady-state coverages. The gas composition is held fixed, so the rates are those of a differential reactor at that gas state with the surface at pseudo-steady state; the gas is not equilibrated. Conditions are run in parallel with a process pool (`--workers`, default all cores); each worker loads the mechanism once and resets the surface to its initial coverages before every condition, which keeps memory use bounded. Each row is written as it finishes to `results/ML_data/rates_coverages_<mechanism>.csv` (`--out` to change it), with `--digits` significant digits per value (default 8). The full 2^16 set takes about 2 minutes on 12 cores. Compress it before committing:

```bash
gzip -9 results/ML_data/rates_coverages_1230.csv
```

pandas reads the `.csv.gz` directly. Use `--points` to run another points file, e.g. `results/sobol_dirichlet/sobol_points.csv`.

Conditions where the steady-state solver fails are skipped, and the number of failed conditions is printed at the end of the run (none for the current data set).

### 3. Plot the sampled space and the rates

```bash
python scripts/plot_sampling_rates.py --rates results/ML_data/rates_coverages_1230.csv.gz --bins 20
```

This writes to `results/sobol_methanation/plots/`:

- `sampled_compositions.png` — each mole fraction against temperature, H2 against CO2 with lines of constant H2/CO2, and CH4 against CO
- `rate_heatmaps.png` — median CO and CH4 net formation rates, binned over temperature against local H2/CO2 and against CO mole fraction, on a signed log color scale (red formed, blue consumed)
- `ch4_vs_co_h2.png` — CH4 against CO and H2: mole fractions and the CH4 net formation rate, colored by temperature

### Output columns

Each row of `rates_coverages_<mechanism>.csv` contains:

- `Condition` — row index of the point in `sobol_points.csv` (skipped conditions leave gaps)
- `T (C)`, `P (bar)` — temperature and pressure
- `x_H2`, `x_CO2`, `x_CH4`, `x_CO`, `x_H2O`, `x_C2H6`, `x_Ar` — gas-phase mole fractions
- one column per surface species (e.g. `HX(8)`, `CO2X(9)`) — steady-state coverages
- `R<n>: <equation>` — net rate of progress of each reaction (kmol/m^2/s); `n` counts the reactions in the order Cantera loads them, so with reactions commented out of the mechanism it no longer matches the `# Reaction N` comments in the YAML
- `prod_<species>` — net production rate of each gas and surface species (kmol/m^2/s)

The earlier `results/ML_data/rates_coverages.csv.gz` (File_303) was computed with CO2/H2/Ar feeds only, so it holds the reactor-inlet state at zero conversion: without CO in the gas the surface carries almost no CO*, and CH4 forms about 7 orders of magnitude slower than CO. Its columns are `T (C)`, `P (bar)`, `H2_CO2_ratio`, `x_Ar` instead of the seven mole fractions.

## Neural kinetics from reactor profiles (+/- ExpNet)

`expnet/` implements the Exponential Scaling Formation Consumption Neural Network (+/- ExpNet) of Döppel, Kircher & Votsmeier, *Chem. Eng. J.* 535 (2026) 175101. The network learns CO2 methanation kinetics directly from the profile-reactor data in the `methanation-model` repo: the Ni/SiO2 profile reactor (Küchen) and the Ni/Al2O3 catalytic plate reactor (Hernandez, the 100 series or all series 100-500). It is trained as a neural ODE: the network supplies the source terms of a plug-flow reactor model, and the reactor is integrated and compared with the measured or simulated mole-fraction profiles.

### How it fits together

```text
methanation-model/                         surrogate-ml/
  results/NiSiO2_generated_..._4758.h5  ─┐
  data/NiSiO2_generated_conditions.csv  ─┼─> expnet/data.py ─> train_expnet.py ─> results/expnet/<dataset>/<tag>/
  data/Kuchen_Experimental_data/*.csv   ─┤                                             │
  results/100_series_simulation_results_2/ ┤                       evaluate_expnet.py <──┘
  data/NI_ALO Experimental Data/exp_1*  ─┘
```

| File | Purpose |
|---|---|
| `expnet/model.py` | The +/- ExpNet and the atom conservation (completion) matrix |
| `expnet/reactor.py` | Differentiable plug-flow reactor (Euler and dopri8 solvers), loss function |
| `expnet/data.py` | Reactor constants (Ni/SiO2 `Reactor`, Ni/Al2O3 `PlateReactor`) and the loaders for all six datasets |
| `expnet/train.py` | Staged training loop, saving and loading models |
| `scripts/train_expnet.py` | Command-line training, several seeds in parallel |
| `scripts/evaluate_expnet.py` | Metrics and plots for a trained run |
| `scripts/run_expnet_all.sh` | Trains and evaluates all three datasets in sequence (10 seeds each) |
| `scripts/evaluate_expnet_generated.py` | Tests any trained model on all 200 generated profiles and plots each one |
| `scripts/evaluate_expnet_experimental_sim.py` | Tests any trained model (default: the generated one) on the 24 experimental conditions simulated with mechanism 4758, with the measurements overlaid |
| `scripts/expnet_cantera_source_terms.py` | Mechanism 4758's true source terms, used to check the learned kinetics (uses Cantera) |

The scripts only **read** from `methanation-model`, which defaults to `/home/austin/methanation-model`. On another machine, pass `--data-root /path/to/methanation-model`.

### Method

- **Network** (paper Fig. 2): the inputs are T and the partial pressures of CH4, CO2, CO, H2 and H2O. They are transformed inside the network to 1/T and ln(p/1 atm), clipped to the training range and min-max scaled to [-1, 1]. A tanh hidden layer (50 nodes) follows, then two linear nodes per key species. These nodes are ln(formation rate) and ln(consumption rate), and the key species source term is `exp(ln r_fwd) - exp(ln r_bwd)`, so it can change sign.
- **Atom conservation layer:** `s = C · s_key`. C is the reduced column echelon form of the null space of the C/H/O atom-molecule matrix, with the key species **CO and CH4** first. The other species follow from atom conservation: `s_CO2 = -s_CO - s_CH4`, `s_H2 = -s_CO - 4 s_CH4`, `s_H2O = s_CO + 2 s_CH4`. N2 (Ni/SiO2) or Ar (Ni/Al2O3) is inert. The model has 554 trainable parameters.
- **Reactor model:** an isobaric PFR, `dṅ_i/dz = a_cat · s_i(T(z), p(z))`, with `a_cat` given per condition by the dataset. For Ni/SiO2 the geometry, GHSV, catalyst loading and porosity are copied from `methanation-model/.../Simulation_Methods.py` (z in m, `a_cat` in m² Ni per m). For Ni/Al2O3 they come from each experiment's file as in the 100 series Cantera model (see [Datasets](#datasets---dataset)): z is the normalized position along the catalyst (0-1) and `a_cat` the total Ni area in m². Either way `s` is in mol per m² Ni per s, on the same basis as Cantera's surface `net_production_rates` for that reactor. T(z) is constant for the generated and the Ni/Al2O3 data and the measured profile for the Küchen data.
- **Training** (paper Sec. 4.2): full batch, RMSprop with lr 1e-3. Explicit Euler is run with 1, 2, 4, ..., 128 control volumes for 1000 epochs each, and the best-validation parameters are restored after every stage. A final stage of 100 epochs uses dopri8 (torchdiffeq, rtol 1e-6, atol 1e-10, backpropagation through the solver). The loss is the weighted MSE of the mole fractions, with weights equal to 1 / the mean training mole fraction. **Because this is a profile reactor, the loss uses every measured axial point, not only the outlet.** Conditions are split 60/20/20 into train/val/test. 10 Xavier-normal initializations are trained, and the one with the lowest validation loss is kept.

Differences from the paper are deliberate and small: (1) a single RMSprop optimizer is kept for all stages, because resetting it caused a loss spike at each stage change; (2) the output bias starts at ln of a typical rate estimated from the training data instead of -10, because the units differ; (3) the loss uses the profile points as described above.

### Datasets (`--dataset`)

| name | source (in `methanation-model`) | conditions | points per profile |
|---|---|---|---|
| `generated` (default) | `results/NiSiO2_generated_conditions_mechanism_4758.h5` + `data/NiSiO2_generated_conditions.csv` | 200 (isothermal, simulated with mechanism 4758) | 201 |
| `experimental` | `data/Kuchen_Experimental_data/exp_*_data.csv` | 24 (measured, with T profile) | 23 after the z = 0 inlet |
| `experimental_sim` | `results/NiSiO2_24_conditions.h5` (`exp_<n>_on_NiSiO2/mechanism_4758`) | 24 (the experimental conditions, simulated with mechanism 4758) | 201 |
| `series100_sim` | `results/100_series_simulation_results_2/Exp_<n>.0/mechanism_303_output.csv` | 26 Ni/Al2O3 conditions (exp_101-127, no 103), simulated with mechanism 303 | 201 |
| `series100_experimental` | `data/NI_ALO Experimental Data/exp_1*_data.csv` | 26 (measured, isothermal) | 21-74 after the inlet, at experiment-specific positions |
| `al2o3_experimental` | `data/NI_ALO Experimental Data/exp_*_data.csv` | 66 Ni/Al2O3 experiments of all series 100-500 (measured, isothermal) | 17-74 after the inlet, at experiment-specific positions |

- For the generated data, Cantera's 201-CSTR chain outputs tank *n* at `Distance = n·L/200`. In plug-flow terms this point is at (n+1)·L/200, and that is where it is placed. The CSV composition is the inlet.
- For the experimental data, the measured composition at z = 0 is the inlet, as in the Cantera simulations of those experiments. H2O in those files is calculated as CO + 2·CH4, not measured, so its error is not independent of the CH4 and CO errors.
- `experimental_sim` uses the same inlets, measured temperature profiles and pressures as `experimental` (the simulation imposed them). Only the profiles differ: they are mechanism 4758's noise-free predictions at 201 points instead of the 23 measured points. The condition names are the same (`exp_<n>`), so the same `--split-seed` gives the same train/val/test experiments. Comparing a model trained on `experimental_sim` with one trained on `experimental` separates two effects: how much error comes from having only 24 conditions, and how much from measurement noise plus the mechanism not matching the experiments.
- `--obs-stride n` keeps every n-th point of a simulated dataset.

**Ni/Al2O3 100 series.** The model reproduces the `_2` Cantera runs (`Simulate_5000_mechanisms_100_series_2.py`, `template.profile_simulation_at_first_point`). The mass-distribution runs and the `Cat Dist ratio` column are not used.

- The reactor starts at the first measured point. Its measured composition is the inlet, and the whole `Cat Mass [mg]` × 23.1 m² Ni/g is spread evenly from there to `End Point [m]` (porosity 1). The total molar flow is `Flow Rate [mln/min]` at 273 K and 1e5 Pa, as in the Cantera model. The temperature is `Tcat [K]`, constant.
- The files give **mass fractions**. They are converted to mole fractions with the molar masses in `data.SERIES100_MW`. H2O (`Y(5) H2O*`) is calculated by the experimenters, not measured.
- Catalyst mass (72-113 mg), coated length (31-74 mm), flow (50-150 mln/min) and the measurement positions differ between experiments. So z is the normalized position ζ = (x − x₀)/(x_end − x₀), and each condition has its own `a_cat` (total Ni area). The plots and `predictions.csv` convert back to the real X-position in mm.
- `series100_sim` uses **mechanism 303**, which has the lowest summed error in `results/100_series_simulation_results_2/find_best_matches.csv`. Tank *n* of the CSTR chain is placed at ζ = (n+1)/200, as for Ni/SiO2.
- `series100_experimental` keeps each experiment's own measured points. The loss, the weights and the metrics use only those points (an observation mask over the union of all positions). The last measured point is at `End Point` in every file.
- Both datasets name their conditions `exp_<n>`, so the same `--split-seed` gives the same split (seed 0: train 101, 104, 105, 106, 108, 110, 112, 113, 114, 118, 121, 122, 123, 125, 126, 127; val 107, 109, 115, 119, 120; test 102, 111, 116, 117, 124).
- `evaluate_expnet_generated.py`, `evaluate_expnet_experimental_sim.py` and `expnet_cantera_source_terms.py` are Ni/SiO2 only. `run_expnet_all.sh` skips the cross-test on the generated profiles for the Ni/Al2O3 datasets.

**Ni/Al2O3, all series 100-500 in one model (`al2o3_experimental`).** The files of the 200-500 series have the same columns as the 100 series, and the Cantera templates of all five series are identical, so every experiment is loaded exactly as in `series100_experimental` (same reactor basis, mass-fraction conversion, normalized ζ and observation mask). 66 experiments, 2750 measured points over 891 distinct ζ positions:

| series | experiments | feed | T (°C) | p (bar) |
|---|---|---|---|---|
| 100 | 26 (101-127, no 103) | H2/CO2, little CH4/CO | 320-420 | 1.2-5.4 |
| 200 | 5 (201-205) | H2/CO2 + about 20% CH4 | 360-380 | 1.2 |
| 300 | 7 (301-307) | H2/CO2 + 0.5-18% CH4, 5-31% Ar | 340-360 | 1.2 |
| 400 | 17 (401-417) | **H2/CO**, CO2 < 0.5% | 340-420 | 1.2-4.0 |
| 500 | 11 (501-513, no 502, 510) | mixed H2/CO/CO2 | 340-420 | 1.2-2.7 |

- **The split is made within each series** (`data.split_conditions`): every series is split 60/20/20 on its own with `split_indices` and the same `--split-seed`. A random split over all 66 left the 400 series with only 8 of 17 runs in train and the 200 series without a val run. The 100-series part is therefore identical to the `series100_experimental` split, so the 100-series test errors of the two models can be compared directly. Seed 0 gives train 40, val 12, test 14: test = 102, 111, 116, 117, 124, 202, 301, 302, 402, 409, 415, 416, 503, 511; val = 107, 109, 115, 119, 120, 201, 306, 407, 410, 414, 512, 513.
- `evaluate_expnet.py` also writes `eval/metrics_by_series.csv` (errors per series and split) for this dataset.
- **Atom balances** (Ar basis, inlet to outlet): H rises 4-28% in every series, as in the 100 series. C stays within about ±4%. O balances exactly in the 100, 200, 300 and 500 series (H2O* comes from the O balance) but rises 2-17% in the 400 series. There H2O* = H2O_in + ΔCH4 (as if only CO + 3 H2 → CH4 + H2O happened), ignoring the water used by the water-gas shift that forms the CO2. The O balance would give ΔH2O = ΔCH4 − ΔCO2, 10-25% less. The atom-conserving model cannot match both 400-series H2O* and CO2, so expect its H2O to fall below the measured H2O* there. The CO2 "conversion" is negative in the 400 series (CO2 is formed from a feed with almost none), so judge the 400-series CO2 relative errors with that in mind.

### Setup

All commands are run from the repository root with the environment active:

```bash
conda activate ct-4.0
```

Training needs `torch` and `torchdiffeq`. Cantera is only needed for `expnet_cantera_source_terms.py`. If `torchdiffeq` is missing, install it without letting pip change the torch build:

```bash
pip install --no-deps torchdiffeq
```

### 1. Smoke test (about 10 seconds)

Run this first on any new machine to check the install and the data paths. The accuracy will be poor; it only checks that everything works.

```bash
python scripts/train_expnet.py --quick                          # generated data
python scripts/train_expnet.py --quick --dataset experimental
python scripts/train_expnet.py --quick --dataset series100_sim
python scripts/train_expnet.py --quick --dataset series100_experimental
python scripts/train_expnet.py --quick --dataset al2o3_experimental
```

Each run writes to `results/expnet/<dataset>/quick/`.

### 2. Train

On a laptop (one model, about 5-7 min):

```bash
python scripts/train_expnet.py --dataset generated --seeds 1 --threads 2 --tag mytest
```

On the server (the paper's protocol: 10 models with different random starts, best one kept):

```bash
python scripts/train_expnet.py --dataset generated    --seeds 10 --workers 10 --threads 1 --tag paper --data-root /path/to/methanation-model
python scripts/train_expnet.py --dataset experimental --seeds 10 --workers 10 --threads 1 --tag paper --data-root /path/to/methanation-model
python scripts/train_expnet.py --dataset experimental_sim --seeds 10 --workers 10 --threads 1 --tag paper --data-root /path/to/methanation-model
python scripts/train_expnet.py --dataset series100_sim --seeds 10 --workers 10 --threads 1 --tag paper --data-root /path/to/methanation-model
python scripts/train_expnet.py --dataset series100_experimental --seeds 10 --workers 10 --threads 1 --tag paper --data-root /path/to/methanation-model
python scripts/train_expnet.py --dataset al2o3_experimental --seeds 10 --workers 10 --threads 1 --tag paper --data-root /path/to/methanation-model
```

To run all three datasets in one go, use `scripts/run_expnet_all.sh`. It trains each dataset in turn with 10 seeds, then runs both evaluation scripts on every model. It needs no Cantera.

```bash
nohup scripts/run_expnet_all.sh > results/expnet/run_all.log 2>&1 &          # laptop: WORKERS=4, about 1-1.5 h
WORKERS=10 DATA_ROOT=/path/to/methanation-model nohup scripts/run_expnet_all.sh > results/expnet/run_all.log 2>&1 &   # server
tail -f results/expnet/run_all.log                                            # progress; per-dataset logs in results/expnet/logs/
```

For the Ni/Al2O3 datasets: `DATASETS="series100_sim series100_experimental al2o3_experimental" nohup scripts/run_expnet_all.sh > results/expnet/run_all_series100.log 2>&1 &`.

Settings are environment variables: `DATASETS`, `SEEDS`, `WORKERS`, `THREADS`, `TAG` (default `paper`), `DATA_ROOT`, `CONDA_ENV`, `SKIP_EVAL=1`. The script refuses to overwrite an existing run with the same `TAG` unless you set `FORCE=1`.

- `--workers` is how many models train at the same time. Each one uses `--threads` CPU threads, so keep `workers × threads` at or below the number of cores.
- **Use CPU, not the GPU.** The network is tiny (554 parameters, about 120 conditions per batch), so per-step overhead dominates, and float64 is slow on consumer GPUs. `--device cuda` exists but will likely be slower. One seed with the paper settings took 7 min (generated) and 5.5 min (experimental) on the laptop with 2 threads.
- For long runs, use `nohup python scripts/train_expnet.py ... > train.log 2>&1 &` or `tmux` so they survive logging out.
- On the server: copy or clone both repos, create the env from `environment.yaml`, and check that `torchdiffeq` was installed.

Each model prints a progress line every `--log-every` epochs:

```text
[seed 0]  euler16 epoch   500  train 3.652e-05  val 4.081e-05  best 3.997e-05  (69 s)
```

`euler1` ... `euler128` are the warm-up stages with a coarse solver, and `dopri8` is the final stage with an accurate adaptive solver. `val` is the error on conditions held out from training; it should keep going down.

Outputs in `results/expnet/<dataset>/<tag>/`:

| File | Contents |
|---|---|
| `config.json` | Every setting used for the run |
| `split.json` | Which conditions are in train, val and test |
| `seed_<k>/model.pt`, `seed_<k>/history.csv` | Each trained model and its loss curve |
| `summary.csv` | Final train and validation loss of every model, best first |
| `best_model.pt` | The model to use |

**Use a new `--tag` for each run.** Reusing a tag overwrites that folder.

### 3. Evaluate

```bash
python scripts/evaluate_expnet.py results/expnet/generated/paper
python scripts/evaluate_expnet.py results/expnet/generated/paper --show    # also opens the plots
python scripts/evaluate_expnet.py results/expnet/generated/paper --profiles test   # profile plots for test conditions only
```

This integrates the best model with dopri8 for every condition and writes to `<run>/eval/`:

| File | What to look at |
|---|---|
| `metrics.csv` | Error per split (train/val/test) and per species. **Judge the model on the test rows**, which it never saw. |
| `metrics_by_series.csv` | Only for `al2o3_experimental`: the same errors per series (100-500) and split |
| `parity_outlet.png` | Predicted vs. observed outlet mole fraction. Dashed lines mark ±20%. |
| `profiles/<condition>.png` | One plot per condition (e.g. `profiles/exp_14.png`): ExpNet model (lines) vs. experiment or Cantera data (circles), with the split in the title. The x axis is the position in the reactor in mm. All conditions by default; `--profiles test` (or `train`/`val`) limits it. The folder is cleared on each run. |
| `history.png` | Loss curve through all the stages |
| `predictions.csv` | Observed and predicted values at every observed axial point (the inert column is `y_N2_*` or `y_Ar_*`) |

#### Test any model on the 200 generated profiles

`scripts/evaluate_expnet_generated.py` runs a trained model on all 200 generated profiles in methanation-model (`results/NiSiO2_generated_conditions_mechanism_4758.h5`, simulated with mechanism 4758) and plots every one:

```bash
python scripts/evaluate_expnet_generated.py                                         # default: results/expnet/generated/laptop_1seed
python scripts/evaluate_expnet_generated.py results/expnet/generated/paper          # a run folder (uses best_model.pt)
python scripts/evaluate_expnet_generated.py results/expnet/generated/paper/seed_3/model.pt   # one seed
python scripts/evaluate_expnet_generated.py results/expnet/experimental/laptop_1seed  # experiment-trained model vs. mechanism 4758
```

- **Model trained on the generated data:** each condition is labelled train/val/test from the run's `split.json`. The test conditions are the fair check.
- **Any other model:** every condition is labelled `unseen`. Generated conditions outside the model's training range of T and p are extrapolations.

It takes about 1.5 minutes on the laptop. Use `--no-profiles` to skip the 200 plots. It writes to `<run>/eval_generated/`:

| File | What to look at |
|---|---|
| `profiles/condition_<k>.png` | One plot per condition: CH4, CO2, CO, H2O on the left and H2 on its own axis on the right. The model is drawn as lines and the Cantera simulation as circles. The title gives T, p, the inlet composition, the split, and the outlet relative error of each species. |
| `condition_errors.csv` | One row per condition: T, p, inlet, split, and the outlet relative error and mean absolute profile error per species. Sort it to find the worst conditions. |
| `error_map.png` | Outlet relative error of each condition over T and p, one panel per species. Shows where in the operating window the model struggles. |
| `metrics.csv`, `parity_outlet.png`, `predictions.csv` | As for `evaluate_expnet.py` |

Relative outlet errors blow up when a mole fraction is close to zero, so a large percentage is not always a bad fit. Two cases:

- **Near full conversion** (e.g. condition_11, about 355 °C): CO2 and CO are tiny at the outlet.
- **At low temperature** (about 235 °C): CH4 and H2O are tiny.

Look at the profile plot before trusting a large percentage.

#### Test any model on the 24 simulated experimental conditions

`scripts/evaluate_expnet_experimental_sim.py` runs a trained model on the 24 experimental conditions as simulated with mechanism 4758 (`results/NiSiO2_24_conditions.h5`, the `experimental_sim` data). Each experiment is integrated from its measured inlet at its pressure and measured T(z), exactly as Cantera was. The main use is the model trained on the generated data: does what it learned from the Latin-hypercube conditions carry over to the real operating points, including the axial temperature gradients it never saw?

```bash
python scripts/evaluate_expnet_experimental_sim.py                                     # default: results/expnet/generated/laptop_1seed
python scripts/evaluate_expnet_experimental_sim.py results/expnet/generated/paper      # a run folder (uses best_model.pt)
python scripts/evaluate_expnet_experimental_sim.py results/expnet/generated/paper/seed_3/model.pt
```

A model trained on `experimental` or `experimental_sim` gets its train/val/test labels from `split.json` (same `exp_<n>` names). Any other model is labelled `unseen`. It takes about 10 s. Use `--no-measured` to leave the measured points out of the plots and `--no-profiles` to skip them. It writes to `<run>/eval_experimental_sim/`:

| File | What to look at |
|---|---|
| `profiles/exp_<n>.png` | One plot per experiment: model as lines, Cantera (mech. 4758) as circles, the measurement as crosses. The title gives the series, split, T range, p, H2/CO2, the CO2 conversion of Cantera / model / experiment, and the outlet relative error vs. Cantera per species. |
| `condition_errors.csv` | One row per experiment: series, split, T, p, inlet, CO2 conversions, outlet relative error vs. Cantera and vs. the measurement (for both the model and Cantera itself), and mean absolute profile error vs. Cantera. |
| `metrics.csv` | Mean / median errors per group: all, each experimental series, and each split (if any). |
| `error_vs_T.png` | Outlet relative error vs. Cantera over inlet temperature, one line per series. |
| `parity_outlet.png`, `predictions.csv` | As above, coloured by series. |

The errors against the measurement mix the model's error with mechanism 4758's mismatch to the experiments. Compare them with Cantera's own error against the measurement (`meas_rel_err_cantera_*`) before blaming the model.

### 4. Check the learned rates against Cantera (optional, uses Cantera)

The model only ever sees mole fractions. This step checks whether the rates it learned match mechanism 4758's true rates at the same conditions:

```bash
python scripts/expnet_cantera_source_terms.py --dataset generated --stride 10
python scripts/evaluate_expnet.py results/expnet/generated/paper --cantera results/expnet/cantera_source_terms_generated.csv
```

- `--stride 10` uses every 10th axial point.
- For the generated data it reuses the steady-state coverages stored in the HDF5 file, so no solve is needed and it should be fast. Pass `--resolve` to solve the coverages again instead.
- `--dataset experimental_sim` works like `generated`: it reads the stored coverages from `NiSiO2_24_conditions.h5`.
- `--dataset experimental` solves the surface to steady state at every measured point, so it is slower and some points may fail to converge.
- The comparison is written to `eval/source_terms.png` and `eval/source_term_metrics.csv`.

### 5. Use a trained model in your own code

```python
import sys, torch
sys.path.insert(0, '/home/austin/surrogate-ml')
from expnet import data as D
from expnet.train import load_model
from expnet.reactor import mole_fractions

pfr, ckpt = load_model('results/expnet/generated/paper/best_model.pt')
```

**(a) Rates at given conditions.** This is the fast replacement for a Cantera steady-state solve, and it accepts thousands of rows at once:

```python
T = torch.tensor([623.15], dtype=torch.float64)                          # K
x = torch.tensor([[0.01, 0.08, 0.002, 0.35, 0.02]], dtype=torch.float64)  # CH4, CO2, CO, H2, H2O
P_atm = 3.0 / 1.01325
with torch.no_grad():
    s = pfr.kinetics(T, x * P_atm)    # mol / m^2 Ni / s, same order as D.REACTIVE
```

**(b) Simulate the reactor for a new inlet:**

```python
reactor = D.Reactor()
y_in = torch.tensor([[1e-6, 0.10, 1e-6, 0.40, 1e-6, 0.50]], dtype=torch.float64)  # CH4, CO2, CO, H2, H2O, N2
z = torch.linspace(0.5e-3, 45e-3, 90, dtype=torch.float64)                       # m
new = D.ProfileData(names=['my_case'], n_in=y_in / y_in.sum() * reactor.total_molar_flow,
                    P_atm=torch.tensor([3.0 / 1.01325], dtype=torch.float64),
                    z_T=torch.tensor([0.0, 45e-3], dtype=torch.float64),
                    T=torch.tensor([[573.15, 573.15]], dtype=torch.float64),    # T at each z_T point (K)
                    z_obs=z, y_obs=torch.zeros(1, len(z), 6, dtype=torch.float64),
                    a_cat=torch.tensor([reactor.cat_area_per_length], dtype=torch.float64))  # m^2 Ni per m
with torch.no_grad():
    y = mole_fractions(pfr.solve(new, method='dopri8'))   # (1, 90, 6) mole fractions along z
```

For a non-uniform temperature, put more points in `z_T` and `T`. For a Ni/Al2O3 model, use z from 0 to 1 and `a_cat` = the total Ni area in m² (`D.PlateReactor().ni_area(cat_mass_mg)`), with the inlet flow from `D.PlateReactor().total_molar_flow(flow_mln_min)`. **Stay inside the training range** (roughly 235-360 °C, 2-5 bar, and the feed compositions of the conditions file). Outside it the inputs are clipped to the training limits, so the results are unreliable.

### Settings worth changing

| Flag | Default | When to change |
|---|---|---|
| `--epochs-euler`, `--epochs-dopri` | 1000, 100 | Raise these if `history.png` is still going down at the end of a stage |
| `--lr` | 1e-3 | Try 3e-4 if the final dopri8 stage is noisy |
| `--hidden` | `50` | Try `--hidden 100` or `--hidden 50 50` for a bigger model |
| `--key-species` | `CO CH4` | The paper recommends the low-concentration species, so leave this unless experimenting |
| `--split-seed` | 0 | Changes which conditions are held out. Useful for the experimental set, which has only 5 test experiments. |
| `--obs-stride` | 1 | Use every n-th axial point of the generated profiles |
| `--tag` | timestamp | Name of the run folder |

`python scripts/train_expnet.py --help` lists every option.

### Results so far (laptop, 1 seed)

Mean relative error of the outlet mole fraction on the test conditions:

| Dataset | Test conditions | CH4 | CO2 | CO | H2 | H2O |
|---|---|---|---|---|---|---|
| generated | 40 | 4.0% | 1.1% | 8.4% | 0.9% | 3.7% |
| experimental | 5 | 9.3% | 9.6% | 21% | 10% | 9.0% |
| series100_experimental (Ni/Al2O3) | 5 | 5.3% | 35% | 3227%* | 13% | 3.9% |
| al2o3_experimental (Ni/Al2O3, series 100-500) | 14 | 15% (median 10%) | 17% (median 8.2%) | 1468%* (median 78%) | 14% | 10% |

\* The CO mean is dominated by exp_116, whose measured outlet CO is about 3e-5. Per-series errors of the all-series model are in `results/expnet/al2o3_experimental/laptop_1seed/eval/metrics_by_series.csv`. On the five 100-series test runs it shares with `series100_experimental`, it is a little better for CO2 (29% vs. 35%) and worse for CH4 (10% vs. 5.3%) and H2O (8.8% vs. 3.9%).

These are from `results/expnet/<dataset>/laptop_1seed/`. In the generated run the dopri8 stage was still noisy, so more epochs or a lower learning rate may help. The experimental model underpredicts the highest-conversion experiments (exp_14, exp_15) and has only 14 training experiments.

### Troubleshooting

- **`FileNotFoundError` for the `.h5` or CSV files:** `--data-root` does not point at `methanation-model`.
- **`ModuleNotFoundError: torchdiffeq`:** run `pip install --no-deps torchdiffeq`.
- **`... max_num_steps ...; restoring best` during dopri8:** the solver hit its step limit for that epoch. The run goes back to the best parameters of the stage and carries on. A few of these are harmless; constant ones mean the learning rate is too high.

## License

This project is licensed under the MIT License. See `LICENSE` for details.
