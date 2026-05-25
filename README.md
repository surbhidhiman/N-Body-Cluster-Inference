<!-- [![Review Assignment Due Date](https://classroom.github.com/assets/deadline-readme-button-22041afd0340ce965d47ae6ef1cefeee28c7c493a6346c4f15d667ab976d596c.svg)](https://classroom.github.com/a/HfmEOFn-) -->


# COMP 536 Final Project: From Simulation to Surrogate

**Author:** Surbhi Dhiman
**Date:** May 13, 2026  

---

## 1. Scientific Overview

This project involves running several N-body simulations to collect data on the initial conditions: the virial ratio ($Q_0$) and Plummer scale radius ($a$), and the resulting outputs: bound mass fraction ($f_{\text{bound}}$), velocity dispersion ($\sigma_v$), and half-mass radius ($r_h$). A JAX-native Equinox emulator is trained to predict these outputs, and is then integrated into a NumPyro MCMC (NUTS) inference framework to recover the initial conditions of observed clusters.

---

## 2. Installation

```bash
# Clone the repository
git clone final-project-from-simulation-to-surrogate-surbhidhiman
cd final-project-from-simulation-to-surrogate-surbhidhiman

# Install dependencies
pip install -r requirements.txt
```

---

## 3. Reproduction Path

To reproduce the results in the research report, run the following commands:

| Command | Purpose | Expected Artifacts |
|--------|--------|-------------------|
| `python run.py --help` | View all available command options | Console output |
| `python run.py generate-data` | Generate the full production simulation dataset | `outputs/data/simulation/simulation_runs_x.csv`, `outputs/data/sim_details/simulation_x_run_x.npz`, `outputs/data/normalized/normalized_data_x.csv`|
| `python run.py train-emulator` | Fit the Equinox MLP and save model and prediction outputs | `outputs/model/model.eqx`, `outputs/data/predictions/test_predictions_x.txt`, `outputs/data/losses/loss_values.npy`|
| `python run.py run-inference` | Execute the NumPyro NUTS sampler for parameter recovery | `outputs/data/mcmc/mcmc_summary_x.csv` |
| `python run.py test` | Run unit tests (via pytest) for numerical correctness | Pass/fail status |
| `python run.py validate` | Run the simulator validation gate on a smaller cluster size and number of simulations | simulation data, model, and inference data outputs (no plots automatically produced) |
| `python run.py make-figures` | Generate graphics from most recent run, production or validation | All figures used in the report |

**Note 1:** Running the full production pipeline (`generate-data, train-emulator, run-inference`) will take ~2hrs and will produce all of the respective data and plots. 

**Note 2:** Running `make-figures` will automatically pick up the most recent saved simulation run data and model outputs data. 

**Note 3:** For a quick pipeline validation, run `validate` to create the data and then run `make-figures` to create the corresponding figures. 

---

## 4. Scientific Evidence & Validation

- **Simulator Trust:** Production simulation runs for 10,000 years, so energies change as the cluster becomes less constrained, but the conserved energy and the relative energy error are generally conserved. 
- **Emulator Accuracy:** The simulation outputs and the predicted outputs are well correlated, and measured by the RMSE in a plot. 
- **Uncertainty:** Uncertainties in the mcmc lead to broad posterior distributions, but several inference runs resulted in narrow ridges. 

---

## 5. Dataset Schema

#### This section highlights some of the important data outputs 

The `outputs/data/simulation/simulation_runs_x.csv` contains the following fields for each of the simulations:

- `run_id`: Unique identifier  
- `Q0`, `a`: Initial conditions (inputs)  
- `f_bound`, `sigma_v`, `r_h`: Extracted summary statistics (outputs)  
- `seed_key`: JAX seed for reproducibility 
- `split`: Data role (`train`, `validation`, or `test`)  
- `status`: Status of simulation run (`okay`, or `error`)  


The `outputs/data/mcmc/mcmc_summary_x.csv` contains the following fields for each of the MCMC runs:

- `param`: Q0` or `a`
- `mean, std, median`: Summary statistics 
- `5.0%, 95.0%`: Gives 90% credible interval
- `n_eff`: Number of effective samples in the MCMC run 
- `r_hat`: Measure of convergence in the MCMC run 

---

## 6. Project Structure

#### Important files: 
```
src/simulate            # Core JAX-native simulator and summary statistic extractors
src/diagnostics.py      # Runs the simulations and saves output data 
src/emulator.py         # Equinox model, optimize loss, saves output data 
src/inference.py        # NumPyro model, sampler setup, saves output data 
tests/                  # pytest suite for simulations, emulator, and inference results
```


#### Full repo structure: 
```
├── outputs
│   ├── data
│   │   ├── losses
│   │   ├── mcmc
│   │   ├── normalized
│   │   ├── predictions
│   │   ├── sim_details
│   │   └── simulation
│   ├── figures
│   └── model
├── requirements.txt
├── run.py
├── src
│   ├── __init__.py
│   ├── diagnostics.py
│   ├── emulator.py
│   ├── inference.py
│   ├── normalize.py
│   ├── plots.py
│   └── simulate
│       ├── __init__.py
│       ├── constants.py
│       ├── energy.py
│       ├── initialize.py
│       ├── integrator.py
│       ├── simulator.py
│       └── summary_stats.py
└── tests
    ├── __init__.py
    ├── test_emulator.py
    ├── test_energies.py
    ├── test_inference.py
    └── test_plummer.py

```
