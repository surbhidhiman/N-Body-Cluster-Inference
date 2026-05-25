import logging
logger = logging.getLogger(__name__)

import argparse
import subprocess
import sys
from pathlib import Path

import os 
import csv
import time 

import numpy as np

from src.diagnostics import sample_latin_hypercube, run_simulations
from src.emulator import get_normalized_data, train_model, load_model
from src.inference import run_inference, test_test
from src.normalize import normalize_data
from src.plots import plot_plummer, plot_cluster_evolution, plot_plummer_energies, plot_latin_hypercube, plot_loss, plot_corner, plot_test_predictions


def calculate_duration(start): 
    duration = time.time()-start
    hours, rem = divmod(duration, 3600)
    minutes, seconds = divmod(rem, 60)
    return f"{int(hours):02d}:{int(minutes):02d}:{int(seconds):02d}"


def main():
    # ------------------------------------
    # 1. Set up argument parsing
    # ------------------------------------
    # argparse validates input and auto-generates --help
    parser = argparse.ArgumentParser(
        description='COMP 536 Final Project: From Simulation to Surrogate'
    )
    parser.add_argument(
        'command',
        choices=['test', 'validate', 'make-figures', 'generate-data', 'train-emulator', 'run-inference'],
        help='test | validate | make-figures | generate-data | train-emulator | run-inference'
    )

    args = parser.parse_args()

    # method = args.method

    # ------------------------------------
    # 2. Ensure output directories exist
    # ------------------------------------
    Path('outputs/figures').mkdir(parents=True, exist_ok=True)
    Path('outputs/data/simulation').mkdir(parents=True, exist_ok=True)
    Path('outputs/data/sim_details').mkdir(parents=True, exist_ok=True)
    Path('outputs/data/normalized').mkdir(parents=True, exist_ok=True)
    Path('outputs/data/predictions').mkdir(parents=True, exist_ok=True)
    Path('outputs/data/losses').mkdir(parents=True, exist_ok=True)
    Path('outputs/data/mcmc').mkdir(parents=True, exist_ok=True)
    Path('outputs/model').mkdir(parents=True, exist_ok=True)

    # ------------------------------------
    # 3. Dispatch to the appropriate action
    # ------------------------------------
    if args.command == 'test':
        # Run pytest and exit with its return code
        start = time.time() 
        logger.info('Running tests')

        sys.exit(subprocess.call(['pytest', '-v']))

        logger.info(f'Complete. Total duration: {calculate_duration(start)}')


    elif args.command == 'validate':

        logger.info(f'Starting validation')

        start = time.time()

        logger.info(f'Running simulations...')

        n_cluster = 50 
        n_steps   = 1000
        n_sims    = 100

        dt = 0.01

        samples = sample_latin_hypercube(n_sims)
        run_simulations(dt, samples, n_cluster, n_steps, n_sims)

        logger.info(f'Running emulator...')

        normalize_data() 
        data, stats = get_normalized_data()
        model, loss_values = train_model(data, num_epochs=800)

        y_test, y_test_pred, rmse = test_test(stats, model)

        logger.info(f'Running inference...')

        for i in range(len(y_test)): 
            mcmc_samples, truths = run_inference(model, stats, i)

        logger.info(f'Complete. Total duration: {calculate_duration(start)}')


    elif args.command == 'make-figures':

        start = time.time()
        logger.info('Plotting latin hypercube samples coverage')

        path = "outputs/data/simulation"
        files = [os.path.join(path, f) for f in os.listdir(path)]
        most_recent_run = max(files, key=os.path.getmtime)

        rows = []
        with open(most_recent_run, newline="") as f:
            # skip metadata
            for _ in range(10):
                next(f)
            reader = csv.DictReader(f)
            for row in reader:
                rows.append(row)

        Q0 = [float(x["Q0"]) for x in rows]
        a = [float(x["a"]) for x in rows]
        samples = list(zip(a, Q0))

        plot_latin_hypercube(samples)

        logger.info('Plotting Plummer Profile')

        path = "outputs/data/sim_details"
        files = [os.path.join(path, f) for f in os.listdir(path)]
        sim_file = max(files, key=os.path.getmtime)

        with np.load(sim_file) as data:
            a = float(data['a'])
            Q0 = float(data['Q0'])
            n_steps = int(data['n_steps'])
            dt = float(data['dt'])
            n_cluster = int(data['n_cluster'])
            masses = data['masses']
            positions = data['positions']
            total_energy = data['total_energy']
            kinetic_energy = data['kinetic_energy']
            potential_energy = data['potential_energy']
            energy_error = data['energy_error']
            virial_ratio = data['virial_ratio'] 

        plot_plummer(masses, positions[0], a, Q0, 'initial')
        plot_plummer(masses, positions[-1], a, Q0, 'final')


        logger.info('Plotting Cluster Evolution')
        
        trajectory_for_plot = [positions[0]] + [positions[n_steps//2]] + [positions[-1]]
        plot_cluster_evolution(trajectory_for_plot, n_steps, dt, n_cluster, a)


        logger.info('Plotting Plummer energies')

        diagnostics = {
            'total_energy': total_energy, 
            'kinetic_energy': kinetic_energy, 
            'potential_energy': potential_energy, 
            'energy_error': energy_error, 
            'virial_ratio': virial_ratio
        }

        plot_plummer_energies(diagnostics, dt, n_steps, n_cluster)
        del diagnostics


        logger.info('Plotting emulator loss values')

        loss_values = np.load("outputs/data/losses/loss_values.npy") 
        plot_loss(loss_values)


        logger.info('Plotting emulator test preditions')

        path = "outputs/data/predictions"
        files = [os.path.join(path, f) for f in os.listdir(path)]
        pred_file = max(files, key=os.path.getmtime)

        data = []
        with open(pred_file, newline="") as f:
            reader = csv.DictReader(f)
            for row in reader:
                data.append(row)

        y_test = np.array([[x['f_bound_phys'], x['sigma_v_phys'], x['r_h_phys']] for x in data]).astype(float)
        y_test_pred = np.array([[x['f_bound_pred'], x['sigma_v_pred'], x['r_h_pred']] for x in data]).astype(float)
        rmse = np.sqrt(np.mean((y_test - y_test_pred)**2, axis=0))
        plot_test_predictions(y_test, y_test_pred, rmse) 


        logger.info('Plotting test corner plots')

        model = load_model() 
        _, stats = get_normalized_data()
        
        for i in range(len(y_test)): 
            mcmc_samples, truths = run_inference(model, stats, i)
            plot_corner(mcmc_samples, truths, i)


        logger.info(f'Complete. Total duration: {calculate_duration(start)}')


    elif args.command == 'generate-data':

        start = time.time()

        n_cluster = 150 
        n_steps   = 100000 # ---> want to run for 10,000 years 
        n_sims    = 140

        dt = 0.1

        logger.info(f'Generating Data for {n_sims} Simulations')

        samples = sample_latin_hypercube(n_sims)
        plot_latin_hypercube(samples)

        a, Q0, final_state, diagnostics = run_simulations(dt, samples, n_cluster, n_steps, n_sims)
        masses, _, _ = final_state
        trajectory = diagnostics["positions"]   

        plot_plummer(masses, trajectory[0], a, Q0, 'initial')
        plot_plummer(masses, trajectory[-1], a, Q0, 'final')

        trajectory_for_plot = [trajectory[0]] + [trajectory[n_steps//2]] + [trajectory[-1]]
        plot_cluster_evolution(trajectory_for_plot, n_steps, dt, n_cluster, a)

        plot_plummer_energies(diagnostics, dt, n_steps, n_cluster)

        logger.info(f'Simulations complete. Total duration: {calculate_duration(start)}')

    
    elif args.command == 'train-emulator':

        start = time.time()

        logger.info(f'Training emulator...')

        normalize_data() 
        data, stats = get_normalized_data()
        model, loss_values = train_model(data, num_epochs=800)
        plot_loss(loss_values)

        y_test, y_test_pred, rmse = test_test(stats, model)
        plot_test_predictions(y_test, y_test_pred, rmse) 

        logger.info(f'Complete. Total duration: {calculate_duration(start)}')


    elif args.command == 'run-inference':

        start = time.time()

        model = load_model() 
        _, stats = get_normalized_data()

        path = "outputs/data/predictions"
        files = [os.path.join(path, f) for f in os.listdir(path)]
        pred_file = max(files, key=os.path.getmtime)

        with open(pred_file) as f:
            n_test_rows = sum(1 for _ in f)

        logger.info(f"Running inference with {n_test_rows} test samples") 
    
        for i in range(n_test_rows-1): 
            mcmc_samples, truths = run_inference(model, stats, i)
            plot_corner(mcmc_samples, truths, i)

        logger.info(f'Complete. Total duration: {calculate_duration(start)}')
        

if __name__ == '__main__':
    import logging
    logging.basicConfig(level=logging.INFO, force=True)
    logging.getLogger("jax").setLevel(logging.ERROR)
    main()

