import time 
import json
import tqdm

import numpy as np
from scipy.stats import qmc

import jax 
import jax.numpy as jnp
from jax import random

from src.simulate.constants import G
from src.simulate.initialize import sample_plummer
from src.simulate.simulator import simulate
from src.simulate.summary_stats import get_bounded_stars, calc_f_bound, calc_sigma_v, calc_r_h

jax.config.update("jax_enable_x64", True)


def sample_latin_hypercube(n_sims, seed=42):
    """ Initialize the a and Q0 parameters with Latin Hypercube sampling 

    Args:
        n_sims (int): number of simulations 
        seed (int, optional): seed to feed into JAX key generator. Defaults to 42.

    Returns:
        array: samples of a and Q0 values to initialize the simulation with 
    """
    # LatinHypercube sampling for a, Q0 
    a_bounds = [1000*.5, 1000*1.5]
    Q0_bounds = [0.5, 1.5]

    bounds = jnp.array([
        a_bounds,
        Q0_bounds
    ])

    sampler = qmc.LatinHypercube(d=2, seed=seed)
    unit_samples = sampler.random(n=n_sims)
    samples = qmc.scale(
        unit_samples,
        bounds[:, 0], 
        bounds[:, 1] 
    )

    return samples 


def run_simulations(dt, samples, n_cluster, n_steps, n_sims):
    """ Function to run all the simulations and save the resulting data 

    Args:
        dt (float): discrete time step 
        samples (array): a and Q0 samples generated from Latin Hypercube 
        n_cluster (int): number of stars in the cluster
        n_steps (int): number of timesteps (number of leapfrog steps)
        n_sims (int): number of simulations to run 

    Returns:
        tuple(float, float, tuple, dict): a, Q0, final_state, diagnostics
    """

    samples = jnp.array(samples)

    # Parameters 
    seed = 42
    start_key = random.PRNGKey(seed)
    keys = random.split(start_key, n_sims)

    epsilon = 1.0

    run_time = int(time.time())

    # Determine train/validate/test split 70%/15%/15%

    n_train = int(0.7 * n_sims)
    n_val   = int(0.15 * n_sims)
    n_test  = n_sims - n_train - n_val 

    # Create metadata 
    metadata = {
        'starting_seed': seed, 
        'particle_count': n_cluster, 
        'timestep': dt, 
        'num_timestep': n_steps, 
        'total_integration_time_yrs': dt*n_steps, 
        'softening_parameter': epsilon, 
        'units': "Solar Mass | AU | Year", 
        'total_wall_time': None
    }

    with open(f"outputs/data/simulation/simulation_runs_{run_time}.csv", "w") as f: 

        f.write("# METADATA\n")
        for k, v in metadata.items():
            f.write(f"# {k}: {json.dumps(v)}\n")
        f.write("\n")
        f.write("run_id,Q0,a,seed_key,split,f_bound,sigma_v,r_h,status\n") 

        # data = []
        energy_diagnostics = {}
        for sim_id in tqdm.tqdm(range(n_sims)): 

            if sim_id < n_train:
                split = "train"
            elif sim_id < n_train + n_val:
                split = "validate"
            else:
                split = "test"

            try: 

                a, Q0 = samples[sim_id]

                key = keys[sim_id]
                masses, positions, velocities = sample_plummer(key, n_cluster, a, Q0, G)

                final_state, diagnostics = simulate(
                    masses, positions, velocities, G, dt, n_steps, epsilon
                )

                bounded_stars = get_bounded_stars(final_state)

                run_data = {
                    'run_id':       f'run_{sim_id}', 
                    'Q0':           Q0, 
                    'a':            a, 
                    'seed_key':     " | ".join([str(k) for k in key]), 
                    'split':        split, 
                    'f_bound':      calc_f_bound(final_state, bounded_stars),
                    'sigma_v':      calc_sigma_v(final_state, bounded_stars), 
                    'r_h':          calc_r_h(final_state, bounded_stars), 
                    'status':       'okay'
                }    

            except Exception as e:
                
                run_data = {
                    'run_id':       f'run_{sim_id}', 
                    'Q0':           '', 
                    'a':            '', 
                    'seed_key':     '', 
                    'split':        '',
                    'f_bound':      '',
                    'sigma_v':      '',
                    'r_h':          '',
                    'status':       f'error: {e}'
                }    

            finally: 
                # data.append(run_data)
                f.write(','.join([str(x) for x in run_data.values()])+"\n") 


    np.savez_compressed(
        f"outputs/data/sim_details/simulation_{run_time}_run_{sim_id}.npz",
        a=float(a), 
        Q0=float(Q0), 
        dt=float(dt), 
        n_steps=int(n_steps),
        n_cluster=int(n_cluster), 
        masses=final_state[0].tolist(),
        **{k:v.tolist() for k,v in diagnostics.items()}
    )

    return a, Q0, final_state, diagnostics
