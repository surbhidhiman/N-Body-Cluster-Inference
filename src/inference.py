import os 
import csv

import jax
import jax.numpy as jnp

import numpyro
import numpyro.distributions as dist
from numpyro.infer import MCMC, NUTS
from numpyro.diagnostics import summary


jax.config.update("jax_enable_x64", True)


def get_val_test_data(): 
    """ Pull the simulation validation and test data

    Returns:
        tuple: validation and test data from simulation (includes inputs and outputs for model)
    """

    path = "outputs/data/simulation"
    files = [os.path.join(path, f) for f in os.listdir(path)]
    most_recent_run = max(files, key=os.path.getmtime)

    validation_rows = [] 
    test_rows = [] 
    with open(most_recent_run, newline="") as f:
        # skip metadata
        for _ in range(10):
            next(f)
        reader = csv.DictReader(f)
        for row in reader:
            if row["split"] == "validate":
                validation_rows.append(row)
            if row["split"] == "test":
                test_rows.append(row)

    return validation_rows, test_rows


def normalize_validation_data(stats): 
    """ Normalize the validation data on the training statistics 

    Args:
        stats (dict): training normalization statistics 

    Returns:
        tuple: normalized a, Q0 inputs and f_bound, sigma_v, r_h outputs 
    """

    validation_rows, _ = get_val_test_data() 

    # Normalize validation 
    val_Q0 = (jnp.array([float(x["Q0"]) for x in validation_rows]) - stats["Q0_mean"]) / stats["Q0_std"]
    val_a  = (jnp.array([float(x["a"]) for x in validation_rows])  - stats["a_mean"])  / stats["a_std"]
    val_f_bound = (jnp.array([float(x["f_bound"]) for x in validation_rows]) - stats["f_bound_mean"]) / stats["f_bound_std"]
    val_sigma_v = (jnp.array([float(x["sigma_v"]) for x in validation_rows]) - stats["sigma_v_mean"]) / stats["sigma_v_std"]
    val_r_h = (jnp.array([float(x["r_h"]) for x in validation_rows]) - stats["r_h_mean"]) / stats["r_h_std"]

    val_x = jnp.array(list(zip(val_Q0, val_a)))
    val_y = jnp.array(list(zip(val_f_bound, val_sigma_v, val_r_h)))

    return val_x, val_y 


def numpyro_model(y_obs, trained_model, norm_stats, sigma_total):
    """ Define the numpyro sampling model to run inference

    Args:
        y_obs (jnp.array): simulation/physical output parameters (f_bound, sigma_v, r_h) 
        trained_model (eqx.Module): Neural Network model 
        norm_stats (dict): training normalization statistics 
        sigma_total (float): rmse on the validation data 
    """

    # Training statistics
    x_mean, x_std, y_mean, y_std = norm_stats

    # Sample inputs 
    Q0 = numpyro.sample("Q0", dist.Uniform(0.5, 1.5))
    a = numpyro.sample("a", dist.Uniform(500, 1500))
    
    x_phys = jnp.array([Q0, a])
    x_norm = (x_phys - x_mean) / x_std
    
    y_norm_pred = trained_model(x_norm)
    y_phys_pred = y_norm_pred * y_std + y_mean
    
    numpyro.sample("obs", dist.Normal(y_phys_pred, sigma_total), obs=y_obs)



def run_inference(model, stats, i, seed=42): 
    """ Run the MCMC bayesian inference model to calculate the posterior and save the summary data

    Args:
        model (eqx.Module): Neural Network model 
        stats (dict): training normalization statistics 
        i (int): id for test data to feed as a truth value into the sampler 
        seed (int, optional): seed to feed into JAX key generator. Defaults to 42.

    Returns:
        tuple: posterior samples and the test values to serve as starting point in the MCMC run (for plotting purposes)
    """

    # Get testing data
    _, test_rows = get_val_test_data() 
    test_rows = sorted(test_rows, key=lambda x: float(x['a']))

    test_f_bound = jnp.array([float(x["f_bound"]) for x in test_rows])
    test_sigma_v = jnp.array([float(x["sigma_v"]) for x in test_rows])
    test_r_h = jnp.array([float(x["r_h"]) for x in test_rows])
    test_y = jnp.array(list(zip(test_f_bound, test_sigma_v, test_r_h)))

    # Training data statistics
    x_mean = jnp.array([stats['Q0_mean'], stats['a_mean']])
    x_std = jnp.array([stats['Q0_std'], stats['a_std']])

    y_mean = jnp.array([stats['f_bound_mean'], stats['sigma_v_mean'], stats['r_h_mean']])
    y_std = jnp.array([stats['f_bound_std'], stats['sigma_v_std'], stats['r_h_std']])

    norm_stats = (x_mean, x_std, y_mean, y_std)

    # de-normalize validation output simulated data
    val_x, val_y  = normalize_validation_data(stats)
    val_y_phys = val_y * y_std + y_mean

    # de-normalize validation predicted output data
    val_y_pred = jax.vmap(model)(val_x)
    val_y_pred_phys = val_y_pred * y_std + y_mean

    val_rmse = jnp.sqrt(jnp.mean((val_y_phys - val_y_pred_phys)**2, axis=0))

    # Run the MCMC 
    nuts_kernel = NUTS(numpyro_model)
    mcmc = MCMC(nuts_kernel, num_warmup=500, num_samples=5000)
    mcmc.run(jax.random.PRNGKey(seed), 
            y_obs=test_y[i], 
            trained_model=model, 
            norm_stats=norm_stats, 
            sigma_total=val_rmse)
    samples = mcmc.get_samples()

    samples_summary = summary(samples, group_by_chain=False)
    summary_stats = list(next(iter(samples_summary.values())).keys())

    output_path = f"outputs/data/mcmc/mcmc_summary_{i}.csv"
    with open(output_path, "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["param"] + summary_stats)

        for param, stats in samples_summary.items():
            row = [param] + [stats[m] for m in summary_stats]
            writer.writerow(row)


    y_obs_truths = test_rows[i]
    y_obs_truths = [float(y_obs_truths['Q0']), float(y_obs_truths['a'])]

    return samples, y_obs_truths


def test_test(stats, model): 
    """ Generate the predicted output values, calculate the rmse values, and save the predictions

    Args:
        stats (dict): training normalization statistics 
        model (eqx.Module): Neural Network model 

    Returns:
        tuple: simulated vs predicted output values and the rmse 
    """

    _, test_data = get_val_test_data()

    # Normalized inputs 
    phys_Q0 = jnp.array([float(x["Q0"]) for x in test_data])
    phys_a = jnp.array([float(x["a"]) for x in test_data]) 
    Q0 = (phys_Q0 - stats["Q0_mean"]) / stats["Q0_std"]
    a  = (phys_a  - stats["a_mean"])  / stats["a_std"]
    x = jnp.array(list(zip(Q0, a)))

    # Physical (simulation) outputs 
    f_bound = jnp.array([float(x["f_bound"]) for x in test_data]) 
    sigma_v = jnp.array([float(x["sigma_v"]) for x in test_data]) 
    r_h = jnp.array([float(x["r_h"]) for x in test_data]) 
    y_test = jnp.array(list(zip(f_bound, sigma_v, r_h)))

    # Predict normalized outputs 
    y_pred = jax.vmap(model)(x)

    # De-normalize
    y_mean = jnp.array([stats['f_bound_mean'], stats['sigma_v_mean'], stats['r_h_mean']])
    y_std = jnp.array([stats['f_bound_std'], stats['sigma_v_std'], stats['r_h_std']])
    y_test_pred = y_pred * y_std + y_mean

    rmse = jnp.sqrt(jnp.mean((y_test - y_test_pred)**2, axis=0))

    # Save test prediction data 
    path = "outputs/data/normalized"
    files = [os.path.join(path, f) for f in os.listdir(path)]
    most_recent_run = max(files, key=os.path.getmtime)
    sim_run = most_recent_run[:-4].split('_')[-1]

    output_path = f"outputs/data/predictions/test_predictions_{sim_run}.txt" 
    with open(output_path, "w") as f:
        # header
        f.write("Q0,a,f_bound_phys,f_bound_pred,sigma_v_phys,sigma_v_pred,r_h_phys,r_h_pred\n")
        for row in zip(
            phys_Q0,
            phys_a,
            f_bound,
            [float(x[0]) for x in y_test_pred], 
            sigma_v, 
            [float(x[1]) for x in y_test_pred], 
            r_h, 
            [float(x[2]) for x in y_test_pred]
        ):
            f.write(",".join(str(x) for x in row) + "\n")
    
    return y_test, y_test_pred, rmse

