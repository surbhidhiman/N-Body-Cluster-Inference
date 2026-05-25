import os
import csv

import jax
import jax.numpy as jnp


jax.config.update("jax_enable_x64", True)


def normalize_data(): 
    """Read in the simulation data, calculate the normalization statistics 
        for each of the input and output parameters on the training data, and then save the normalized data 
    """

    def normalize(lst): 
        lst = jnp.array(lst)
        mean = jnp.mean(lst)
        std_dev = jnp.std(lst)
        return ((lst - mean) / std_dev), mean, std_dev     

    path = "outputs/data/simulation"
    dir_list = os.listdir(path)
    most_recent_run = "outputs/data/simulation/"+max(dir_list)

    rows = []
    with open(most_recent_run, newline="") as f:
        # skip metadata
        for _ in range(10):
            next(f)
        reader = csv.DictReader(f)
        for row in reader:
            if row["split"] == "train":
                rows.append(row)

    # Normalize inputs 
    Q0_values = [float(row["Q0"]) for row in rows]
    normalized_Q0, Q0_mean, Q0_std = normalize(Q0_values)

    a_values = [float(row["a"]) for row in rows]
    normalized_a, a_mean, a_std = normalize(a_values)

    # Normalize outputs 
    f_bound_values = [float(row["f_bound"]) for row in rows]
    normalized_f_bound, f_bound_mean, f_bound_std = normalize(f_bound_values)

    sigma_v_values = [float(row["sigma_v"]) for row in rows]
    normalized_sigma_v, sigma_v_mean, sigma_v_std = normalize(sigma_v_values)

    r_h_values = [float(row["r_h"]) for row in rows]
    normalized_r_h, r_h_mean, r_h_std = normalize(r_h_values)


    # Save data 
    normalized_file = f"outputs/data/normalized/normalized_data_{max(dir_list)[:-4].split('_')[-1]}.csv"
    with open(normalized_file, "w") as f:
        # metadata
        f.write(f"# Q0_mean: {Q0_mean}\n")
        f.write(f"# Q0_std: {Q0_std}\n")
        f.write(f"# a_mean: {a_mean}\n")
        f.write(f"# a_std: {a_std}\n")
        f.write(f"# f_bound_mean: {f_bound_mean}\n")
        f.write(f"# f_bound_std: {f_bound_std}\n")
        f.write(f"# sigma_v_mean: {sigma_v_mean}\n")
        f.write(f"# sigma_v_std: {sigma_v_std}\n")
        f.write(f"# r_h_mean: {r_h_mean}\n")
        f.write(f"# r_h_std: {r_h_std}\n")

        f.write("\n")

        # header
        f.write("Q0_norm,a_norm,f_bound_norm,sigma_v_norm,r_h_norm\n")

        for row in zip(
            normalized_Q0,
            normalized_a,
            normalized_f_bound,
            normalized_sigma_v,
            normalized_r_h
        ):
            f.write(",".join(str(x) for x in row) + "\n")