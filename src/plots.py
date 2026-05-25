import numpy as np 
import matplotlib.pyplot as plt 

import corner

def plot_plummer(masses, positions, a, Q0, state): 
    """ Plot and save the Plummer profile and positions of the cluster 

    Args:
        masses (jnp.array): array of size N for masses of the stars in cluster
        positions (jnp.array): array of shape N,3 for 3 dimensional positions
        a (float): Plummer scale factor
        Q0 (float): initial virial ratio
        state (str): cluster initial or final positions 
    """

    N = len(positions)
    M_tot = np.sum(masses)

    plt.clf()
    fig, axes = plt.subplots(1,2)

    com = np.mean(positions, axis=0) 
    rel_pos = positions - com   

    r_x = [x[0] for x in rel_pos]
    r_y = [x[1] for x in rel_pos]

    axes[0].scatter(r_x, r_y, s=1, c='slateblue')
    axes[0].set_xlabel(r"$r_x$ [AU]")
    axes[0].set_ylabel(r"$r_y$ [AU]")
    axes[0].set_xlim(5*-a, 5*a)
    axes[0].set_ylim(5*-a, 5*a)
    axes[0].set_title(f"{state} Positions")

    r_data = np.sort(np.linalg.norm(positions, axis=1)) 
    plummer_density = lambda r: (3/(4*np.pi)) * M_tot*a**-3 * (1 + r**2/a**2)**(-5/2)

    counts, r_bins = np.histogram(r_data, bins=100)
    r_inner = r_bins[:-1]
    r_outer = r_bins[1:]
    volume = 4/3 * np.pi * (r_outer**3 - r_inner**3)
    rho = (counts) / volume # valid for masses with 1 solar mass 

    analytic_label = r'$\frac{3M}{4\pi a^3} \left(1+\frac{r^2}{a^2}\right)^{- \frac{5}{2}}$'
    axes[1].scatter(r_inner, rho, s=6, label='Sample Data', c='slateblue')
    axes[1].plot(r_data, plummer_density(r_data), label=analytic_label, c='teal')
    axes[1].axvline(a, label=f'a={round(a, 2)}', c='pink')
    axes[1].set_xlabel(r"Log $r$ [AU]")
    axes[1].set_ylabel(r"Log Plummer Density [$\rho(r)$]")
    axes[1].set_xscale("log")
    axes[1].set_yscale("log")
    axes[1].set_title("Density")
    axes[1].legend(loc="lower center", bbox_to_anchor=(0.4, 0.06)) 

    fig.suptitle(f"N={N} Plummer Profile for a={round(a,2)} and Q0={round(Q0,2)}", fontsize=16)

    plt.tight_layout()
    plt.savefig(f"outputs/figures/N{N}_{state}_plummer_profile.png") 
    plt.close(fig)


def plot_cluster_evolution(trajectory, n_steps, dt, N, a): 
    """ Plot and save the x and y positions of the full simulation at initial, halfway, and final steps 

    Args:
        trajectory (jnp.array): array of shape 3,N,3 for 3 dimensional positions 
        n_steps (int): number of steps in the simulation 
        dt (float): discrete timestep size 
        N (int): number of stars in the cluster
        a (float): Plummer scale factor
    """

    # center the cluster
    # KilaAU on axis 

    plt.clf()
    fig, axes = plt.subplots(1, 3, figsize=(14, 4))

    steps = [0, 0.5, 1]
    # all_positions = np.array(trajectory)
    xmin = 5*-a #np.min(all_positions[:, :, 0])
    xmax = 5*a  #np.max(all_positions[:, :, 0])
    ymin = 5*-a #np.min(all_positions[:, :, 1])
    ymax = 5*a  #np.max(all_positions[:, :, 1])

    for i, r in enumerate(trajectory):
        com = np.mean(r, axis=0) 
        rel_pos = r - com   
        r_x = [x[0] for x in rel_pos]
        r_y = [x[1] for x in rel_pos]

        axes[i].scatter(r_x, r_y, s=4, c='slateblue')
        axes[i].set_xlabel(r"$r_x$ [AU]")
        axes[i].set_ylabel(r"$r_y$ [AU]")
        axes[i].set_title(rf"$t/t_{{\mathrm{{tot}}}} = {steps[i]:.2f}$")

        axes[i].set_xlim(xmin, xmax)
        axes[i].set_ylim(ymin, ymax)
        axes[i].set_box_aspect(1)

    t_tot = n_steps*dt
    fig.suptitle(rf"Cluster Evolution Snapshots $t_{{\mathrm{{tot}}}} = {t_tot}\ \mathrm{{years}}$ for $N={N}$", fontsize=16)

    plt.tight_layout()
    plt.savefig(f"outputs/figures/N{N}_cluster_evolution.png") 
    plt.close(fig)



def plot_plummer_energies(diagnostics, dt, n_steps, N): 
    """ Plot and save the energy profiles and errors for the cluster across each timestep 

    Args:
        diagnostics (dict): energy diagnostics 
        dt (float): discrete timestep size 
        n_steps (int): number of steps in the simulation 
        N (int): number of stars in the cluster
    """

    plt.clf()
    fig, axes = plt.subplots(1, 3, figsize=(14, 4))

    time_steps = [dt*n for n in range(n_steps)]

    axes[0].plot(time_steps, diagnostics['total_energy'], label=r'$E_{tot}$', c='darkviolet')
    axes[0].plot(time_steps, diagnostics['kinetic_energy'], label=r'$E_{K}$', c='blue')
    axes[0].plot(time_steps, diagnostics['potential_energy'], label=r'$W$', c='red')
    axes[0].set_xlabel("Time [Year]")
    axes[0].set_ylabel(r"Energy [$\frac{M_{\odot} AU^2}{yr^{2}}$]")
    axes[0].set_title(f"Energy Components")
    axes[0].legend()
    axes[0].set_box_aspect(1)

    axes[1].plot(time_steps, diagnostics['energy_error'], c='crimson')
    axes[1].set_xlabel("Time [Year]")
    axes[1].set_ylabel("Relative Energy Errors")
    axes[1].set_title(f"Relative Energy Errors")
    axes[1].set_box_aspect(1)
    

    axes[2].plot(time_steps, diagnostics['virial_ratio'], label=r'$Q(t)$', c='hotpink')
    axes[2].plot(time_steps, np.ones(len(time_steps)), label=r'$Q=1$ ref', c='purple')
    axes[2].set_xlabel("Time [Year]")
    axes[2].set_ylabel("Virial Energy Ratio")
    axes[2].set_title(f"Virial Ratio")
    axes[2].legend()
    axes[2].set_box_aspect(1)
        

    fig.suptitle(f"Cluster Energy Diagnostics N={N}", fontsize=16)

    plt.tight_layout()
    plt.savefig(f"outputs/figures/N{N}_cluster_energy_diagnostics.png")
    plt.close(fig)


def plot_latin_hypercube(samples): 
    """ Plot and save histogram for evaluating distribution of parameters in the latin hypercube sampler 

    Args:
        samples (array): array containing pairs of the a,Q0 sampled values 
    """

    plt.clf()
    fig, axes = plt.subplots(1, 2, figsize=(9, 4))

    titles = [r'Initial Virial Ratio $Q_0$', 'Plummer Scale Radius $a$ [AU]']

    for i in [0,1]: 
        axes[i].hist([x[i] for x in samples], color='gold')
        axes[i].set_title(titles[i])
        axes[i].set_ylabel("Count")
        axes[i].set_box_aspect(1)
        axes[i].grid(axis='x')

    fig.suptitle(f"Latin Hypercube Sampling Distributions", fontsize=16)

    plt.tight_layout()
    plt.savefig(f"outputs/figures/sample_latin_hypercube.png") 
    plt.close(fig)



def plot_loss(loss_values): 
    """ Plot and save the loss values across all the epochs 

    Args:
        loss_values (array): training loss values 
    """

    plt.clf()
    fig, ax = plt.subplots()

    ax.plot(range(len(loss_values)), loss_values, c='firebrick')
    ax.set_xlabel("Epoch")
    ax.set_ylabel("Loss")
    ax.set_title("Loss Optimization")

    plt.tight_layout()
    plt.savefig(f"outputs/figures/loss.png") 
    plt.close(fig)



def plot_corner(samples, truths, i): 
    """ Corner plot for the MCMC samples for the ith test simulated sample

    Args:
        samples (array): inference samples of the input parameters from MCMC
        truths (_type_): simulated test output values 
        i (int): index of the simulated test sample
    """
    samples_array = np.stack([samples["Q0"], samples["a"]], axis=1)

    plt.clf()
    fig = corner.corner(samples_array,
        quantiles=[0.16, 0.5, 0.84],
        labels=[
            r"$Q0$",
            r"$a$"
        ],
        truths=truths, 
        truth_color='tomato', 
        color='slateblue', 
        show_titles=True,
        title_kwargs={"fontsize": 12}
    )

    fig.savefig(f'outputs/figures/NUTS_corner_plot_{i}.png') 
    plt.close(fig)


def plot_test_predictions(y_test, y_test_pred, rmse): 
    """ Plot and save the simulated test values vs the predicted test values from model outputs

    Args:
        y_test (array): simulated/physical test output values 
        y_test_pred (array): predicted test output values 
        rmse (array): rmse values for each of the output parameters 
    """

    plt.clf()
    fig, axes = plt.subplots(1, 3, figsize=(12, 4))

    y_fields = [r'Bound Mass Fraction $f_{\text{bound}}$', r'Velocity Dispersion $\sigma_{v}$', r'Half-mass Radius $r_{h}$']
    units = ['', '[AU/year]', '[AU]']

    for i, field in enumerate(y_fields): 
        sim_data = [float(x[i]) for x in y_test]
        pred_data = [float(x[i]) for x in y_test_pred]
        residuals = np.array(sim_data) - np.array(pred_data)

        baseline = [float(np.mean(sim_data)) for x in range(len(sim_data))]
        baseline_rmse = np.sqrt(np.mean((np.array(sim_data) - np.array(baseline))**2, axis=0))

        axes[i].axhline(0, color='pink', label='0 error')
        axes[i].scatter(sim_data, residuals, s=4, c='slateblue', label=f"rmse = {round(float(rmse[i]), 3)}")
        axes[i].plot(sim_data,baseline, c='orange', label=f"baseline (avg) rmse = {round(baseline_rmse,2)}")
        axes[i].set_xlabel("Simulation Outputs")
        axes[i].set_ylabel("Model Residuals")
        axes[i].set_title(f"{field} {units[i]}")
        axes[i].legend()
        axes[i].set_box_aspect(1)

    fig.suptitle(f"Simulation vs. Prediction Residuals", fontsize=16)

    plt.tight_layout()
    plt.savefig(f"outputs/figures/test_sim_vs_model.png") 
    plt.close(fig)